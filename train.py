"""Train two models and evaluate later orders in a fixed time window."""

import argparse
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
TEST_START = "2018-06-01"
TEST_END = "2018-08-01"
REVIEW_FRACTION = 0.10
SEED = 42

TABLES = {
    "orders": {
        "order_id": "TEXT PRIMARY KEY",
        "customer_id": "TEXT",
        "order_status": "TEXT",
        "order_purchase_timestamp": "TEXT",
        "order_delivered_customer_date": "TEXT",
        "order_estimated_delivery_date": "TEXT",
    },
    "order_items": {
        "order_id": "TEXT",
        "order_item_id": "INTEGER",
        "product_id": "TEXT",
        "seller_id": "TEXT",
        "price": "REAL",
        "freight_value": "REAL",
    },
    "customers": {"customer_id": "TEXT PRIMARY KEY", "customer_state": "TEXT"},
    "sellers": {"seller_id": "TEXT PRIMARY KEY", "seller_state": "TEXT"},
    "products": {
        "product_id": "TEXT PRIMARY KEY",
        "product_category_name": "TEXT",
        "product_weight_g": "REAL",
        "product_length_cm": "REAL",
        "product_height_cm": "REAL",
        "product_width_cm": "REAL",
    },
}
NUMERIC = [
    "purchase_month", "purchase_weekday", "purchase_hour", "promised_days",
    "item_count", "seller_count", "item_value_brl", "freight_value_brl",
    "item_weight_g", "item_volume_cm3",
]
CATEGORICAL = ["customer_state", "first_product_category", "first_seller_state", "route"]


def load_orders(data_dir: Path) -> pd.DataFrame:
    """Import the required CSV columns and assemble one row per delivered order."""
    paths = {name: data_dir / f"olist_{name}_dataset.csv" for name in TABLES}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{data_dir}: missing {', '.join(missing)}")

    with closing(sqlite3.connect(":memory:")) as connection:
        for table, schema in TABLES.items():
            definition = ", ".join(f"{name} {kind}" for name, kind in schema.items())
            connection.execute(f"CREATE TABLE {table} ({definition})")
            placeholders = ", ".join("?" for _ in schema)
            with paths[table].open(newline="", encoding="utf-8-sig") as source:
                rows = csv.DictReader(source)
                absent = schema.keys() - set(rows.fieldnames or [])
                if absent:
                    raise ValueError(f"{paths[table].name}: missing {', '.join(sorted(absent))}")
                connection.executemany(
                    f"INSERT INTO {table} VALUES ({placeholders})",
                    (tuple(row[name] or None for name in schema) for row in rows),
                )

        query = (ROOT / "prepare.sql").read_text(encoding="utf-8")
        frame = pd.read_sql_query(query, connection, parse_dates=["purchased_at", "delivered_at"])

    if frame["order_id"].duplicated().any():
        raise ValueError("The prepared dataset contains duplicate order IDs.")
    for name in NUMERIC:
        frame[name] = frame[name].astype(float)
    for name in CATEGORICAL:
        frame[name] = frame[name].fillna("unknown")
    return frame


def time_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    purchased = frame["purchased_at"]
    before_test = purchased < TEST_START
    known_labels = frame["delivered_at"] < TEST_START
    train = frame.loc[before_test & known_labels]
    test = frame.loc[(purchased >= TEST_START) & (purchased < TEST_END)]
    for name, split in (("train", train), ("test", test)):
        if len(split) < 10 or split["late"].nunique() != 2:
            raise ValueError(f"The {name} split needs at least 10 orders and both outcome classes.")
    return train, test, int((before_test & ~known_labels).sum())


def score_models(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    transforms = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    models = {
        "logistic_regression": make_pipeline(
            transforms, LogisticRegression(max_iter=1000, random_state=SEED)
        ),
        "catboost": CatBoostClassifier(
            iterations=450,
            depth=6,
            learning_rate=0.08,
            cat_features=CATEGORICAL,
            random_seed=SEED,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
        ),
    }
    features = NUMERIC + CATEGORICAL
    return {
        name: model.fit(train[features], train["late"]).predict_proba(test[features])[:, 1]
        for name, model in models.items()
    }


def evaluate(test: pd.DataFrame, scores: np.ndarray) -> dict:
    truth = test["late"].to_numpy()
    budget = int(len(test) * REVIEW_FRACTION)
    checked = np.zeros(len(test), dtype=bool)
    checked[np.argsort(-scores, kind="stable")[:budget]] = True
    caught = int(truth[checked].sum())
    route_breakdown = {}
    for route in ("within_state", "interstate", "unknown"):
        in_route = test["route"].to_numpy() == route
        orders = int(in_route.sum())
        if orders == 0:
            continue
        route_late = int(truth[in_route].sum())
        route_caught = int(truth[in_route & checked].sum())
        route_breakdown[route] = {
            "orders": orders,
            "late_orders": route_late,
            "caught_late_orders": route_caught,
            "recall": route_caught / route_late if route_late else None,
        }

    return {
        "average_precision": float(average_precision_score(truth, scores)),
        "reviewed_orders": budget,
        "caught_late_orders": caught,
        "precision_at_10pct": caught / budget,
        "recall_at_10pct": caught / int(truth.sum()),
        "routes": route_breakdown,
    }


def save_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary_path = Path(file.name)
        file.write(payload)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(payload, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "metrics.json")
    args = parser.parse_args()

    try:
        orders = load_orders(args.data_dir)
        train, test, unavailable_labels = time_split(orders)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"Error: {exc}\n")

    scores = score_models(train, test)
    save_report(
        args.report,
        {
            "train_orders": len(train),
            "train_late_orders": int(train["late"].sum()),
            "excluded_unavailable_train_labels": unavailable_labels,
            "test_start_inclusive": TEST_START,
            "test_end_exclusive": TEST_END,
            "test_orders": len(test),
            "test_late_orders": int(test["late"].sum()),
            "constant_baseline_average_precision": float(test["late"].mean()),
            "review_budget_fraction": REVIEW_FRACTION,
            "models": {name: evaluate(test, prediction) for name, prediction in scores.items()},
        },
    )


if __name__ == "__main__":
    main()
