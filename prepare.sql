WITH order_items_summary AS (
    SELECT
        i.order_id,
        COUNT(*) AS item_count,
        COUNT(DISTINCT i.seller_id) AS seller_count,
        SUM(i.price) AS item_value_brl,
        SUM(i.freight_value) AS freight_value_brl,
        SUM(p.product_weight_g) AS item_weight_g,
        SUM(
            p.product_length_cm * p.product_height_cm * p.product_width_cm
        ) AS item_volume_cm3,
        MAX(CASE WHEN i.order_item_id = 1 THEN p.product_category_name END)
            AS first_product_category,
        MAX(CASE WHEN i.order_item_id = 1 THEN s.seller_state END)
            AS first_seller_state,
        COUNT(s.seller_state) AS items_with_seller_state,
        SUM(CASE WHEN s.seller_state <> c.customer_state THEN 1 ELSE 0 END)
            AS interstate_item_count
    FROM order_items AS i
    JOIN orders AS o ON o.order_id = i.order_id
    JOIN customers AS c ON c.customer_id = o.customer_id
    LEFT JOIN products AS p ON p.product_id = i.product_id
    LEFT JOIN sellers AS s ON s.seller_id = i.seller_id
    GROUP BY i.order_id
)
SELECT
    o.order_id,
    o.order_purchase_timestamp AS purchased_at,
    o.order_delivered_customer_date AS delivered_at,
    CAST(
        DATE(o.order_delivered_customer_date) > DATE(o.order_estimated_delivery_date)
        AS INTEGER
    ) AS late,
    CAST(STRFTIME('%m', o.order_purchase_timestamp) AS INTEGER) AS purchase_month,
    CAST(STRFTIME('%w', o.order_purchase_timestamp) AS INTEGER) AS purchase_weekday,
    CAST(STRFTIME('%H', o.order_purchase_timestamp) AS INTEGER) AS purchase_hour,
    CAST(
        JULIANDAY(DATE(o.order_estimated_delivery_date))
        - JULIANDAY(DATE(o.order_purchase_timestamp))
        AS INTEGER
    ) AS promised_days,
    i.item_count,
    i.seller_count,
    i.item_value_brl,
    i.freight_value_brl,
    i.item_weight_g,
    i.item_volume_cm3,
    c.customer_state,
    i.first_product_category,
    i.first_seller_state,
    CASE
        WHEN c.customer_state IS NULL OR i.items_with_seller_state < i.item_count
            THEN 'unknown'
        WHEN i.interstate_item_count > 0 THEN 'interstate'
        ELSE 'within_state'
    END AS route
FROM orders AS o
JOIN order_items_summary AS i ON i.order_id = o.order_id
JOIN customers AS c ON c.customer_id = o.customer_id
WHERE o.order_status = 'delivered'
    AND DATETIME(o.order_delivered_customer_date) >= DATETIME(o.order_purchase_timestamp)
    AND DATE(o.order_estimated_delivery_date) >= DATE(o.order_purchase_timestamp)
ORDER BY o.order_purchase_timestamp, o.order_id;
