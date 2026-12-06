import numpy as np

from .common import (
    COL,
    valid_integer_values,
    product_category_expected,
    save_csv,
    write_report
)


def run(data):

    c = COL

    flags = {}

    ids = data[:, c["transaction_id"]]

    id_ok = (
        np.isfinite(ids)
        & valid_integer_values(ids)
        & (ids > 0)
    )

    valid_ids = ids[id_ok].astype(np.int64)

    unique_ids, counts = np.unique(
        valid_ids,
        return_counts=True
    )

    duplicate_ids = unique_ids[counts > 1]

    duplicate_rows = (
        id_ok
        & np.isin(ids, duplicate_ids)
    )

    outlet = data[:, c["outlet_id"]]
    product = data[:, c["product_code"]]
    category = data[:, c["category_code"]]
    payment = data[:, c["payment_code"]]
    quantity = data[:, c["quantity"]]
    price = data[:, c["unit_price"]]
    cost = data[:, c["unit_cost"]]
    discount = data[:, c["discount_rate"]]
    rating = data[:, c["customer_rating"]]

    flags["invalid_or_missing_transaction_id"] = ~id_ok

    flags["duplicate_transaction_id_rows"] = duplicate_rows

    flags["unknown_outlet_code"] = ~(
        valid_integer_values(outlet)
        & np.isin(outlet, [1, 2, 3])
    )

    flags["unknown_product_code"] = ~(
        valid_integer_values(product)
        & np.isin(product, np.arange(1, 9))
    )

    flags["unknown_category_code"] = ~(
        valid_integer_values(category)
        & np.isin(category, [1, 2, 3, 4])
    )

    flags["unknown_payment_code"] = ~(
        valid_integer_values(payment)
        & np.isin(payment, [1, 2, 3, 4])
    )

    expected = product_category_expected(product)

    flags["category_mismatch"] = (
        np.isfinite(expected)
        & np.isfinite(category)
        & (category != expected)
    )

    flags["invalid_quantity"] = (
        ~np.isfinite(quantity)
        | ~valid_integer_values(quantity)
        | (quantity <= 0)
    )

    flags["invalid_price"] = (
        ~np.isfinite(price)
        | (price <= 0)
    )

    flags["invalid_cost"] = (
        ~np.isfinite(cost)
        | (cost < 0)
    )

    flags["impossible_discount"] = (
        ~np.isfinite(discount)
        | (discount < 0)
        | (discount > 1)
    )

    flags["invalid_rating"] = (
        np.isfinite(rating)
        & ((rating < 1) | (rating > 5))
    )

    flags["missing_rating"] = np.isnan(rating)

    flags["invalid_day"] = (
        ~np.isfinite(data[:, c["day_index"]])
        | ~valid_integer_values(data[:, c["day_index"]])
        | (data[:, c["day_index"]] < 1)
        | (data[:, c["day_index"]] > 30)
    )

    flags["negative_stock"] = (
        ~np.isfinite(data[:, c["stock_before_units"]])
        | (data[:, c["stock_before_units"]] < 0)
    )

    flags["zero_stock_with_sale"] = (
        (data[:, c["stock_before_units"]] == 0)
        & (quantity > 0)
    )

    report = [
        "TASK B — INTEGRITY AUDIT",
        f"Total rows: {len(data)}"
    ]

    rows = []

    for name, mask in flags.items():

        count = int(np.count_nonzero(mask))

        report.append(
            f"{name}: {count}"
        )

        rows.append([
            name,
            count
        ])

    report.append(
        f"Distinct duplicated transaction IDs: "
        f"{len(duplicate_ids)}"
    )

    report.append(
        "Duplicate IDs are flagged for investigation; "
        "no blind deduplication is performed."
    )

    save_csv(
        "task_b_quality_rule_counts.csv",
        "quality_rule,flagged_row_count",
        rows
    )

    save_csv(
        "task_b_duplicate_transaction_ids.csv",
        "transaction_id",
        duplicate_ids
    )

    write_report(
        "task_b_integrity_audit.txt",
        "\n".join(report)
    )

    return flags