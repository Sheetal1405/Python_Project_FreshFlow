import numpy as np

from .common import (
    COL,
    metric_valid_mask,
    save_csv,
    write_report
)


def run(data, flags):

    # Preserve original raw data.
    raw_copy = data.copy()

    metric_mask = metric_valid_mask(raw_copy)

    rating_valid = (
        np.isfinite(
            raw_copy[:, COL["customer_rating"]]
        )
        & (
            raw_copy[:, COL["customer_rating"]] >= 1
        )
        & (
            raw_copy[:, COL["customer_rating"]] <= 5
        )
    )

    # Create separate cleaned analytical data.
    cleaned = raw_copy[metric_mask].copy()

    lines = [
        "TASK C — CLEANING STRATEGY",

        f"Raw rows preserved: {len(raw_copy)}",

        f"Rows in reproducible metric-valid analytical view: "
        f"{len(cleaned)}",

        f"Rows not included in metric-valid view: "
        f"{len(raw_copy) - len(cleaned)}",

        f"Valid customer ratings in raw data: "
        f"{int(rating_valid.sum())}",

        "Disposition:",

        "- Raw input remains unchanged.",

        "- Invalid/missing required metric fields are "
        "excluded from the metric-valid view.",

        "- Missing customer ratings remain missing "
        "and are not converted to zero.",

        "- Suspicious-but-plausible values are flagged "
        "for review, not automatically deleted.",

        "- Duplicate transaction IDs are reported; "
        "records are not blindly deduplicated.",

        "- Missing prices/costs are not imputed.",

        "- Each rule count is available in "
        "task_b_quality_rule_counts.csv."
    ]

    save_csv(
        "task_c_clean_analytical_view.csv",

        "transaction_id,day_index,outlet_id,product_code,"
        "category_code,quantity,unit_price,unit_cost,"
        "discount_rate,stock_before_units,payment_code,"
        "customer_rating",

        cleaned
    )

    write_report(
        "task_c_cleaning_strategy.txt",
        "\n".join(lines)
    )

    return cleaned