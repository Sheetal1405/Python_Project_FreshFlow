import numpy as np

from .common import (
    COL,
    save_csv,
    write_report
)


def run(cleaned, metric):

    discounts = cleaned[
        :,
        COL["discount_rate"]
    ]

    # Data-derived quartile bands.

    q1, q2, q3 = np.quantile(
        discounts,
        [0.25, 0.50, 0.75]
    )

    band = np.select(
        [
            discounts <= q1,
            discounts <= q2,
            discounts <= q3
        ],
        [
            1,
            2,
            3
        ],
        default=4
    )

    rows = []

    for b in range(1, 5):

        mask = band == b

        count = int(mask.sum())

        qty = float(
            np.sum(
                cleaned[
                    mask,
                    COL["quantity"]
                ]
            )
        )

        revenue = float(
            np.sum(
                metric["net_revenue"][mask]
            )
        )

        total_profit = float(
            np.sum(
                metric["gross_profit"][mask]
            )
        )

        total_revenue = float(
            np.sum(
                metric["net_revenue"][mask]
            )
        )

        margin = (
            total_profit / total_revenue * 100
            if total_revenue != 0
            else np.nan
        )

        rows.append([
            b,
            count,
            qty,
            revenue,
            margin
        ])

    save_csv(
        "task_h_discount_bands.csv",

        "discount_quartile_band,transaction_count,"
        "total_quantity,total_net_revenue_inr,"
        "gross_margin_pct",

        rows
    )

    lines = [
        "TASK H — DISCOUNT INVESTIGATION",

        "Discount bands are formed from the valid-record "
        "discount-rate quartiles (data-derived grouping).",

        f"Quartile cut points: Q1={q1}, median={q2}, Q3={q3}",

        "Band 1: at or below Q1; Band 2: above Q1 through median; "
        "Band 3: above median through Q3; Band 4: above Q3.",

        "Compare counts, quantity, net revenue and gross "
        "margin in task_h_discount_bands.csv.",

        "Interpretation is descriptive. Selection bias and "
        "confounding may affect observed differences.",

        "The comparison does not establish that discounts "
        "caused quantity or margin changes."
    ]

    write_report(
        "task_h_discount_investigation.txt",
        "\n".join(lines)
    )

    return np.asarray(
        rows,
        dtype=float
    )