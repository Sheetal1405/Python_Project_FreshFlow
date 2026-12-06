import numpy as np

from .common import (
    COL,
    save_csv,
    write_report
)


def _aggregate(data, values, field, codes):

    out = []

    for code in codes:

        mask = data[:, COL[field]] == code

        out.append([
            code,
            int(mask.sum()),
            float(np.sum(values[mask]))
        ])

    return np.asarray(out, dtype=float)


def _rank_table(arr, label):

    order = np.argsort(arr[:, 2])[::-1]

    return arr[order]


def run(cleaned, metric):

    rev = metric["net_revenue"]

    profit = metric["gross_profit"]

    units = cleaned[:, COL["quantity"]]

    outlets = np.arange(1, 4)

    products = np.arange(1, 9)

    categories = np.arange(1, 5)

    out_rev = _aggregate(
        cleaned, rev, "outlet_id", outlets
    )

    out_profit = _aggregate(
        cleaned, profit, "outlet_id", outlets
    )

    out_units = _aggregate(
        cleaned, units, "outlet_id", outlets
    )

    prod_rev = _aggregate(
        cleaned, rev, "product_code", products
    )

    prod_profit = _aggregate(
        cleaned, profit, "product_code", products
    )

    prod_units = _aggregate(
        cleaned, units, "product_code", products
    )

    cat_rev = _aggregate(
        cleaned, rev, "category_code", categories
    )

    cat_profit = _aggregate(
        cleaned, profit, "category_code", categories
    )

    cat_units = _aggregate(
        cleaned, units, "category_code", categories
    )

    tables = [
        ("outlet_revenue", out_rev),
        ("outlet_gross_profit", out_profit),
        ("outlet_units", out_units),
        ("product_revenue", prod_rev),
        ("product_gross_profit", prod_profit),
        ("product_units", prod_units),
        ("category_revenue", cat_rev),
        ("category_gross_profit", cat_profit),
        ("category_units", cat_units)
    ]

    lines = [
        "TASK E — PRODUCT AND OUTLET COMPARISON",
        "Each group uses the same cleaned metric-valid records."
    ]

    for name, arr in tables:

        ranked = _rank_table(arr, name)

        save_csv(
            f"task_e_{name}.csv",
            "code,transaction_count,total_value",
            ranked
        )

        lines.append(
            f"{name} ranking (code, transaction_count, total):"
        )

        lines.extend([
            str(row.tolist())
            for row in ranked
        ])

    lines.append(
        "The highest-volume product need not be the most "
        "profitable because unit prices, costs and discounts differ."
    )

    write_report(
        "task_e_product_outlet_comparison.txt",
        "\n".join(lines)
    )

    return {
        name: arr
        for name, arr in tables
    }