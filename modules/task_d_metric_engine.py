import numpy as np

from .common import (
    COL,
    safe_divide,
    save_csv,
    write_report
)


def run(cleaned):

    c = COL

    q = cleaned[:, c["quantity"]]
    price = cleaned[:, c["unit_price"]]
    cost = cleaned[:, c["unit_cost"]]
    discount_rate = cleaned[:, c["discount_rate"]]

    # Calculate business metrics.

    gross_sales = q * price

    discount_amount = gross_sales * discount_rate

    net_revenue = gross_sales - discount_amount

    cogs = q * cost

    gross_profit = net_revenue - cogs

    margin_pct = (
        safe_divide(gross_profit, net_revenue) * 100
    )

    average_selling_price = safe_divide(
        net_revenue,
        q
    )

    metrics = np.column_stack(
        (
            cleaned[:, c["transaction_id"]],
            gross_sales,
            discount_amount,
            net_revenue,
            cogs,
            gross_profit,
            margin_pct,
            average_selling_price
        )
    )

    header = (
        "transaction_id,gross_sales_inr,"
        "discount_amount_inr,net_revenue_inr,"
        "cogs_inr,gross_profit_inr,"
        "gross_margin_pct,average_selling_price_inr"
    )

    save_csv(
        "task_d_derived_metrics.csv",
        header,
        metrics
    )

    total_gross = np.sum(gross_sales)

    total_discount = np.sum(discount_amount)

    total_revenue = np.sum(net_revenue)

    total_cogs = np.sum(cogs)

    total_profit = np.sum(gross_profit)

    overall_margin = float(
        safe_divide(
            total_profit,
            total_revenue
        ) * 100
    )

    avg_transaction_value = float(
        safe_divide(
            total_revenue,
            len(cleaned)
        )
    )

    weighted_discount = float(
        safe_divide(
            total_discount,
            total_gross
        ) * 100
    )

    lines = [
        "TASK D — METRIC ENGINE",

        "Formulas:",

        "Gross sales = quantity × unit_price",

        "Discount amount = gross_sales × discount_rate",

        "Net revenue = gross_sales − discount_amount",

        "Cost of goods sold = quantity × unit_cost",

        "Gross profit = net_revenue − cost_of_goods_sold",

        "Gross margin % = gross_profit / net_revenue × 100",

        "Average selling price = net_revenue / quantity",

        f"Total gross sales (INR): {total_gross}",

        f"Total discount amount (INR): {total_discount}",

        f"Total net revenue (INR): {total_revenue}",

        f"Total cost of goods sold (INR): {total_cogs}",

        f"Total gross profit (INR): {total_profit}",

        f"Overall gross margin (%): {overall_margin}",

        f"Average transaction value (INR): "
        f"{avg_transaction_value}",

        f"Weighted discount (%): {weighted_discount}",

        "Overall margin is calculated from total gross "
        "profit / total net revenue, not by averaging row margins."
    ]

    write_report(
        "task_d_metric_engine.txt",
        "\n".join(lines)
    )

    return {
        "metrics": metrics,
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "net_revenue": net_revenue,
        "cogs": cogs,
        "gross_profit": gross_profit,
        "margin_pct": margin_pct,
        "average_selling_price": average_selling_price
    }