import numpy as np

from .common import (
    COL,
    save_csv,
    write_report,
    safe_divide
)


def run(cleaned):

    q = cleaned[:, COL["quantity"]]

    price = cleaned[:, COL["unit_price"]]

    cost = cleaned[:, COL["unit_cost"]]

    actual_discount = cleaned[
        :,
        COL["discount_rate"]
    ]

    # Illustrative assumptions:
    # 5% and 10% discount scenarios.

    scenario_rates = np.array(
        [0.05, 0.10],
        dtype=float
    )

    gross_sales = q * price

    baseline_net = (
        gross_sales * (1 - actual_discount)
    )

    baseline_profit = (
        baseline_net - q * cost
    )

    # NumPy broadcasting.

    scenario_net_matrix = (
        gross_sales[np.newaxis, :]
        * (
            1 - scenario_rates[:, np.newaxis]
        )
    )

    scenario_profit_matrix = (
        scenario_net_matrix
        - (q * cost)[np.newaxis, :]
    )

    rows = []

    for i, rate in enumerate(scenario_rates):

        scenario_net = scenario_net_matrix[i]

        scenario_profit = scenario_profit_matrix[i]

        net_change = (
            np.sum(scenario_net)
            - np.sum(baseline_net)
        )

        profit_change = (
            np.sum(scenario_profit)
            - np.sum(baseline_profit)
        )

        rows.append([
            rate,
            np.sum(scenario_net),
            np.sum(scenario_profit),
            net_change,
            safe_divide(
                net_change,
                np.sum(baseline_net)
            ) * 100,
            profit_change,
            safe_divide(
                profit_change,
                np.sum(baseline_profit)
            ) * 100
        ])

    save_csv(
        "task_j_discount_scenarios.csv",

        "assumed_discount_rate,total_net_revenue_inr,"
        "total_gross_profit_inr,revenue_change_inr,"
        "revenue_change_pct,profit_change_inr,"
        "profit_change_pct",

        rows
    )

    lines = [
        "TASK J — SCENARIO ANALYSIS",

        "Scenario rates of 5% and 10% are illustrative "
        "assumptions; the PDF does not prescribe rates.",

        "The same cleaned records are used in both scenarios.",

        "Quantity and unit cost are held constant; this is "
        "a simplifying assumption and does not estimate "
        "demand response.",

        "These are scenarios, not forecasts.",

        "A zero baseline makes percentage change undefined."
    ]

    write_report(
        "task_j_scenario_analysis.txt",
        "\n".join(lines)
    )

    return rows