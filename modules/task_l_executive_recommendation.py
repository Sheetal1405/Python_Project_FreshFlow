import numpy as np

from .common import (
    OUTLET_NAMES,
    PRODUCT_NAMES,
    save_csv,
    write_report
)


def run(
    cleaned,
    metric,
    comparisons,
    daily,
    discount_table,
    anomalies
):

    outlet_rev = comparisons["outlet_revenue"]

    outlet_profit = comparisons["outlet_gross_profit"]

    product_units = comparisons["product_units"]

    product_profit = comparisons["product_gross_profit"]

    best_outlet_rev = (
        int(
            outlet_rev[
                np.argmax(outlet_rev[:, 2]),
                0
            ]
        )
        if len(outlet_rev)
        else -1
    )

    best_outlet_profit = (
        int(
            outlet_profit[
                np.argmax(outlet_profit[:, 2]),
                0
            ]
        )
        if len(outlet_profit)
        else -1
    )

    top_units_product = (
        int(
            product_units[
                np.argmax(product_units[:, 2]),
                0
            ]
        )
        if len(product_units)
        else -1
    )

    top_profit_product = (
        int(
            product_profit[
                np.argmax(product_profit[:, 2]),
                0
            ]
        )
        if len(product_profit)
        else -1
    )

    findings = [

        [
            "Highest net-revenue outlet",
            OUTLET_NAMES.get(
                best_outlet_rev,
                "Unavailable"
            ),
            float(
                np.max(outlet_rev[:, 2])
            ) if len(outlet_rev) else np.nan
        ],

        [
            "Highest gross-profit outlet",
            OUTLET_NAMES.get(
                best_outlet_profit,
                "Unavailable"
            ),
            float(
                np.max(outlet_profit[:, 2])
            ) if len(outlet_profit) else np.nan
        ],

        [
            "Highest-units product",
            PRODUCT_NAMES.get(
                top_units_product,
                "Unavailable"
            ),
            float(
                np.max(product_units[:, 2])
            ) if len(product_units) else np.nan
        ],

        [
            "Highest-gross-profit product",
            PRODUCT_NAMES.get(
                top_profit_product,
                "Unavailable"
            ),
            float(
                np.max(product_profit[:, 2])
            ) if len(product_profit) else np.nan
        ]
    ]

    save_csv(
        "task_l_key_findings.csv",
        "finding,result,value",
        findings
    )

    lines = [

        "TASK L — EXECUTIVE RECOMMENDATION",

        "Evidence-led findings from the cleaned analytical view:",

        *[str(x) for x in findings],

        "",

        "Three priority actions (to be confirmed against the actual results):",

        "1. Action: review the outlet with the weakest net revenue/gross profit. "
        "Owner: outlet manager. Monitor: net revenue and gross profit using "
        "the same valid-record rules. Limitation: this is a 30-day comparison. "
        "Next check: verify local operating context.",

        "2. Action: compare high-volume and high-gross-profit products before "
        "product decisions. Owner: product/category manager. Monitor: units "
        "sold and gross profit together. Limitation: units sold are a demand "
        "proxy, not profit contribution. Next check: review product-level "
        "prices, costs and discounts.",

        "3. Action: investigate flagged high-discount, high-price and "
        "stock-related transactions. Owner: sales/operations manager. "
        "Monitor: discount rate, gross margin and exception counts. "
        "Limitation: transaction data alone cannot prove stock waste. "
        "Next check: reconcile with a separately maintained operations "
        "record if available.",

        "",

        "Limitations:",

        "- The observation window is only 30 consecutive days.",

        "- Gross profit excludes operating expenses and is not net profit.",

        "- Correlation does not establish causation.",

        "- Transaction records alone cannot establish inventory waste "
        "or full stock flow.",

        "- Scenario results depend on stated assumptions and are not forecasts.",

        "",

        "Next check: obtain the official dataset/operational context, "
        "verify flagged records with the business owner, and repeat "
        "the analysis on a later observation window."
    ]

    write_report(
        "task_l_executive_recommendation.txt",
        "\n".join(lines)
    )

    return findings