import numpy as np

from .common import (
    COL,
    save_csv,
    write_report
)


def _iqr_flags(x):

    finite = np.isfinite(x)

    flags = np.zeros(
        x.shape,
        dtype=bool
    )

    if np.any(finite):

        q1, q3 = np.percentile(
            x[finite],
            [25, 75]
        )

        iqr = q3 - q1

        flags[finite] = (
            (x[finite] < q1 - 1.5 * iqr)
            | (x[finite] > q3 + 1.5 * iqr)
        )

    return flags


def _z_flags(x):

    finite = np.isfinite(x)

    flags = np.zeros(
        x.shape,
        dtype=bool
    )

    if np.any(finite):

        mean = np.mean(x[finite])

        std = np.std(x[finite])

        if std > 0:

            flags[finite] = (
                np.abs(
                    (x[finite] - mean) / std
                ) > 3
            )

    return flags


def run(raw, cleaned, metric):

    c = COL

    price = raw[:, c["unit_price"]]

    discount = raw[:, c["discount_rate"]]

    stock = raw[:, c["stock_before_units"]]

    price_flag = (
        _iqr_flags(price)
        | _z_flags(price)
    )

    discount_flag = (
        _iqr_flags(discount)
        | _z_flags(discount)
    )

    stock_flag = (
        ~np.isfinite(stock)
        | (stock < 0)
        | (stock == 0)
    )

    reasons = []

    ids = raw[:, c["transaction_id"]]

    for i in range(len(raw)):

        tags = []

        if price_flag[i]:
            tags.append("PRICE_IQR_OR_ZSCORE")

        if discount_flag[i]:
            tags.append("DISCOUNT_IQR_OR_ZSCORE")

        if stock_flag[i]:
            tags.append("STOCK_REVIEW")

        if (
            not np.isfinite(
                raw[i, c["quantity"]]
            )
            or raw[i, c["quantity"]] <= 0
        ):
            tags.append("INVALID_QUANTITY")

        if (
            np.isfinite(discount[i])
            and (
                discount[i] < 0
                or discount[i] > 1
            )
        ):
            tags.append("IMPOSSIBLE_DISCOUNT")

        if tags:

            reasons.append([
                ids[i],
                "|".join(tags)
            ])

    # Estimated impact is calculated only
    # where all metric inputs are valid.

    impact = []

    q = raw[:, c["quantity"]]

    p = raw[:, c["unit_price"]]

    cost = raw[:, c["unit_cost"]]

    d = raw[:, c["discount_rate"]]

    impact_valid = (
        np.isfinite(q)
        & np.isfinite(p)
        & np.isfinite(cost)
        & np.isfinite(d)
        & (q > 0)
        & (p > 0)
        & (cost >= 0)
        & (d >= 0)
        & (d <= 1)
    )

    for row in reasons:

        matches = np.where(
            ids == row[0]
        )[0]

        i = (
            int(matches[0])
            if matches.size
            else -1
        )

        est = np.nan

        if i >= 0 and impact_valid[i]:

            est = (
                q[i] * p[i] * (1 - d[i])
                - q[i] * cost[i]
            )

        impact.append([
            row[0],
            row[1],
            est
        ])

    save_csv(
        "task_i_anomaly_register.csv",

        "transaction_id,reason_codes,"
        "estimated_gross_profit_inr",

        impact
    )

    write_report(
        "task_i_anomaly_register.txt",

        "TASK I — ANOMALY REGISTER\n"
        f"Flagged transaction rows: {len(impact)}\n"
        "IQR and z-score flags are review signals, "
        "not proof of error.\n"
        "Estimated gross profit is populated only "
        "where all required inputs are calculable.\n"
        "Stock flags indicate records for review; "
        "transaction data alone does not prove inventory waste."
    )

    return impact