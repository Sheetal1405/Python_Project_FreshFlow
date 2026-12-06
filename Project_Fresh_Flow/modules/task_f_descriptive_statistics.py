import numpy as np

from .common import (
    save_csv,
    write_report
)


def _summary(name, values):

    x = np.asarray(
        values,
        dtype=float
    )

    x = x[np.isfinite(x)]

    if x.size == 0:

        return [
            name,
            0,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]

    return [
        name,
        x.size,
        np.mean(x),
        np.median(x),
        np.std(x, ddof=0),
        np.percentile(x, 25),
        np.percentile(x, 50),
        np.percentile(x, 75),
        np.max(x) - np.min(x)
    ]


def run(metric):

    summaries = [
        _summary(
            "net_revenue",
            metric["net_revenue"]
        ),

        _summary(
            "gross_profit",
            metric["gross_profit"]
        ),

        _summary(
            "gross_margin_pct",
            metric["margin_pct"]
        ),

        _summary(
            "average_selling_price",
            metric["average_selling_price"]
        )
    ]

    save_csv(
        "task_f_descriptive_statistics.csv",

        "metric,valid_count,mean,median,std_population,"
        "q1,q2,q3,range_ptp",

        summaries
    )

    lines = [
        "TASK F — DESCRIPTIVE STATISTICS",

        "Statistics are calculated on finite observations.",

        "Standard deviation above uses the population "
        "convention (ddof=0).",

        "Quartiles are the 25th, 50th and 75th percentiles."
    ]

    for row in summaries:

        lines.append(str(row))

    lines.append(
        "Compare mean and median: a substantial difference "
        "can indicate skew; extreme values should be "
        "investigated, not automatically deleted."
    )

    write_report(
        "task_f_descriptive_statistics.txt",
        "\n".join(lines)
    )

    return summaries