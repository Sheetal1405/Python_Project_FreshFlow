import numpy as np

from .common import (
    COL,
    save_csv,
    write_report
)


def run(cleaned, metric):

    daily = np.zeros(
        30,
        dtype=float
    )

    for day in range(1, 31):

        mask = (
            cleaned[:, COL["day_index"]] == day
        )

        daily[day - 1] = np.sum(
            metric["net_revenue"][mask]
        )

    change = np.full(
        30,
        np.nan
    )

    pct_change = np.full(
        30,
        np.nan
    )

    change[1:] = np.diff(daily)

    np.divide(
        change[1:],
        daily[:-1],
        out=pct_change[1:],
        where=daily[:-1] != 0
    )

    pct_change *= 100

    # Five-day trailing moving average.

    moving = np.full(
        30,
        np.nan
    )

    for i in range(4, 30):

        moving[i] = np.mean(
            daily[i - 4:i + 1]
        )

    cumulative = np.cumsum(daily)

    table = np.column_stack(
        (
            np.arange(1, 31),
            daily,
            change,
            pct_change,
            moving,
            cumulative
        )
    )

    save_csv(
        "task_g_daily_trend.csv",

        "day_index,net_revenue_inr,"
        "absolute_change_inr,percentage_change,"
        "moving_average_5_day,cumulative_revenue_inr",

        table
    )

    finite_changes = pct_change[
        np.isfinite(pct_change)
    ]

    if finite_changes.size:

        unusual = (
            np.isfinite(pct_change)
            & (
                np.abs(
                    pct_change - np.mean(finite_changes)
                )
                > 2 * np.std(finite_changes)
            )
        )

    else:

        unusual = np.zeros(
            30,
            dtype=bool
        )

    lines = [
        "TASK G — DAILY TREND",

        "Daily revenue is ordered chronologically "
        "for day_index 1–30.",

        "Percentage change is undefined when "
        "previous-day revenue is zero.",

        f"Mean daily percentage change over defined days: "
        f"{np.mean(finite_changes) if finite_changes.size else np.nan}",

        f"Review days (two standard deviations from mean "
        f"percentage change): {np.where(unusual)[0] + 1}",

        "A 30-day window supports daily trend review, "
        "not annual seasonality claims."
    ]

    write_report(
        "task_g_daily_trend.txt",
        "\n".join(lines)
    )

    return table