from modules.common import (
    load_sales_data,
    write_report,
    prepare_output_dirs,
    load_clean_example_for_loadtxt_demo
)

from modules.task_a_data_profile import run as task_a
from modules.task_b_integrity_audit import run as task_b
from modules.task_c_cleaning_strategy import run as task_c
from modules.task_d_metric_engine import run as task_d
from modules.task_e_product_outlet_comparison import run as task_e
from modules.task_f_descriptive_statistics import run as task_f
from modules.task_g_daily_trend import run as task_g
from modules.task_h_discount_investigation import run as task_h
from modules.task_i_anomaly_register import run as task_i
from modules.task_j_scenario_analysis import run as task_j
from modules.task_k_validation_tests import run as task_k
from modules.task_l_executive_recommendation import run as task_l


def main():

    prepare_output_dirs()

    print("Loading official FreshFlow CSV using NumPy...")

    raw = load_sales_data()

    print("Task A — Data profile")
    task_a(raw)

    print("Task B — Integrity audit")
    flags = task_b(raw)

    print("Task C — Cleaning strategy")
    cleaned = task_c(raw, flags)

    if cleaned.size == 0:
        raise ValueError(
            "No records remain in the metric-valid analytical view. "
            "Inspect Task B and Task C reports."
        )

    print("Task D — Metric engine")
    metrics = task_d(cleaned)

    print("Task E — Product and outlet comparison")
    comparisons = task_e(cleaned, metrics)

    print("Task F — Descriptive statistics")
    task_f(metrics)

    print("Task G — Daily trend")
    daily = task_g(cleaned, metrics)

    print("Task H — Discount investigation")
    discount_table = task_h(cleaned, metrics)

    print("Task I — Anomaly register")
    anomalies = task_i(raw, cleaned, metrics)

    print("Task J — Scenario analysis")
    task_j(cleaned)

    print("Task K — Validation tests")
    task_k(cleaned, metrics)

    print("Task L — Executive recommendation")
    task_l(
        cleaned,
        metrics,
        comparisons,
        daily,
        discount_table,
        anomalies
    )

    demo = load_clean_example_for_loadtxt_demo()

    write_report(
        "pipeline_completion.txt",
        "End-to-end pipeline completed.\n"
        f"Official input rows: {raw.shape[0]}\n"
        f"Input columns: {raw.shape[1]}\n"
        f"Metric-valid rows: {cleaned.shape[0]}\n"
        f"np.loadtxt clean-example shape: {demo.shape}\n"
        "Primary assignment CSV was loaded with np.genfromtxt; "
        "raw data was preserved."
    )

    print("Completed successfully.")
    print("Check the output/csv and output/reports folders.")


if __name__ == "__main__":
    main()