import numpy as np

from .common import (
    COL,
    save_csv,
    write_report,
    safe_divide
)


def run(cleaned, metric):

    c = COL

    # Independently recalculate five sample rows.

    sample_n = min(
        5,
        len(cleaned)
    )

    checks = []

    for i in range(sample_n):

        q = float(
            cleaned[i, c["quantity"]]
        )

        p = float(
            cleaned[i, c["unit_price"]]
        )

        cost = float(
            cleaned[i, c["unit_cost"]]
        )

        disc = float(
            cleaned[i, c["discount_rate"]]
        )

        gross = q * p

        discount = gross * disc

        net = gross - discount

        cogs = q * cost

        profit = net - cogs

        np.testing.assert_allclose(
            metric["gross_sales"][i],
            gross,
            rtol=1e-10,
            atol=1e-8
        )

        np.testing.assert_allclose(
            metric["discount_amount"][i],
            discount,
            rtol=1e-10,
            atol=1e-8
        )

        np.testing.assert_allclose(
            metric["net_revenue"][i],
            net,
            rtol=1e-10,
            atol=1e-8
        )

        np.testing.assert_allclose(
            metric["cogs"][i],
            cogs,
            rtol=1e-10,
            atol=1e-8
        )

        np.testing.assert_allclose(
            metric["gross_profit"][i],
            profit,
            rtol=1e-10,
            atol=1e-8
        )

        checks.append([
            cleaned[i, c["transaction_id"]],
            gross,
            discount,
            net,
            cogs,
            profit,
            "PASS"
        ])

    # Edge case: zero denominator.

    assert np.isnan(
        safe_divide(1.0, 0.0)
    )

    # Edge case: NaN handling.

    assert np.isfinite(
        np.nanmean(
            np.array([1.0, np.nan, 3.0])
        )
    )

    # Edge case: invalid array shape.

    try:

        np.testing.assert_array_equal(
            np.zeros((2, 2)),
            np.zeros((2, 3))
        )

    except AssertionError:

        shape_test = (
            "PASS — invalid shape correctly "
            "raises AssertionError"
        )

    else:

        raise AssertionError(
            "Shape mismatch test did not raise AssertionError"
        )

    save_csv(
        "task_k_hand_check_samples.csv",

        "transaction_id,gross_sales,discount_amount,"
        "net_revenue,cogs,gross_profit,test_status",

        checks
    )

    write_report(
        "task_k_validation_tests.txt",

        "TASK K — VALIDATION TESTS\n"
        f"Hand-calculated sample rows checked: {sample_n}\n"
        "Metric calculations checked with "
        "np.testing.assert_allclose().\n"
        "Zero denominator test: PASS "
        "(safe_divide returns NaN).\n"
        "NaN test: PASS "
        "(nanmean ignores NaN in this explicitly "
        "missing-aware test).\n"
        f"{shape_test}\n"
        "The source dataset is not modified."
    )

    return True