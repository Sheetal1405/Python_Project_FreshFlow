import numpy as np

from .common import (
    COL,
    COLUMNS,
    save_csv,
    write_report
)


def run(data):

    rows, cols = data.shape

    missing = np.isnan(data).sum(axis=0)

    finite_counts = np.isfinite(data).sum(axis=0)

    lines = [
        "TASK A — DATA PROFILE",
        f"Rows: {rows}",
        f"Columns: {cols}",
        f"Shape: {data.shape}",
        f"Dimensions (ndim): {data.ndim}",
        f"Data type: {data.dtype}",
        f"Total elements: {data.size}",
        f"Bytes per element: {data.itemsize}",
        f"Array memory (nbytes): {data.nbytes}",
        "Column profile:"
    ]

    rows_out = []

    for i, name in enumerate(COLUMNS):

        col = data[:, i]

        finite = col[np.isfinite(col)]

        minimum = (
            np.min(finite)
            if finite.size else np.nan
        )

        maximum = (
            np.max(finite)
            if finite.size else np.nan
        )

        lines.append(
            f"{name}: missing={missing[i]}, "
            f"finite={finite_counts[i]}, "
            f"min={minimum}, max={maximum}"
        )

        rows_out.append([
            name,
            str(data.dtype),
            int(missing[i]),
            int(finite_counts[i]),
            minimum,
            maximum
        ])

    demo = {
        "np.array": np.array([1, 2, 3]),
        "np.asarray": np.asarray([1, 2, 3]),
        "np.arange": np.arange(3),
        "np.zeros": np.zeros(3),
        "np.ones": np.ones(3),
        "np.full": np.full(3, 7),
        "np.linspace": np.linspace(0, 1, 3),
        "np.eye": np.eye(3)
    }

    lines.append(
        "Array creation demonstration shapes: "
        + ", ".join(
            f"{k}={v.shape}"
            for k, v in demo.items()
        )
    )

    lines.append(
        "Integer conversion must occur only after "
        "finite and integer-valued checks."
    )

    save_csv(
        "task_a_column_profile.csv",
        "column,dtype,missing_count,finite_count,min,max",
        rows_out
    )

    write_report(
        "task_a_data_profile.txt",
        "\n".join(lines)
    )

    return {
        "rows": rows,
        "columns": cols
    }