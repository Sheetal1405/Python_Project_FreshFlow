from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "datasets" / "freshflow_sales.csv"

OUTPUT_DIR = ROOT / "output"
CSV_DIR = OUTPUT_DIR / "csv"
REPORT_DIR = OUTPUT_DIR / "reports"


COLUMNS = [
    "transaction_id",
    "day_index",
    "outlet_id",
    "product_code",
    "category_code",
    "quantity",
    "unit_price",
    "unit_cost",
    "discount_rate",
    "stock_before_units",
    "payment_code",
    "customer_rating"
]

COL = {name: i for i, name in enumerate(COLUMNS)}


PRODUCT_CATEGORY = np.array(
    [1, 1, 1, 1, 2, 2, 3, 4],
    dtype=int
)


OUTLET_NAMES = {
    1: "Outlet A",
    2: "Outlet B",
    3: "Outlet C"
}


PRODUCT_NAMES = {
    1: "Orange Juice",
    2: "Mango Juice",
    3: "Apple Juice",
    4: "Watermelon Juice",
    5: "Banana Smoothie",
    6: "Mixed Fruit Smoothie",
    7: "Lemonade",
    8: "Iced Tea"
}


CATEGORY_NAMES = {
    1: "Juice",
    2: "Smoothie",
    3: "Lemonade",
    4: "Tea"
}


PAYMENT_NAMES = {
    1: "Cash",
    2: "UPI",
    3: "Card",
    4: "Other digital payment"
}


def prepare_output_dirs():

    CSV_DIR.mkdir(parents=True, exist_ok=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def save_csv(filename, header, data):

    prepare_output_dirs()

    path = CSV_DIR / filename

    arr = np.asarray(data)

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    np.savetxt(
        path,
        arr,
        delimiter=",",
        header=header,
        comments="",
        fmt="%s"
    )

    return path


def write_report(filename, text):

    prepare_output_dirs()

    path = REPORT_DIR / filename

    path.write_text(
        str(text),
        encoding="utf-8"
    )

    return path


def load_sales_data(path=DATA_FILE):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"Required assignment dataset not found: {path}\n"
            "Put the official freshflow_sales.csv inside "
            "the datasets folder."
        )

    raw = np.genfromtxt(
        path,
        delimiter=",",
        skip_header=1,
        dtype=float,
        ndmin=2,
        filling_values=np.nan
    )

    if raw.ndim != 2 or raw.shape[1] != len(COLUMNS):

        raise ValueError(
            f"Expected {len(COLUMNS)} columns. "
            f"Received shape {raw.shape}."
        )

    if raw.shape[0] != 5000:

        raise ValueError(
            f"Expected exactly 5000 data rows. "
            f"Got {raw.shape[0]}."
        )

    return raw.copy()


def valid_integer_values(values):

    return (
        np.isfinite(values)
        & (values == np.floor(values))
    )


def product_category_expected(product_codes):

    result = np.full(
        product_codes.shape,
        np.nan,
        dtype=float
    )

    valid = (
        valid_integer_values(product_codes)
        & (product_codes >= 1)
        & (product_codes <= 8)
    )

    result[valid] = PRODUCT_CATEGORY[
        product_codes[valid].astype(int) - 1
    ]

    return result


def safe_divide(numerator, denominator):

    numerator = np.asarray(
        numerator,
        dtype=float
    )

    denominator = np.asarray(
        denominator,
        dtype=float
    )

    out = np.full(
        np.broadcast_shapes(
            numerator.shape,
            denominator.shape
        ),
        np.nan,
        dtype=float
    )

    np.divide(
        numerator,
        denominator,
        out=out,
        where=(
            (denominator != 0)
            & np.isfinite(denominator)
        )
    )

    return out


def metric_valid_mask(data):

    required = data[
        :,
        [
            COL["transaction_id"],
            COL["day_index"],
            COL["outlet_id"],
            COL["product_code"],
            COL["category_code"],
            COL["quantity"],
            COL["unit_price"],
            COL["unit_cost"],
            COL["discount_rate"],
            COL["payment_code"]
        ]
    ]

    finite_required = np.all(
        np.isfinite(required),
        axis=1
    )

    integer_fields = [
        "transaction_id",
        "day_index",
        "outlet_id",
        "product_code",
        "category_code",
        "quantity",
        "payment_code"
    ]

    integer_ok = np.ones(
        data.shape[0],
        dtype=bool
    )

    for name in integer_fields:

        integer_ok &= valid_integer_values(
            data[:, COL[name]]
        )

    q = data[:, COL["quantity"]]
    price = data[:, COL["unit_price"]]
    cost = data[:, COL["unit_cost"]]
    disc = data[:, COL["discount_rate"]]
    day = data[:, COL["day_index"]]
    outlet = data[:, COL["outlet_id"]]
    product = data[:, COL["product_code"]]
    category = data[:, COL["category_code"]]
    payment = data[:, COL["payment_code"]]

    expected_cat = product_category_expected(
        product
    )

    mapping_ok = (
        np.isfinite(expected_cat)
        & (category == expected_cat)
    )

    return (
        finite_required
        & integer_ok
        & (q > 0)
        & (price > 0)
        & (cost >= 0)
        & (disc >= 0)
        & (disc <= 1)
        & (day >= 1)
        & (day <= 30)
        & (outlet >= 1)
        & (outlet <= 3)
        & (product >= 1)
        & (product <= 8)
        & (payment >= 1)
        & (payment <= 4)
        & mapping_ok
    )


def load_clean_example_for_loadtxt_demo():

    example = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0]
        ],
        dtype=float
    )

    import io

    return np.loadtxt(
        io.StringIO("1,2\n3,4\n"),
        delimiter=",",
        dtype=float,
        ndmin=2
    )