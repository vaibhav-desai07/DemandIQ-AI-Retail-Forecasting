
import pandas as pd
import numpy as np

from pathlib import Path

# =====================================
# 1. PROJECT PATHS AND CONFIGURATION
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SALES_PATH = RAW_DIR / "sales_train_validation.csv"
CALENDAR_PATH = RAW_DIR / "calendar.csv"

STORE_ID = "CA_1"
N_PRODUCTS = 1000
CHUNK_SIZE = 2000
RANDOM_STATE = 42


# =====================================
# 2. SELECT REPRESENTATIVE PRODUCTS
# =====================================

def select_products():

    print("\nReading product metadata...")

    # Read only metadata columns first
    metadata = pd.read_csv(
        SALES_PATH,
        usecols=[
            "item_id",
            "dept_id",
            "cat_id",
            "store_id"
        ]
    )

    # Select products from CA_1
    metadata = metadata[
        metadata["store_id"] == STORE_ID
    ]

    # Each product should appear only once
    metadata = metadata.drop_duplicates(
        subset="item_id"
    )

    print("Available products:", len(metadata))

    if N_PRODUCTS > len(metadata):
        raise ValueError("Requested more products than available.")

    # Count products in each department
    department_counts = (
        metadata.groupby("dept_id")
        .size()
    )

    # Calculate proportional sampling quotas
    exact_quotas = (
        department_counts / department_counts.sum()
    ) * N_PRODUCTS

    quotas = np.floor(exact_quotas).astype(int)

    # Distribute remaining slots using largest remainders
    remaining = N_PRODUCTS - quotas.sum()

    remainders = (
        exact_quotas - quotas
    ).sort_values(ascending=False)

    for department in remainders.index[:remaining]:
        quotas.loc[department] += 1

    # Sample products from each department
    selected_groups = []

    for department, count in quotas.items():

        department_data = metadata[
            metadata["dept_id"] == department
        ]

        selected = department_data.sample(
            n=int(count),
            random_state=RANDOM_STATE
        )

        selected_groups.append(selected)

    selected_products = pd.concat(
        selected_groups,
        ignore_index=True
    )

    print("\nSelected products:", len(selected_products))

    print("\nDepartment distribution:")
    print(
        selected_products["dept_id"]
        .value_counts()
        .sort_index()
    )

    print("\nCategory distribution:")
    print(
        selected_products["cat_id"]
        .value_counts()
    )

    return selected_products["item_id"].tolist()


# =====================================
# 3. LOAD SELECTED SALES DATA
# =====================================

def load_sales(selected_ids):

    print("\nLoading selected sales records...")

    selected_chunks = []

    selected_set = set(selected_ids)

    for chunk in pd.read_csv(
        SALES_PATH,
        chunksize=CHUNK_SIZE
    ):

        filtered = chunk[
            (chunk["store_id"] == STORE_ID) &
            (chunk["item_id"].isin(selected_set))
        ]

        if not filtered.empty:
            selected_chunks.append(filtered)

    sales = pd.concat(
        selected_chunks,
        ignore_index=True
    )

    print("Sales records loaded:", len(sales))

    return sales


# =====================================
# 4. CONVERT WIDE TO LONG FORMAT
# =====================================

def convert_to_long_format(sales):

    print("\nConverting wide format to long format...")

    day_columns = [
        col for col in sales.columns
        if col.startswith("d_") and col[2:].isdigit()
    ]

    id_columns = [
        col for col in sales.columns
        if col not in day_columns
    ]

    sales_long = sales.melt(
        id_vars=id_columns,
        value_vars=day_columns,
        var_name="d",
        value_name="sales"
    )

    print("Long-format shape:", sales_long.shape)

    return sales_long


# =====================================
# 5. MERGE CALENDAR INFORMATION
# =====================================

def merge_calendar(sales_long):

    print("\nMerging calendar information...")

    calendar = pd.read_csv(CALENDAR_PATH)

    calendar["date"] = pd.to_datetime(
        calendar["date"]
    )

    sales_long = sales_long.merge(
        calendar,
        on="d",
        how="left",
        validate="many_to_one"
    )

    sales_long = sales_long.sort_values(
        ["item_id", "date"]
    ).reset_index(drop=True)

    return sales_long


# =====================================
# 6. SAVE PROCESSED DATA
# =====================================

def main():

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    selected_ids = select_products()

    sales = load_sales(selected_ids)

    sales_long = convert_to_long_format(sales)

    sales_long = merge_calendar(sales_long)

    output_path = (
        PROCESSED_DIR / "sales_long_sample.csv"
    )

    sales_long.to_csv(
        output_path,
        index=False
    )

    print("\nFINAL DATASET INFORMATION")
    print("-------------------------")

    print("Shape:", sales_long.shape)

    print(
        "Unique products:",
        sales_long["item_id"].nunique()
    )

    print(
        "Unique departments:",
        sales_long["dept_id"].nunique()
    )

    print(
        "Unique categories:",
        sales_long["cat_id"].nunique()
    )

    print(
        "Date range:",
        sales_long["date"].min(),
        "to",
        sales_long["date"].max()
    )

    print("\nMissing sales:", sales_long["sales"].isna().sum())

    print("\nSaved at:", output_path)


if __name__ == "__main__":
    main()
