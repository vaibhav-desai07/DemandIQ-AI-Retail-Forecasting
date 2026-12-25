
import pandas as pd
from pathlib import Path

# Project data directory
DATA_DIR = Path("data/raw")

# Dataset file paths
sales_path = DATA_DIR / "sales_train_validation.csv"
calendar_path = DATA_DIR / "calendar.csv"
prices_path = DATA_DIR / "sell_prices.csv"


def inspect_file(file_path):
    print("\n" + "=" * 50)
    print(f"FILE: {file_path.name}")
    print("=" * 50)

    # Read only first 5 rows
    df = pd.read_csv(file_path, nrows=5)

    print("\nShape of sample:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())


def main():
    files = [
        sales_path,
        calendar_path,
        prices_path
    ]

    for file in files:
        if file.exists():
            inspect_file(file)
        else:
            print(f"\nMissing file: {file}")


if __name__ == "__main__":
    main()