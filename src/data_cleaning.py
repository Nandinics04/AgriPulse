import pandas as pd
import numpy as np
from pathlib import Path


def clean_data(df):

    df = df.copy()
    initial_rows = len(df)

    # 1. Standardise column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace("_x0020_", "_", regex=False)
        .str.replace(" ", "_", regex=False)
    )

    # 2. Standardise categorical values
    categorical_columns = [
        "state",
        "district",
        "market",
        "commodity",
        "variety",
        "grade"
    ]

    for col in categorical_columns:
        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
            .str.title()
            .replace("", pd.NA)
        )

    # 3. Convert price columns to numeric values
    price_columns = [
        "min_price",
        "max_price",
        "modal_price"
    ]

    for col in price_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Replace infinite values with NaN
    df[price_columns] = df[price_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # 4. Convert arrival_date to datetime
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"],
        dayfirst=True,
        errors="coerce"
    )

    # 5. Remove duplicate records
    duplicate_count = df.duplicated().sum()

    df = df.drop_duplicates()

    # 6. Inspect missing values
    missing_values = df.isnull().sum()

    print("\nMissing values before handling:")
    print(missing_values)

    # Remove records missing essential information
    required_columns = [
        "state",
        "district",
        "market",
        "commodity",
        "arrival_date",
        "min_price",
        "max_price",
        "modal_price"
    ]

    before_missing = len(df)

    df = df.dropna(subset=required_columns).copy()

    missing_removed = before_missing - len(df)

    # Fill non-essential categorical values
    df["variety"] = df["variety"].fillna("Unknown")
    df["grade"] = df["grade"].fillna("Unknown")

    # 7. Validate price ranges
    valid_prices = (
        (df["min_price"] > 0) &
        (df["min_price"] <= df["modal_price"]) &
        (df["modal_price"] <= df["max_price"])
    )

    invalid_records = df[~valid_prices].copy()
    invalid_count = len(invalid_records)

    df = df[valid_prices].copy()

    # 8. Feature engineering

    # Absolute difference between maximum and minimum
    df["price_spread"] = (
        df["max_price"] - df["min_price"]
    )

    # Percentage difference relative to modal price
    df["price_spread_pct"] = (
        df["price_spread"] / df["modal_price"]
    ) * 100

    # Midpoint of minimum and maximum prices
    df["mid_price"] = (
        df["min_price"] + df["max_price"]
    ) / 2

    # Difference between modal price and midpoint
    df["modal_mid_difference"] = (
        df["modal_price"] - df["mid_price"]
    )

    # Round derived numerical columns
    derived_columns = [
        "price_spread",
        "price_spread_pct",
        "mid_price",
        "modal_mid_difference"
    ]

    df[derived_columns] = df[derived_columns].round(2)

    # 9. Reset index
    df = df.reset_index(drop=True)

    # 10. Generate data quality report
    final_rows = len(df)

    quality_report = {
        "initial_records": initial_rows,
        "duplicates_removed": int(duplicate_count),
        "missing_records_removed": missing_removed,
        "invalid_prices_removed": invalid_count,
        "total_records_removed": initial_rows - final_rows,
        "final_records": final_rows,
        "data_retention_pct": round(
            (final_rows / initial_rows) * 100, 2
        ) if initial_rows > 0 else 0,
        "remaining_missing_values": int(
            df.isnull().sum().sum()
        )
    }

    return df, quality_report, invalid_records


def main():

    # Define file paths
    project_root = Path(__file__).resolve().parent.parent

    input_path = (
        project_root / "data/raw/mandi_prices.csv"
    )

    output_dir = project_root / "data/processed"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load raw dataset
    df = pd.read_csv(input_path)

    print("=" * 50)
    print("MANDIIQ - DATA CLEANING PIPELINE")
    print("=" * 50)

    print("\nOriginal dataset shape:", df.shape)

    # Execute cleaning pipeline
    cleaned_df, report, invalid_records = clean_data(df)

    # Save cleaned dataset
    cleaned_df.to_csv(
        output_dir / "cleaned_mandi_prices.csv",
        index=False
    )

    # Save invalid records for further investigation
    invalid_records.to_csv(
        output_dir / "invalid_price_records.csv",
        index=False
    )

    # Save data quality report
    pd.DataFrame([report]).to_csv(
        output_dir / "data_quality_report.csv",
        index=False
    )

    # Display data quality report
    print("\n" + "=" * 50)
    print("DATA QUALITY REPORT")
    print("=" * 50)

    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nCleaned dataset shape:")
    print(cleaned_df.shape)

    print("\nCleaned dataset columns:")
    print(cleaned_df.columns.tolist())

    print("\nFirst 5 cleaned records:")
    print(cleaned_df.head())

    print("\nUnique values:")
    print(cleaned_df.nunique())

    print("\nStatistical summary:")
    print(cleaned_df.describe())

    print("\nDataset dates:")
    print(cleaned_df["arrival_date"].unique())

    print("\nData cleaning completed successfully!")
    print(f"Files saved in: {output_dir}")


if __name__ == "__main__":
    main()