from pathlib import Path

import pandas as pd


# Resolve the project root from this script's location.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-additional-full.csv"


def main() -> None:
    """Load the raw dataset and print a first structural overview."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    # This UCI file separates columns with semicolons.
    data = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8")

    # Print the resolved path and dataset dimensions.
    print(f"Loaded: {DATA_PATH}")
    print(f"Shape: {data.shape}")

    # Display a few rows and the column types/non-empty counts.
    print("\nFirst five rows:")
    print(data.head().to_string(index=False))

    print("\nColumn information:")
    data.info()

    # Summarize the target classes by count and percentage.
    target_counts = data["y"].value_counts()
    target_percentages = (
        data["y"].value_counts(normalize=True).mul(100).round(2)
    )
    target_summary = pd.DataFrame(
        {
            "count": target_counts,
            "percent": target_percentages,
        }
    )

    print("\nTarget distribution:")
    print(target_summary.to_string())

    # Check actual missing values and exact duplicate rows.
    missing_by_column = data.isna().sum()
    missing_by_column = missing_by_column[missing_by_column > 0]

    print("\nMissing values:")
    if missing_by_column.empty:
        print("No missing values found.")
    else:
        print(missing_by_column.to_string())

    print(f"\nExact duplicate rows: {data.duplicated().sum()}")

    # Count the explicit "unknown" category without treating it as a missing value.
    categorical_columns = [
        "job",
        "marital",
        "education",
        "default",
        "housing",
        "loan",
        "contact",
        "month",
        "day_of_week",
        "poutcome",
    ]
    unknown_counts = {
        column: int(data[column].eq("unknown").sum())
        for column in categorical_columns
        if data[column].eq("unknown").any()
    }

    print("\n'unknown' category counts:")
    if unknown_counts:
        print(pd.Series(unknown_counts).to_string())
    else:
        print("No 'unknown' values found.")

    # Inspect duplicate rows before deciding whether to keep or remove them.
    duplicate_mask = data.duplicated(keep=False)
    duplicate_rows = data.loc[duplicate_mask]

    columns_to_inspect = [
        "age",
        "job",
        "marital",
        "education",
        "month",
        "day_of_week",
        "duration",
        "campaign",
        "pdays",
        "previous",
        "poutcome",
        "y",
    ]

    print(f"\nRows involved in duplicate groups: {len(duplicate_rows)}")
    print("Original row indexes:", data.index[duplicate_mask].tolist())
    print(duplicate_rows[columns_to_inspect].to_string(index=False))

if __name__ == "__main__":
    main()