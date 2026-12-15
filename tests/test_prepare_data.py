"""Tests for chronological data splitting."""

import pandas as pd
import pytest
import prepare_data

from prepare_data import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    split_data_chronologically,
)


def make_dataset(row_count: int = 20) -> pd.DataFrame:
    """Create a small dataset containing every required model column."""
    data = pd.DataFrame(index=range(row_count))

    for column in FEATURE_COLUMNS:
        if column == "age":
            data[column] = range(row_count)
        else:
            data[column] = [
                f"{column}_{row_index}"
                for row_index in range(row_count)
            ]

    data[TARGET_COLUMN] = [
        "no" if row_index % 2 == 0 else "yes"
        for row_index in range(row_count)
    ]

    return data


def test_chronological_split_sizes_and_order_are_preserved() -> None:
    """The 70/15/15 split should keep the original row order."""
    data = make_dataset()
    splits = split_data_chronologically(data)

    assert len(splits["train"]) == 14
    assert len(splits["validation"]) == 3
    assert len(splits["test"]) == 3

    assert splits["train"].index.tolist() == list(range(0, 14))
    assert splits["validation"].index.tolist() == list(range(14, 17))
    assert splits["test"].index.tolist() == list(range(17, 20))

    assert splits["train"]["age"].tolist() == list(range(0, 14))
    assert splits["validation"]["age"].tolist() == list(range(14, 17))
    assert splits["test"]["age"].tolist() == list(range(17, 20))


@pytest.mark.parametrize("missing_column", ["age", TARGET_COLUMN])
def test_split_rejects_missing_required_column(
    missing_column: str,
) -> None:
    """A missing feature or target should produce a clear error."""
    data = make_dataset().drop(columns=[missing_column])

    with pytest.raises(ValueError, match="Required columns are missing"):
        split_data_chronologically(data)

def test_load_data_creates_previous_contact_features(
    tmp_path,
    monkeypatch,
) -> None:
    """The pdays sentinel should produce consistent history features."""
    csv_path = tmp_path / "sample.csv"

    pd.DataFrame(
        {
            "pdays": [999, 14, 0],
            "age": [35, 42, 29],
        }
    ).to_csv(csv_path, sep=";", encoding="utf-8", index=False)

    # Redirect DATA_PATH to this temporary CSV instead of the real dataset.
    monkeypatch.setattr(prepare_data, "DATA_PATH", csv_path)

    loaded_data = prepare_data.load_data()

    assert loaded_data["pdays"].tolist() == [999, 14, 0]
    assert loaded_data["previously_contacted"].tolist() == [0, 1, 1]
    assert loaded_data["days_since_previous_contact"].tolist() == [0, 14, 0]


def test_load_data_raises_error_when_dataset_is_missing(
    tmp_path,
    monkeypatch,
) -> None:
    """A missing dataset path should produce a clear FileNotFoundError."""
    missing_path = tmp_path / "missing.csv"
    monkeypatch.setattr(prepare_data, "DATA_PATH", missing_path)

    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        prepare_data.load_data()