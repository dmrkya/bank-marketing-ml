"""Tests for prediction input validation."""

import pandas as pd
import pytest
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from predict import predict_customers
import joblib
import predict


@pytest.fixture
def fitted_artifact() -> dict[str, object]:
    """Build a tiny fitted pipeline for isolated prediction tests."""
    feature_columns = ["age", "job"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                ["job"],
            ),
            ("numeric", StandardScaler(), ["age"]),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression()),
        ]
    )

    training_features = pd.DataFrame(
        {
            "age": [20, 30, 40, 50, 60, 70],
            "job": ["admin", "services", "admin", "services", "admin", "services"],
        }
    )
    training_target = ["no", "no", "no", "yes", "yes", "yes"]
    model.fit(training_features, training_target)

    return {
        "model": model,
        "threshold": 0.20,
        "feature_columns": feature_columns,
        "positive_label": "yes",
    }


def test_prediction_rejects_missing_feature(
    fitted_artifact: dict[str, object],
) -> None:
    """A required model input column cannot be omitted."""
    customer = pd.DataFrame({"age": [35]})

    with pytest.raises(ValueError, match="Input CSV is missing features"):
        predict_customers(customer, fitted_artifact)


def test_prediction_rejects_missing_value(
    fitted_artifact: dict[str, object],
) -> None:
    """A required feature value cannot be empty."""
    customer = pd.DataFrame(
        {
            "age": [35],
            "job": [None],
        }
    )

    with pytest.raises(ValueError, match="contains missing values"):
        predict_customers(customer, fitted_artifact)


def test_prediction_warns_but_handles_unseen_category(
    fitted_artifact: dict[str, object],
) -> None:
    """An unseen category warns and still returns a prediction."""
    customer = pd.DataFrame(
        {
            "age": [35],
            "job": ["new_job"],
        }
    )

    with pytest.warns(UserWarning, match="not seen during training"):
        result = predict_customers(customer, fitted_artifact)

    assert len(result) == 1
    assert result.loc[0, "predicted_class"] in {"no", "yes"}
    assert 0.0 <= result.loc[0, "subscription_probability"] <= 1.0

def test_prediction_applies_threshold_at_boundary(
    fitted_artifact: dict[str, object],
    monkeypatch,
) -> None:
    """A probability below threshold is no; equality meets the threshold."""
    customers = pd.DataFrame(
        {
            "age": [35, 35],
            "job": ["admin", "admin"],
        }
    )

    # The second probability column belongs to "yes".
    controlled_probabilities = np.array(
        [
            [0.81, 0.19],
            [0.80, 0.20],
        ]
    )

    monkeypatch.setattr(
        fitted_artifact["model"],
        "predict_proba",
        lambda features: controlled_probabilities,
    )

    results = predict_customers(customers, fitted_artifact)

    assert results["predicted_class"].tolist() == ["no", "yes"]

def test_model_artifact_can_be_saved_and_loaded(
    tmp_path,
    monkeypatch,
    fitted_artifact: dict[str, object],
) -> None:
    """A saved model artifact should load and make the same prediction."""
    artifact_path = tmp_path / "test_model.joblib"
    joblib.dump(fitted_artifact, artifact_path)
    monkeypatch.setattr(predict, "MODEL_PATH", artifact_path)

    loaded_artifact = predict.load_model_artifact()

    customer = pd.DataFrame(
        {
            "age": [35],
            "job": ["admin"],
        }
    )

    expected = predict_customers(customer, fitted_artifact)
    actual = predict_customers(customer, loaded_artifact)

    assert actual["predicted_class"].tolist() == expected["predicted_class"].tolist()
    assert actual["subscription_probability"].tolist() == pytest.approx(
        expected["subscription_probability"].tolist()
    )
    assert loaded_artifact["threshold"] == fitted_artifact["threshold"]


def test_model_artifact_loader_rejects_missing_file(
    tmp_path,
    monkeypatch,
) -> None:
    """A missing artifact should produce a clear FileNotFoundError."""
    missing_path = tmp_path / "missing_model.joblib"
    monkeypatch.setattr(predict, "MODEL_PATH", missing_path)

    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        predict.load_model_artifact()


def test_csv_preserves_distinct_customer_ids(tmp_path, monkeypatch, fitted_artifact):
    source = tmp_path / "customers.csv"
    output = tmp_path / "predictions.csv"
    source.write_text("customer_id,age,job\n001,35,admin\n1,40,services\n")
    monkeypatch.setattr(predict, "INPUT_PATH", source)
    monkeypatch.setattr(predict, "OUTPUT_PATH", output)
    monkeypatch.setattr(predict, "load_model_artifact", lambda: fitted_artifact)

    predict.main()

    results = pd.read_csv(output, dtype={"customer_id": "string"})
    assert results["customer_id"].tolist() == ["001", "1"]
