"""Load the saved model and write predictions for a CSV of customers."""

from pathlib import Path

import joblib
import pandas as pd
import warnings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "bank_marketing_logistic.joblib"
INPUT_PATH = PROJECT_ROOT / "data" / "new_customers.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "predictions.csv"


def load_model_artifact() -> dict[str, object]:
    """Load the fitted pipeline and its validation-selected threshold."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}. Run train_model.py first."
        )

    return joblib.load(MODEL_PATH)


def predict_customers(
    customers: pd.DataFrame,
    artifact: dict[str, object],
) -> pd.DataFrame:
    """Add probability, threshold, and class prediction columns to the input."""
    feature_columns = artifact["feature_columns"]
    positive_label = artifact["positive_label"]
    threshold = float(artifact["threshold"])
    model = artifact["model"]

    if customers.empty:
        raise ValueError("The input CSV contains no customer rows.")

    missing_features = sorted(set(feature_columns) - set(customers.columns))
    if missing_features:
        raise ValueError(f"Input CSV is missing features: {missing_features}")

    # Missing feature values are rejected so the model does not receive
    # incomplete customer records silently.
    feature_data = customers.loc[:, feature_columns]
    missing_values = feature_data.isna()

    if missing_values.any().any():
        columns_with_missing_values = sorted(
            missing_values.columns[missing_values.any()].tolist()
        )
        raise ValueError(
            "Input CSV contains missing values in feature columns: "
            f"{columns_with_missing_values}"
        )

    # Report categories that were not present when the encoder was fitted.
    # The existing encoder ignores these categories, so warn before predicting.
    preprocessor = model.named_steps["preprocessor"]
    categorical_encoder = preprocessor.named_transformers_["categorical"]

    categorical_columns = next(
        columns
        for name, _, columns in preprocessor.transformers_
        if name == "categorical"
    )

    unseen_categories = {}

    for column, known_values in zip(
        categorical_columns,
        categorical_encoder.categories_,
    ):
        known_values = {str(value) for value in known_values}
        incoming_values = set(feature_data[column].astype(str).unique())
        unknown_values = sorted(incoming_values - known_values)

        if unknown_values:
            unseen_categories[column] = unknown_values

    if unseen_categories:
        warnings.warn(
            "Input contains categories not seen during training: "
            f"{unseen_categories}. The encoder will ignore them.",
            UserWarning,
            stacklevel=2,
        )
    classifier = model.named_steps["classifier"]
    positive_class_index = list(classifier.classes_).index(positive_label)

    probabilities = model.predict_proba(feature_data)[:, positive_class_index]
    predictions = [
        positive_label if probability >= threshold else "no"
        for probability in probabilities
    ]

    # Preserve input columns, including an optional customer_id column.
    results = customers.copy()
    results["subscription_probability"] = probabilities
    results["decision_threshold"] = threshold
    results["predicted_class"] = predictions

    return results


def predict_customer(customer: dict[str, object]) -> dict[str, object]:
    """Keep the single-customer prediction helper available."""
    artifact = load_model_artifact()
    results = predict_customers(pd.DataFrame([customer]), artifact)
    row = results.iloc[0]

    return {
        "probability": float(row["subscription_probability"]),
        "threshold": float(row["decision_threshold"]),
        "prediction": str(row["predicted_class"]),
    }


def main() -> None:
    """Read customers from CSV and save their predictions to another CSV."""
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_PATH}. Create it before running predict.py."
        )

    artifact = load_model_artifact()
    customers = pd.read_csv(INPUT_PATH, dtype={"customer_id": "string"})
    results = predict_customers(customers, artifact)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print(f"Customers scored: {len(results)}")
    print(f"Decision threshold: {artifact['threshold']:.2f}")
    print("Predictions:")
    print(
        results[
            [
                "subscription_probability",
                "decision_threshold",
                "predicted_class",
            ]
        ].to_string(index=False)
    )
    print(f"Saved predictions to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()