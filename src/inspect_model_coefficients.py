"""Inspect learned coefficients for previous-campaign history features."""

from pathlib import Path

import joblib


MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "bank_marketing_logistic.joblib"
)

FEATURE_TERMS = ("pdays", "previous", "poutcome")


def main() -> None:
    """Print model coefficients related to previous-campaign history."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}. Run train_model.py first."
        )

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    positive_label = artifact["positive_label"]

    classifier = model.named_steps["classifier"]
    classes = list(classifier.classes_)

    if len(classes) != 2:
        raise ValueError(f"Expected a binary classifier; found classes: {classes}")

    # For binary LogisticRegression, coef_ points toward classes_[1].
    # Reverse its sign if the positive label is classes_[0].
    coefficients = classifier.coef_.ravel()
    if classes[1] != positive_label:
        coefficients = -coefficients

    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()

    print(f"Positive class: {positive_label}")
    print("History-related coefficients:")
    print("Positive values move the model toward 'yes'; negative values toward 'no'.")
    print()

    found = False

    for feature_name, coefficient in zip(feature_names, coefficients):
        if any(term in feature_name for term in FEATURE_TERMS):
            print(f"{feature_name:45s} {coefficient:+.4f}")
            found = True

    if not found:
        print("No matching transformed features were found.")


if __name__ == "__main__":
    main()