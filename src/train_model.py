"""Train and save a chronological-split logistic regression model."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare_data import (
    CATEGORICAL_COLUMNS,
    TARGET_COLUMN,
    load_data,
    split_data_chronologically,
)


# Use the raw pdays feature for this candidate.
# The existing prepare_data.py feature lists remain unchanged.
FEATURE_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

NUMERIC_COLUMNS = [
    "age",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]

POSITIVE_LABEL = "yes"
MINIMUM_RECALL = 0.50
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "bank_marketing_logistic.joblib"


def build_model() -> Pipeline:
    """Create preprocessing and logistic regression as one fitted pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight=None)),
        ]
    )


def select_threshold(
    y_true: pd.Series,
    positive_probabilities,
) -> dict[str, float]:
    """Choose the most precise grid threshold that meets minimum recall."""
    candidates = []

    # Search thresholds from 0.01 to 0.99 in increments of 0.01.
    for step in range(1, 100):
        threshold = step / 100
        predictions = [
            POSITIVE_LABEL if probability >= threshold else "no"
            for probability in positive_probabilities
        ]

        precision = precision_score(
            y_true,
            predictions,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        )
        recall = recall_score(
            y_true,
            predictions,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        )

        if recall >= MINIMUM_RECALL:
            candidates.append(
                {
                    "threshold": threshold,
                    "precision": precision,
                    "recall": recall,
                }
            )

    if not candidates:
        raise ValueError(
            f"No threshold reached the minimum recall of {MINIMUM_RECALL:.2f}."
        )

    # Prefer higher precision; if tied, prefer the higher threshold.
    return max(
        candidates,
        key=lambda candidate: (
            candidate["precision"],
            candidate["threshold"],
        ),
    )


def main() -> None:
    """Fit on train, select a threshold on validation, and save the artifact."""
    data = load_data()
    splits = split_data_chronologically(data)

    # The final test split is deliberately not used for fitting or selection.
    train_data = splits["train"]
    validation_data = splits["validation"]

    X_train = train_data[FEATURE_COLUMNS]
    y_train = train_data[TARGET_COLUMN]

    X_validation = validation_data[FEATURE_COLUMNS]
    y_validation = validation_data[TARGET_COLUMN]

    model = build_model()
    model.fit(X_train, y_train)

    # Extract the probability column corresponding to the "yes" label.
    classifier = model.named_steps["classifier"]
    positive_class_index = list(classifier.classes_).index(POSITIVE_LABEL)
    validation_probabilities = model.predict_proba(X_validation)[
        :, positive_class_index
    ]

    threshold_result = select_threshold(
        y_validation,
        validation_probabilities,
    )
    selected_threshold = threshold_result["threshold"]

    validation_predictions = [
        POSITIVE_LABEL if probability >= selected_threshold else "no"
        for probability in validation_probabilities
    ]

    tn, fp, fn, tp = confusion_matrix(
        y_validation,
        validation_predictions,
        labels=["no", POSITIVE_LABEL],
    ).ravel()

    average_precision = average_precision_score(
        y_validation.eq(POSITIVE_LABEL),
        validation_probabilities,
    )
    roc_auc = roc_auc_score(
        y_validation.eq(POSITIVE_LABEL),
        validation_probabilities,
    )

    print("Validation results — raw pdays logistic regression")
    print(f"Average Precision: {average_precision:.3f}")
    print(f"ROC-AUC: {roc_auc:.3f}")
    print(f"Selected threshold: {selected_threshold:.2f}")
    print(f"Precision at selected threshold: {threshold_result['precision']:.3f}")
    print(f"Recall at selected threshold: {threshold_result['recall']:.3f}")
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Save the fitted pipeline and the threshold needed for later predictions.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "threshold": selected_threshold,
            "feature_columns": FEATURE_COLUMNS,
            "positive_label": POSITIVE_LABEL,
            "minimum_recall": MINIMUM_RECALL,
            "threshold_rule": "maximize validation precision with recall >= 0.50",
        },
        MODEL_PATH,
    )

    print(f"Saved model artifact to: {MODEL_PATH}")


if __name__ == "__main__":
    main()