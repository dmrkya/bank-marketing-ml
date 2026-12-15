from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
)

# Resolve the project root from this script's location.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-additional-full.csv"

# Use only information available before the current campaign starts.
FEATURE_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "previously_contacted",
    "days_since_previous_contact",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
RAW_PDAY_FEATURE_COLUMNS = [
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
CATEGORICAL_COLUMNS = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "poutcome",
]
NUMERIC_COLUMNS = [
    "age",
    "previously_contacted",
    "days_since_previous_contact",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
RAW_PDAY_NUMERIC_COLUMNS = [
    "age",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
]
TARGET_COLUMN = "y"

def build_preprocessor(
    categorical_columns: list[str] | None = None,
    numeric_columns: list[str] | None = None,
) -> ColumnTransformer:
    """Build preprocessing steps for categorical and numeric features."""
    if categorical_columns is None:
        categorical_columns = CATEGORICAL_COLUMNS
    if numeric_columns is None:
        numeric_columns = NUMERIC_COLUMNS
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, categorical_columns),
            ("numeric", numeric_pipeline, numeric_columns),
        ],
        remainder="drop",
    )

raw_pday_estimator = Pipeline(
    steps=[
        (
            "preprocessor",
            build_preprocessor(
                categorical_columns=CATEGORICAL_COLUMNS,
                numeric_columns=RAW_PDAY_NUMERIC_COLUMNS,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
            ),
        ),
    ]
)


def evaluate_expanding_window_cv(
    development_data: pd.DataFrame,
    estimator: Pipeline,
    threshold=0.79,
) -> None:
    """Evaluate the model on successive future windows, without shuffling."""
    # X = development_data[FEATURE_COLUMNS]
    X = development_data[RAW_PDAY_FEATURE_COLUMNS]
    y = development_data[TARGET_COLUMN]

    # Each validation window covers about 10% of the development rows.
    validation_size = len(development_data) // 10
    splitter = TimeSeriesSplit(
        n_splits=3,
        test_size=validation_size,
    )

    average_precisions = []
    roc_auc_scores = []
    dummy_average_precisions = []
    dummy_roc_auc_scores = []

    print("\nExpanding-window validation on the first 85% of rows:")

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(X),
        start=1,
    ):
        X_train_fold = X.iloc[train_indices]
        y_train_fold = y.iloc[train_indices]
        X_validation_fold = X.iloc[validation_indices]
        y_validation_fold = y.iloc[validation_indices]

        # This baseline learns only the class prior from the training fold.
        # Its dummy input feature is ignored by DummyClassifier.
        dummy_model = DummyClassifier(strategy="prior")
        dummy_train_features = np.zeros((len(y_train_fold), 1))
        dummy_validation_features = np.zeros((len(y_validation_fold), 1))

        dummy_model.fit(dummy_train_features, y_train_fold)

        dummy_yes_class_index = list(dummy_model.classes_).index("yes")
        dummy_probabilities = dummy_model.predict_proba(
            dummy_validation_features
        )[:, dummy_yes_class_index]

        # Clone a fresh, unfitted copy so each fold learns only from its past.
        fold_model = clone(estimator)
        fold_model.fit(X_train_fold, y_train_fold)

        classifier = fold_model.named_steps["classifier"]
        yes_class_index = list(classifier.classes_).index("yes")
        probabilities = fold_model.predict_proba(X_validation_fold)[
            :, yes_class_index
        ]
        # Check the fixed validation-selected threshold on each future window.
        predictions = [
            "yes" if probability >= threshold else "no"
            for probability in probabilities
        ]

        precision = precision_score(
            y_validation_fold,
            predictions,
            pos_label="yes",
            zero_division=0,
        )
        recall = recall_score(
            y_validation_fold,
            predictions,
            pos_label="yes",
            zero_division=0,
        )

        matrix = confusion_matrix(
            y_validation_fold,
            predictions,
            labels=["no", "yes"],
        )
        tn, fp, fn, tp = matrix.ravel()

        average_precision = average_precision_score(
            y_validation_fold,
            probabilities,
            pos_label="yes",
        )
        roc_auc = roc_auc_score(
            y_validation_fold.eq("yes"),
            probabilities,
        )
        positive_rate = y_validation_fold.eq("yes").mean()

        dummy_average_precision = average_precision_score(
            y_validation_fold,
            dummy_probabilities,
            pos_label="yes",
        )
        dummy_roc_auc = roc_auc_score(
            y_validation_fold.eq("yes"),
            dummy_probabilities,
        )

        dummy_average_precisions.append(dummy_average_precision)
        dummy_roc_auc_scores.append(dummy_roc_auc)

        average_precisions.append(average_precision)
        roc_auc_scores.append(roc_auc)

        print(
            f"Fold {fold_number}: "
            f"train rows 0-{train_indices[-1]}, "
            f"validation rows {validation_indices[0]}-{validation_indices[-1]}, "
            f"yes rate={positive_rate:.3f}, "
            f"AP={average_precision:.3f} (dummy={dummy_average_precision:.3f}), "
            f"ROC-AUC={roc_auc:.3f} (dummy={dummy_roc_auc:.3f}), "
            f"threshold={threshold:.2f}, "
            f"precision={precision:.3f}, recall={recall:.3f}, "
            f"TN={tn}, FP={fp}, FN={fn}, TP={tp}"
        )

    print(
        f"Mean AP: model="
        f"{sum(average_precisions) / len(average_precisions):.3f}, "
        f"dummy="
        f"{sum(dummy_average_precisions) / len(dummy_average_precisions):.3f}"
    )
    print(
        f"Mean ROC-AUC: model="
        f"{sum(roc_auc_scores) / len(roc_auc_scores):.3f}, "
        f"dummy="
        f"{sum(dummy_roc_auc_scores) / len(dummy_roc_auc_scores):.3f}"
    )

# Split the chronologically ordered rows into train, validation, and test.
TRAIN_FRACTION = 0.70
VALIDATION_END_FRACTION = 0.85


def load_data() -> pd.DataFrame:
    """Load the raw dataset and create interpretable previous-contact features."""
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH, sep=";", encoding="utf-8")

    # In this dataset, 999 marks customers not contacted in a previous campaign.
    previously_contacted = data["pdays"].ne(999)

    data["previously_contacted"] = previously_contacted.astype(int)

    # Use zero for customers without a previous contact; the indicator distinguishes them.
    data["days_since_previous_contact"] = (
        data["pdays"].where(previously_contacted, 0)
    )

    return data


def split_data_chronologically(
    data: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Split rows by their original time order without shuffling."""
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = sorted(set(required_columns) - set(data.columns))

    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    train_end = int(len(data) * TRAIN_FRACTION)
    validation_end = int(len(data) * VALIDATION_END_FRACTION)

    return {
        "train": data.iloc[:train_end].copy(),
        "validation": data.iloc[train_end:validation_end].copy(),
        "test": data.iloc[validation_end:].copy(),
    }

def separate_features_and_target(
    splits: dict[str, pd.DataFrame],
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Separate input features (X) from the target (y) in each split."""
    separated = {}

    for split_name, split_data in splits.items():
        X = split_data[FEATURE_COLUMNS].copy()
        y = split_data[TARGET_COLUMN].copy()

        separated[split_name] = (X, y)

    return separated


def print_split_summary(
    splits: dict[str, pd.DataFrame],
) -> None:
    """Report each split's row range and target-class distribution."""

    # Compare numeric feature distributions across the chronological splits.
    print("\nNumeric feature distributions by split:")

    for split_name, split_data in splits.items():
        summary = (
            split_data[NUMERIC_COLUMNS]
            .describe(percentiles=[0.25, 0.50, 0.75])
            .T
        )

        print(f"\n{split_name}:")
        print(summary.to_string(float_format=lambda value: f"{value:.2f}"))


    print(f"Features used: {FEATURE_COLUMNS}")
    print(f"Target: {TARGET_COLUMN}")

    for split_name, split_data in splits.items():
        counts = split_data[TARGET_COLUMN].value_counts()
        percentages = (
            split_data[TARGET_COLUMN]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

        summary = pd.DataFrame(
            {
                "count": counts,
                "percent": percentages,
            }
        )

        print(f"\n{split_name.title()} split")
        print(f"Rows: {len(split_data)}")
        print(
            f"Original row indexes: "
            f"{split_data.index[0]}–{split_data.index[-1]}"
        )
        print(summary.to_string())




def main() -> None:
    """Load the data, make chronological splits, and report their contents."""
    data = load_data()
    # Check for features unavailable before the campaign contact.
    excluded_features = {
        "duration",
        "campaign",
        "contact",
        "month",
        "day_of_week",
        TARGET_COLUMN,
    }

    used_features = set(RAW_PDAY_FEATURE_COLUMNS)
    unexpected_features = used_features & excluded_features

    print("\nPre-campaign feature audit:")
    print("Features used:", sorted(used_features))
    print("Excluded features found:", sorted(unexpected_features))
    splits = split_data_chronologically(data)
    print_split_summary(splits)
    # Separate model inputs (X) from the target labels (y).
    separated_splits = separate_features_and_target(splits)

    # Confirm the feature and target shapes for each split.
    print("\nFeature and target shapes:")
    for split_name, (X, y) in separated_splits.items():
        print(f"{split_name}: X={X.shape}, y={y.shape}")
    # Check how the target rate changes by month in the original row order.
    print("\nTarget rate by month:")

    monthly_summary = (
        data.groupby("month", sort=False)[TARGET_COLUMN]
        .agg(
            rows="size",
            yes_count=lambda values: values.eq("yes").sum(),
            yes_rate=lambda values: values.eq("yes").mean() * 100,
        )
    )

    print(monthly_summary.to_string(float_format=lambda value: f"{value:.2f}"))
    # Check whether the positive-class rate changes over chronological periods.
    print("\nTarget rate by chronological block:")

    number_of_blocks = 10

    for block_number in range(number_of_blocks):
        start = (len(data) * block_number) // number_of_blocks
        end = (len(data) * (block_number + 1)) // number_of_blocks
        block = data.iloc[start:end]

        yes_count = int(block[TARGET_COLUMN].eq("yes").sum())
        yes_percent = block[TARGET_COLUMN].eq("yes").mean() * 100

        # Show month order as a rough guide to each block's time period.
        months = " -> ".join(
            block["month"].drop_duplicates().astype(str).tolist()
        )

        print(
            f"Block {block_number + 1}: rows {start}-{end - 1}, "
            f"yes={yes_count}/{len(block)} ({yes_percent:.2f}%), "
            f"months={months}"
        )
    # Create the selected unweighted raw-pdays model.
    model = clone(raw_pday_estimator).set_params(
        classifier__class_weight=None
    )

    X_train = splits["train"][RAW_PDAY_FEATURE_COLUMNS]
    y_train = splits["train"][TARGET_COLUMN]
    X_validation = splits["validation"][RAW_PDAY_FEATURE_COLUMNS]
    y_validation = splits["validation"][TARGET_COLUMN]

    # Use train and validation rows only; exclude the final 15% test segment.
    development_data = pd.concat(
        [splits["train"], splits["validation"]],
        ignore_index=True,
    )
    # Create an unweighted version of the same raw-pdays model.
    raw_unweighted_estimator = clone(raw_pday_estimator).set_params(
        classifier__class_weight=None
    )

    print("\nUnweighted raw-pdays logistic regression:")

    evaluate_expanding_window_cv(
        development_data,
        raw_unweighted_estimator,
        threshold=0.20,
    )

    model.fit(X_train, y_train)

    # Predict class labels and the probability of the positive class.

    classifier = model.named_steps["classifier"]
    yes_class_index = list(classifier.classes_).index("yes")
    validation_probabilities = model.predict_proba(X_validation)[:, yes_class_index]

    # Summarize precision and recall across all validation thresholds.
    precision_values, recall_values, _ = precision_recall_curve(
        y_validation,
        validation_probabilities,
        pos_label="yes",
    )
    average_precision = average_precision_score(
        y_validation,
        validation_probabilities,
        pos_label="yes",
    )

    positive_rate = y_validation.eq("yes").mean()

    print(f"\nValidation Average Precision: {average_precision:.3f}")
    print(f"Validation positive-class rate (baseline): {positive_rate:.3f}")

    # Save the curve so it can be inspected after the script finishes.
    plt.figure(figsize=(8, 6))
    plt.step(
        recall_values,
        precision_values,
        where="post",
        label=f"Logistic regression (AP={average_precision:.3f})",
    )
    plt.axhline(
        y=positive_rate,
        color="gray",
        linestyle="--",
        label=f"Positive-class rate ({positive_rate:.3f})",
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Validation Precision–Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    figure_path = Path("reports/figures/validation_precision_recall_curve.png")
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(figure_path, dpi=150)
    plt.close()

    print(f"Precision–Recall plot saved to: {figure_path}")

    # Compare how the decision threshold changes validation predictions.
    print("\nValidation results at different decision thresholds:")

    # Compare finer thresholds using the provisional recall target.
    minimum_recall = 0.50
    qualifying_thresholds = []

    for step in range(1, 100):
        threshold = step / 100

        threshold_predictions = [
            "yes" if probability >= threshold else "no"
            for probability in validation_probabilities
        ]

        precision = precision_score(
            y_validation,
            threshold_predictions,
            pos_label="yes",
            zero_division=0,
        )
        recall = recall_score(
            y_validation,
            threshold_predictions,
            pos_label="yes",
            zero_division=0,
        )

        if recall >= minimum_recall:
            matrix = confusion_matrix(
                y_validation,
                threshold_predictions,
                labels=["no", "yes"],
            )
            tn, fp, fn, tp = matrix.ravel()

            qualifying_thresholds.append(
                (threshold, precision, recall, tn, fp, fn, tp)
            )

    print(
        f"\nThreshold candidates with recall >= {minimum_recall:.2f}:"
    )
    print("threshold | precision | recall | TN | FP | FN | TP")

    for candidate in qualifying_thresholds:
        threshold, precision, recall, tn, fp, fn, tp = candidate
        print(
            f"{threshold:.2f} | {precision:.3f} | {recall:.3f} | "
            f"{tn} | {fp} | {fn} | {tp}"
        )

    if qualifying_thresholds:
        best_candidate = max(
            qualifying_thresholds,
            key=lambda candidate: (candidate[1], candidate[0]),
        )
        threshold, precision, recall, tn, fp, fn, tp = best_candidate

        print("\nBest candidate under the provisional criterion:")
        print(
            f"threshold={threshold:.2f}, "
            f"precision={precision:.3f}, recall={recall:.3f}, "
            f"TN={tn}, FP={fp}, FN={fn}, TP={tp}"
        )
    else:
        print("\nNo threshold met the minimum recall target.")
        return

    selected_threshold = best_candidate[0]

    validation_predictions = [
        "yes" if probability >= selected_threshold else "no"
        for probability in validation_probabilities
    ]

    print("\nRaw pdays logistic regression — validation results")
    print("Confusion matrix (labels: no, yes):")
    print(confusion_matrix(y_validation,validation_predictions, labels=["no", "yes"]))

    print("\nClassification report:")
    print(
        classification_report(
            y_validation,
            validation_predictions,
            labels=["no", "yes"],
            zero_division=0,
        )
    )

    print(f"ROC-AUC: {roc_auc_score(y_validation.eq('yes'), validation_probabilities):.3f}")

    # Compare categorical feature proportions across the chronological splits.
    print("\nCategorical feature distributions by split:")

    for column in CATEGORICAL_COLUMNS:
        distributions = pd.concat(
            {
                split_name: split_data[column].value_counts(normalize=True)
                for split_name, split_data in splits.items()
            },
            axis=1,
        ).fillna(0)

        distributions = distributions.sort_values(
            by="train",
            ascending=False,
        )

        print(f"\n{column} (%):")
        print((distributions * 100).to_string(float_format=lambda value: f"{value:.1f}"))

    # Treat the special pdays value separately from ordinary day counts.
    print("\nShare with pdays=999 by split:")
    for split_name, split_data in splits.items():
        sentinel_share = split_data["pdays"].eq(999).mean() * 100
        print(f"{split_name}: {sentinel_share:.1f}%")

    # Evaluate the selected model once on the untouched test split.
    # X_test, y_test = separated_splits["test"]
    #
    # test_class_index = list(classifier.classes_).index("yes")
    # test_probabilities = model.predict_proba(X_test)[:, test_class_index]
    #
    # selected_threshold = 0.20
    # test_predictions = [
    #     "yes" if probability >= selected_threshold else "no"
    #     for probability in test_probabilities
    # ]
    #
    # test_matrix = confusion_matrix(
    #     y_test,
    #     test_predictions,
    #     labels=["no", "yes"],
    # )
    # tn, fp, fn, tp = test_matrix.ravel()
    #
    # print("\nFinal test results — unweighted logistic regression")
    # print(f"Selected validation threshold: {selected_threshold:.2f}")
    # print(f"Test positive-class rate: {y_test.eq('yes').mean():.3f}")
    # print("Confusion matrix (labels: no, yes):")
    # print(test_matrix)
    #
    # print("\nClassification report:")
    # print(
    #     classification_report(
    #         y_test,
    #         test_predictions,
    #         labels=["no", "yes"],
    #         zero_division=0,
    #     )
    # )
    #
    # print(f"Test TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    # print(f"Test ROC-AUC: {roc_auc_score(y_test.eq('yes'), test_probabilities):.3f}")
    # print(
    #     "Test Average Precision: "
    #     f"{average_precision_score(y_test, test_probabilities, pos_label='yes'):.3f}"
    # )


if __name__ == "__main__":
    main()