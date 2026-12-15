"""Check prediction outputs on a reproducible sample of validation features."""

from prepare_data import load_data, split_data_chronologically
from predict import load_model_artifact, predict_customers


SAMPLE_SIZE = 10
RANDOM_SEED = 42


def main() -> None:
    """Sample validation features and inspect their prediction outputs."""
    data = load_data()
    splits = split_data_chronologically(data)
    validation_data = splits["validation"]

    artifact = load_model_artifact()
    feature_columns = artifact["feature_columns"]

    # Sample only model inputs. The target column "y" is deliberately excluded.
    sampled_features = validation_data.loc[:, feature_columns].sample(
        n=min(SAMPLE_SIZE, len(validation_data)),
        random_state=RANDOM_SEED,
    )

    results = predict_customers(sampled_features, artifact)
    results.insert(0, "validation_row_index", sampled_features.index.tolist())

    print("Random validation rows passed through the prediction flow:")
    print(
        results[
            [
                "validation_row_index",
                "subscription_probability",
                "decision_threshold",
                "predicted_class",
            ]
        ].to_string(index=False)
    )

    print("\nPredicted class counts:")
    print(
        results["predicted_class"]
        .value_counts()
        .reindex(["no", "yes"], fill_value=0)
        .to_string()
    )


if __name__ == "__main__":
    main()