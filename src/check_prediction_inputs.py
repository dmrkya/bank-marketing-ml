"""Check how the prediction flow handles invalid and unseen inputs."""

import warnings

import pandas as pd

from predict import load_model_artifact, predict_customers


VALID_CUSTOMER = {
    "age": 37,
    "job": "services",
    "marital": "married",
    "education": "high.school",
    "default": "no",
    "housing": "yes",
    "loan": "no",
    "pdays": 999,
    "previous": 0,
    "poutcome": "nonexistent",
    "emp.var.rate": 1.1,
    "cons.price.idx": 93.994,
    "cons.conf.idx": -36.4,
    "euribor3m": 4.857,
    "nr.employed": 5191.0,
}


def check_rejected_input(
    name: str,
    customer: dict[str, object],
    artifact: dict[str, object],
) -> None:
    """Confirm an invalid row stops with a clear ValueError."""
    try:
        predict_customers(pd.DataFrame([customer]), artifact)
    except ValueError as error:
        print(f"PASS: {name} rejected: {error}")
    else:
        print(f"FAIL: {name} was not rejected")


def main() -> None:
    """Exercise missing-column, missing-value, and unknown-category cases."""
    artifact = load_model_artifact()

    # Case 1: remove a required feature.
    missing_column_customer = {
        key: value
        for key, value in VALID_CUSTOMER.items()
        if key != "job"
    }
    check_rejected_input(
        "Missing job column",
        missing_column_customer,
        artifact,
    )

    # Case 2: leave a required feature empty.
    missing_value_customer = {
        **VALID_CUSTOMER,
        "job": None,
    }
    check_rejected_input(
        "Missing job value",
        missing_value_customer,
        artifact,
    )

    # Case 3: use a category that was not in the training data.
    unknown_category_customer = {
        **VALID_CUSTOMER,
        "job": "data_scientist",
    }

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        result = predict_customers(
            pd.DataFrame([unknown_category_customer]),
            artifact,
        )

    warning_found = any(
        "not seen during training" in str(item.message)
        for item in caught_warnings
    )

    if warning_found:
        print("PASS: Unknown category produced a warning.")
    else:
        print("FAIL: Unknown category warning was not detected.")

    print(
        "Prediction with unknown category: "
        f"{result.iloc[0]['predicted_class']} "
        f"(probability="
        f"{result.iloc[0]['subscription_probability']:.3f})"
    )


if __name__ == "__main__":
    main()