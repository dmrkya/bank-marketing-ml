"""Streamlit form for one-customer subscription predictions."""

import pandas as pd
import streamlit as st

from predict import load_model_artifact, predict_customers


st.set_page_config(
    page_title="Bank Marketing Predictor",
    page_icon="📊",
    layout="wide",
)


def get_category_options(artifact: dict[str, object]) -> dict[str, list[str]]:
    """Read the fitted encoder's categories for the form dropdowns."""
    preprocessor = artifact["model"].named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["categorical"]

    categorical_columns = next(
        columns
        for name, _, columns in preprocessor.transformers_
        if name == "categorical"
    )

    return {
        column: [str(value) for value in categories]
        for column, categories in zip(categorical_columns, encoder.categories_)
    }


def select_category(
    label: str,
    options: list[str],
    preferred_value: str | None = None,
) -> str:
    """Show a dropdown and use a preferred default when it is available."""
    if not options:
        st.error(f"No trained categories are available for {label}.")
        st.stop()

    default_index = (
        options.index(preferred_value)
        if preferred_value in options
        else 0
    )

    return st.selectbox(label, options, index=default_index)


st.title("Bank Marketing Subscription Predictor")
st.write(
    "Enter information available before a new campaign contact. "
    "The app returns the model's estimated probability and its threshold-based prediction."
)

st.warning(
    "Educational prototype: historical periods in this dataset differ substantially. "
    "Treat predictions as demonstrations, not as reliable campaign decisions."
)

try:
    artifact = load_model_artifact()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

category_options = get_category_options(artifact)

# Update the history fields before the user submits a prediction.
previously_contacted = st.checkbox(
    "Customer was contacted in a previous campaign",
    value=False,
)

with st.form("customer_prediction_form"):
    st.subheader("Customer profile")

    profile_left, profile_right = st.columns(2)

    with profile_left:
        age = st.number_input(
            "Age",
            min_value=17,
            max_value=100,
            value=37,
            step=1,
        )
        job = select_category(
            "Job",
            category_options["job"],
            "services",
        )
        marital = select_category(
            "Marital status",
            category_options["marital"],
            "married",
        )
        education = select_category(
            "Education",
            category_options["education"],
            "high.school",
        )

    with profile_right:
        default = select_category(
            "Has credit in default?",
            category_options["default"],
            "no",
        )
        housing = select_category(
            "Has a housing loan?",
            category_options["housing"],
            "yes",
        )
        loan = select_category(
            "Has a personal loan?",
            category_options["loan"],
            "no",
        )

    st.subheader("Previous campaign history")

    if previously_contacted:
        history_left, history_right = st.columns(2)

        with history_left:
            pdays = st.number_input(
                "Days since the previous contact",
                min_value=0,
                max_value=999,
                value=14,
                step=1,
                help="Enter 999 when the dataset records no day count, even if previous contacts exist.",
            )
            previous = st.number_input(
                "Number of contacts in previous campaigns",
                min_value=1,
                value=1,
                step=1,
            )

        with history_right:
            prior_outcome_options = [
                value
                for value in category_options["poutcome"]
                if value != "nonexistent"
            ]
            poutcome = select_category(
                "Outcome of the previous campaign",
                prior_outcome_options,
                "failure",
            )
    else:
        # Use the dataset's sentinel and matching history values.
        pdays = 999
        previous = 0
        poutcome = "nonexistent"

        st.caption(
            "No previous contact is represented as pdays=999, "
            "previous=0, and poutcome='nonexistent'."
        )

    st.subheader("Economic indicators")

    economy_left, economy_right = st.columns(2)

    with economy_left:
        emp_var_rate = st.number_input(
            "Employment variation rate",
            value=1.1,
            format="%.3f",
        )
        cons_price_idx = st.number_input(
            "Consumer price index",
            value=93.994,
            format="%.3f",
        )
        cons_conf_idx = st.number_input(
            "Consumer confidence index",
            value=-36.4,
            format="%.3f",
        )

    with economy_right:
        euribor3m = st.number_input(
            "3-month Euribor rate",
            value=4.857,
            format="%.3f",
        )
        nr_employed = st.number_input(
            "Number of employees",
            value=5191.0,
            format="%.1f",
        )

    submitted = st.form_submit_button("Predict subscription")

if submitted:
    customer = {
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome,
        "emp.var.rate": emp_var_rate,
        "cons.price.idx": cons_price_idx,
        "cons.conf.idx": cons_conf_idx,
        "euribor3m": euribor3m,
        "nr.employed": nr_employed,
    }

    try:
        result = predict_customers(pd.DataFrame([customer]), artifact).iloc[0]
    except (ValueError, KeyError) as error:
        st.error(f"Could not generate a prediction: {error}")
    else:
        probability = float(result["subscription_probability"])
        threshold = float(result["decision_threshold"])
        predicted_class = str(result["predicted_class"])

        st.subheader("Prediction result")
        st.metric("Estimated subscription probability", f"{probability:.1%}")
        st.write(f"Decision threshold: **{threshold:.2f}**")

        if predicted_class == "yes":
            st.success("Model prediction: **yes**")
        else:
            st.info("Model prediction: **no**")