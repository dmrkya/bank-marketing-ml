"""Regression tests for entering campaign history before prediction."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import predict
from train_model import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, build_model


@pytest.fixture
def app(monkeypatch):
    features = pd.DataFrame({
        **{name: ["no"] * 3 for name in CATEGORICAL_COLUMNS},
        **{name: [1, 2, 3] for name in NUMERIC_COLUMNS},
        "poutcome": ["nonexistent", "failure", "success"],
    })
    model = build_model().fit(features, ["no", "no", "yes"])
    monkeypatch.setattr(predict, "load_model_artifact", lambda: {"model": model})
    calls = []

    def record_prediction(customers, artifact):
        calls.append(customers.iloc[0])
        return customers.assign(
            subscription_probability=0.1, decision_threshold=0.2, predicted_class="no"
        )

    monkeypatch.setattr(predict, "predict_customers", record_prediction)
    page = AppTest.from_file(str(Path(predict.__file__).with_name("app.py"))).run()
    assert not page.exception
    return page, calls


@pytest.mark.parametrize("days", [999, 12])
def test_history_can_be_entered_before_first_prediction(app, days):
    page, calls = app
    assert not page.get("form")[0].get("checkbox")
    page.checkbox[0].check().run()
    assert not calls
    inputs = {widget.label: widget for widget in page.number_input}
    field = inputs["Days since the previous contact"]
    assert field.max >= days
    field.set_value(days)
    inputs["Number of contacts in previous campaigns"].set_value(2)
    page.button[0].click().run()
    assert not page.exception
    assert len(calls) == 1
    assert calls[0][["pdays", "previous", "poutcome"]].tolist() == [days, 2, "failure"]


def test_no_previous_campaign(app):
    page, calls = app
    page.button[0].click().run()
    assert not page.exception
    assert calls[0][["pdays", "previous", "poutcome"]].tolist() == [999, 0, "nonexistent"]
