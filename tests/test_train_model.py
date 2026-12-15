"""Tests for validation-based threshold selection."""

import pytest

from train_model import select_threshold


def test_select_threshold_meets_recall_and_maximizes_precision() -> None:
    """The chosen threshold must meet recall and prefer maximum precision."""
    y_true = ["no", "yes", "no", "yes"]
    probabilities = [0.50, 0.60, 0.10, 0.91]

    result = select_threshold(y_true, probabilities)

    # Threshold 0.91 predicts only the highest-scored positive:
    # precision=1.0 and recall=0.5.
    assert result["threshold"] == pytest.approx(0.91)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(0.5)


def test_select_threshold_fails_if_minimum_recall_cannot_be_reached() -> None:
    """The function should explain when no threshold meets the recall rule."""
    y_true = ["no", "yes"]
    probabilities = [0.0, 0.0]

    with pytest.raises(ValueError, match="No threshold reached"):
        select_threshold(y_true, probabilities)