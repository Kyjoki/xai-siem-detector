import numpy as np
from src.metrics import evaluate, select_threshold

Y = np.array([0] * 100 + [1] * 4)
SCORE = np.concatenate([np.linspace(0, 0.5, 99), [0.9], [0.3, 0.7, 0.8, 0.95]])


def test_threshold_keeps_false_alarms_within_budget():
    """The chosen threshold respects the FPR limit."""
    threshold = select_threshold(Y, SCORE, max_fpr=0.01)

    result = evaluate(Y, SCORE, threshold)

    assert result["FPR"] <= 0.01
    assert result["Recall"] == 0.75


def test_threshold_with_zero_budget_flags_no_benign_flow():
    """A zero budget allows no false alarm."""
    threshold = select_threshold(Y, SCORE, max_fpr=0.0)

    assert evaluate(Y, SCORE, threshold)["FPR"] == 0.0


def test_perfect_scores_give_perfect_metrics():
    """Sanity check of the metric function."""
    y = np.array([0, 0, 1, 1])

    result = evaluate(y, y.astype(float), 0.5)

    assert result["PR-AUC"] == result["Precision"] == result["Macro F1"] == 1.0
