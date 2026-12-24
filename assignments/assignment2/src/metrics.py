"""Threshold choice on validation and the metrics of the test tables."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Threshold with the highest F1. Call it on the validation split only."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    # The last precision/recall pair has no threshold, so it is dropped.
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1.argmax()])


def evaluate(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    """PR-AUC needs no threshold; the other metrics raise an alert when score >= threshold."""
    y, alert = np.asarray(y), np.asarray(score) >= threshold
    return {
        "PR-AUC": float(average_precision_score(y, score)),
        "F1": float(f1_score(y, alert, zero_division=0)),
        "Precision": float(precision_score(y, alert, zero_division=0)),
        "Recall": float(recall_score(y, alert, zero_division=0)),
        "FPR": float(alert[y == 0].mean()),  # share of clean inputs that raise an alert
    }


def alerts_per_10k(share_positive: float, recall: float, fpr: float) -> float:
    """Expected alerts in 10,000 inputs: true alerts plus false alarms."""
    return 10_000 * (share_positive * recall + (1 - share_positive) * fpr)
