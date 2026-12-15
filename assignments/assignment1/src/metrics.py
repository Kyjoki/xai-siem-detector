"""Imbalance-aware metrics and validation-based threshold selection."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

# Operating point: catch as many attacks as possible while at most 1% of benign flows
# raise an alarm.
MAX_FPR = 0.01


def select_threshold(y: np.ndarray, score: np.ndarray, max_fpr: float = MAX_FPR) -> float:
    """Threshold with the highest recall whose false positive rate stays within max_fpr."""
    # roc_curve lists every distinct threshold with its false positive rate, from high to low.
    fpr, _, thresholds = roc_curve(y, score, drop_intermediate=False)
    # The lowest threshold that still respects the FPR budget gives the highest recall.
    return float(thresholds[fpr <= max_fpr][-1])


def evaluate(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    """PR-AUC is threshold-free; the other metrics use score >= threshold."""
    # Hard decision: a flow is flagged as an attack when its score reaches the threshold.
    predicted = score >= threshold
    benign = y == 0
    return {
        "PR-AUC": float(average_precision_score(y, score)),
        "Precision": float(precision_score(y, predicted, zero_division=0)),
        "Recall": float(recall_score(y, predicted)),
        "Macro F1": float(f1_score(y, predicted, average="macro")),
        "Weighted F1": float(f1_score(y, predicted, average="weighted")),
        # Share of benign flows that raise a false alarm.
        "FPR": float(predicted[benign].mean()),
    }
