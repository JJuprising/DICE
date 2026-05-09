from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score


def predictive_metrics(y_true: np.ndarray, probabilities: np.ndarray, n_alternatives: int) -> dict:
    labels = list(range(n_alternatives))
    y_prob = np.clip(probabilities, 1e-12, 1.0)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    y_pred = y_prob.argmax(axis=1)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "cross_entropy": float(log_loss(y_true, y_prob, labels=labels)),
    }
    try:
        out["auc_macro_ovr"] = float(
            roc_auc_score(y_true, y_prob, labels=labels, multi_class="ovr", average="macro")
        )
        out["auc_weighted_ovr"] = float(
            roc_auc_score(y_true, y_prob, labels=labels, multi_class="ovr", average="weighted")
        )
    except ValueError:
        out["auc_macro_ovr"] = None
        out["auc_weighted_ovr"] = None
    return out
