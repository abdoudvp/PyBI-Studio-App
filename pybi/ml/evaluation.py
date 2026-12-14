"""Metrics on held-out data, with the meaning and limits of each one."""

from __future__ import annotations

import numpy as np
from sklearn import metrics as sk

MEANING = {
    "MAE": "Average size of the error, in the unit of the target. Easy to read; treats all errors alike.",
    "RMSE": "Like MAE but large errors weigh more. If it is far above MAE, a few predictions are very wrong.",
    "R²": "Share of the variation explained. 1 is perfect, 0 is no better than the average, below 0 is worse.",
    "Accuracy": "Share of correct predictions. Misleading when one class is much more common.",
    "Precision": "When the model predicts this class, how often it is right. Matters when false alarms are costly.",
    "Recall": "Of the real members of this class, how many were found. Matters when missing one is costly.",
    "F1-score": "Balance of precision and recall. Low if either one is low.",
    "Balanced accuracy": "Average recall over the classes. Fair when classes have different sizes.",
    "ROC AUC": "Chance that a random positive is ranked above a random negative. 0.5 is guessing.",
}


def beats_baseline(results: dict[str, float], baseline: dict[str, float]) -> bool:
    """Judge with RMSE, or balanced accuracy because plain accuracy hides rare classes."""
    if "RMSE" in results:
        return results["RMSE"] < baseline["RMSE"]
    return results["Balanced accuracy"] > baseline["Balanced accuracy"] + 0.01


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    varies = len(actual) >= 2 and np.ptp(actual) > 0  # otherwise R² divides by zero
    return {
        "MAE": float(sk.mean_absolute_error(actual, predicted)),
        "RMSE": float(sk.mean_squared_error(actual, predicted) ** 0.5),
        "R²": float(sk.r2_score(actual, predicted)) if varies else float("nan"),
    }


def classification_metrics(actual: np.ndarray, predicted: np.ndarray, positive: str | None) -> dict[str, float]:
    """`positive` selects the class for binary metrics. None means the macro average."""
    present = sorted(set(actual))
    if positive is None:  # plain average over the classes found in the test set
        options = {"average": "macro", "labels": present}
    else:
        options = {"average": "macro", "labels": [positive]}  # a single class, so no averaging happens
    precision, recall, f1, _ = sk.precision_recall_fscore_support(actual, predicted, zero_division=0, **options)
    return {
        "Accuracy": float(np.mean(actual == predicted)),
        "Precision": float(precision), "Recall": float(recall), "F1-score": float(f1),
        "Balanced accuracy": float(np.mean([np.mean(predicted[actual == c] == c) for c in present])),
    }


def undefined_notes(actual: np.ndarray, predicted: np.ndarray, classes: list[str]) -> list[str]:
    """Explain zeros that come from an empty denominator rather than from bad results."""
    notes = []
    never = [c for c in classes if c in set(actual) and c not in set(predicted)]
    absent = [c for c in classes if c not in set(actual)]
    if never:
        notes.append(f"The model never predicted: {', '.join(never)}. Precision for such a class is undefined and shown as 0.")
    if absent:
        notes.append(f"The test set has no example of: {', '.join(absent)}. Results say nothing about these classes.")
    return notes


def per_class_table(actual: np.ndarray, predicted: np.ndarray, classes: list[str]) -> list[dict]:
    precision, recall, f1, support = sk.precision_recall_fscore_support(actual, predicted, labels=classes, zero_division=0)
    return [
        {"Class": c, "Precision": float(p), "Recall": float(r), "F1-score": float(f), "Test rows": int(s)}
        for c, p, r, f, s in zip(classes, precision, recall, f1, support)
    ]
