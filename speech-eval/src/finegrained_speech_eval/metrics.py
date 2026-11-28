from __future__ import annotations

from collections import Counter


def compute_metrics(
    y_true: list[str], y_pred: list[str], *, macro_labels: list[str] | tuple[str, ...] | None = None
) -> dict:
    """Compute classification metrics while retaining unexpected predictions.

    ``macro_labels`` controls only the classes included in macro/weighted
    averages.  The confusion matrix always includes every observed prediction,
    such as ``__invalid__``, so malformed model responses remain visible and
    count as incorrect in accuracy.
    """
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("true and predicted labels must be non-empty and have equal length")
    average_labels = list(dict.fromkeys(macro_labels)) if macro_labels is not None else None
    labels = sorted(set(y_true) | set(y_pred) | set(average_labels or ()))
    matrix = [[sum(t == actual and p == predicted for t, p in zip(y_true, y_pred))
               for predicted in labels] for actual in labels]
    per_class = {}
    supports = Counter(y_true)
    for index, label in enumerate(labels):
        tp = matrix[index][index]
        fp = sum(matrix[row][index] for row in range(len(labels))) - tp
        fn = sum(matrix[index]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": supports[label]}
    total = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    average_labels = average_labels or labels
    macro = {key: sum(per_class[label][key] for label in average_labels) / len(average_labels) for key in ("precision", "recall", "f1")}
    weighted = {key: sum(per_class[label][key] * per_class[label]["support"] for label in average_labels) / total for key in ("precision", "recall", "f1")}
    return {"count": total, "accuracy": correct / total, "labels": labels, "confusion_matrix": matrix,
            "macro_avg": macro, "weighted_avg": weighted, "average_labels": average_labels, "per_class": per_class}
