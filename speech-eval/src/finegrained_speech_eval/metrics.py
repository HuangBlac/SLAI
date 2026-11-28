from __future__ import annotations

from collections import Counter


def compute_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("true and predicted labels must be non-empty and have equal length")
    labels = sorted(set(y_true) | set(y_pred))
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
    macro = {key: sum(item[key] for item in per_class.values()) / len(labels) for key in ("precision", "recall", "f1")}
    weighted = {key: sum(item[key] * item["support"] for item in per_class.values()) / total for key in ("precision", "recall", "f1")}
    return {"count": total, "accuracy": correct / total, "labels": labels, "confusion_matrix": matrix,
            "macro_avg": macro, "weighted_avg": weighted, "per_class": per_class}
