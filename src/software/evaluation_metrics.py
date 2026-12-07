"""Metrics for comparing Python, HLS, and FPGA predictions.

This module intentionally has no machine-learning or hardware dependencies so
it can run in CI and can also be used to summarize saved batch results.
"""

from __future__ import annotations

from statistics import mean
from typing import Iterable, Mapping, Sequence


def classification_metrics(
    records: Iterable[Mapping[str, int]],
    true_key: str,
    prediction_key: str,
    labels: Sequence[int] = (0, 1, 2),
) -> dict:
    """Return accuracy, per-class metrics, macro metrics, and a confusion matrix."""
    labels = tuple(labels)
    index = {label: position for position, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    total = 0
    correct = 0

    for record in records:
        true_value = int(record[true_key])
        predicted_value = int(record[prediction_key])
        if true_value not in index or predicted_value not in index:
            raise ValueError(
                f"Unknown class: true={true_value}, predicted={predicted_value}"
            )

        matrix[index[true_value]][index[predicted_value]] += 1
        total += 1
        correct += int(true_value == predicted_value)

    per_class = {}
    precisions = []
    recalls = []
    f1_scores = []

    for label in labels:
        position = index[label]
        true_positive = matrix[position][position]
        false_positive = sum(row[position] for row in matrix) - true_positive
        false_negative = sum(matrix[position]) - true_positive

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        per_class[str(label)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(matrix[position]),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "per_class": per_class,
        "macro_precision": mean(precisions) if precisions else 0.0,
        "macro_recall": mean(recalls) if recalls else 0.0,
        "macro_f1": mean(f1_scores) if f1_scores else 0.0,
        "confusion_matrix": matrix,
    }


def agreement_rate(
    records: Iterable[Mapping[str, int]],
    left_key: str,
    right_key: str,
) -> float:
    """Return the fraction of records where two prediction columns agree."""
    rows = list(records)
    if not rows:
        return 0.0
    return sum(int(row[left_key] == row[right_key]) for row in rows) / len(rows)


def latency_summary(
    records: Iterable[Mapping[str, float]],
    key: str = "video_to_fpga_done_ms",
) -> dict:
    """Summarize average, median, p95, range, and sequential throughput."""
    values = sorted(float(row[key]) for row in records if row.get(key) is not None)
    if not values:
        raise ValueError(f"No numeric latency values found for {key!r}.")

    middle = len(values) // 2
    median = (
        values[middle]
        if len(values) % 2
        else (values[middle - 1] + values[middle]) / 2
    )

    percentile_position = (len(values) - 1) * 0.95
    lower = int(percentile_position)
    upper = min(lower + 1, len(values) - 1)
    fraction = percentile_position - lower
    p95 = values[lower] + (values[upper] - values[lower]) * fraction

    average = sum(values) / len(values)
    return {
        "samples": len(values),
        "average_ms": average,
        "median_ms": median,
        "p95_ms": p95,
        "min_ms": values[0],
        "max_ms": values[-1],
        "sequential_fps": 1000.0 / average if average else 0.0,
    }
