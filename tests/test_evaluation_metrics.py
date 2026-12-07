from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "software"))

from evaluation_metrics import (  # noqa: E402
    agreement_rate,
    classification_metrics,
    latency_summary,
)


def sample_predictions():
    return [
        {"true": 0, "python": 0, "hls": 0, "fpga": 1},
        {"true": 0, "python": 1, "hls": 1, "fpga": 1},
        {"true": 1, "python": 1, "hls": 1, "fpga": 2},
        {"true": 1, "python": 2, "hls": 2, "fpga": 2},
        {"true": 2, "python": 2, "hls": 2, "fpga": 0},
        {"true": 2, "python": 0, "hls": 0, "fpga": 0},
    ]


def test_classification_metrics_and_confusion_matrix():
    metrics = classification_metrics(sample_predictions(), "true", "python")

    assert metrics["total"] == 6
    assert metrics["accuracy"] == 0.5
    assert metrics["confusion_matrix"] == [
        [1, 1, 0],
        [0, 1, 1],
        [1, 0, 1],
    ]
    assert metrics["per_class"]["2"]["recall"] == 0.5
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_agreement_is_computed_between_any_two_predictors():
    rows = sample_predictions()
    assert agreement_rate(rows, "python", "hls") == 1.0
    assert agreement_rate(rows, "python", "fpga") == 0.5


def test_latency_summary_reports_tail_latency_and_throughput():
    summary = latency_summary(
        [{"latency": value} for value in (100, 200, 300, 400)],
        key="latency",
    )

    assert summary["samples"] == 4
    assert summary["average_ms"] == 250.0
    assert summary["median_ms"] == 250.0
    assert summary["p95_ms"] == 385.0
    assert summary["min_ms"] == 100.0
    assert summary["max_ms"] == 400.0
    assert summary["sequential_fps"] == 4.0
