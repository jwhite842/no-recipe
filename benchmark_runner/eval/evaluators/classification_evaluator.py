"""Classification evaluator plugin — accuracy + macro-F1.

Ported from bench/benchmark/metrics.py.
"""

from __future__ import annotations

from typing import Any

from ..metrics import MetricResult
from .task_plugins import BaseTaskEvaluator


class ClassificationEvaluator(BaseTaskEvaluator):
    """Compute accuracy and macro-F1 for classification tasks."""

    name = "classification"

    def evaluate(self, results: list[Any]) -> dict[str, MetricResult]:
        predictions = [r.output.strip() for r in results]
        ground_truths = [r.expected.strip() if r.expected else "" for r in results]

        correct = sum(1 for p, g in zip(predictions, ground_truths) if p == g)
        accuracy = correct / len(predictions) if predictions else 0.0

        labels = sorted(set(ground_truths))
        per_class_f1: list[float] = []
        for label in labels:
            tp = sum(1 for p, g in zip(predictions, ground_truths) if p == label and g == label)
            fp_ = sum(1 for p, g in zip(predictions, ground_truths) if p == label and g != label)
            fn_ = sum(1 for p, g in zip(predictions, ground_truths) if p != label and g == label)
            prec = tp / (tp + fp_) if (tp + fp_) else 0.0
            rec = tp / (tp + fn_) if (tp + fn_) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            per_class_f1.append(f1)

        macro_f1 = sum(per_class_f1) / len(per_class_f1) if per_class_f1 else 0.0

        return {
            "accuracy": MetricResult(name="accuracy", value=round(accuracy, 4), count=len(results)),
            "macro_f1": MetricResult(name="macro_f1", value=round(macro_f1, 4), count=len(results)),
        }
