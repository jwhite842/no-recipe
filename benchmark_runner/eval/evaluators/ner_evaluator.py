"""NER evaluator plugin — entity-level precision / recall / F1.

Ported from bench/benchmark/metrics.py.
"""

from __future__ import annotations

import json
from typing import Any

from ..metrics import MetricResult
from .task_plugins import BaseTaskEvaluator


class NEREntityEvaluator(BaseTaskEvaluator):
    """Compute entity-level P/R/F1 with case-insensitive span matching."""

    name = "ner_entity"

    def evaluate(self, results: list[Any]) -> dict[str, MetricResult]:
        tp = fp = fn = 0

        for r in results:
            pred_set = _parse_entities(r.output)
            gold_set = _parse_entities(r.expected) if r.expected else set()

            tp += len(pred_set & gold_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        return {
            "entity_precision": MetricResult(name="entity_precision", value=round(precision, 4), count=len(results)),
            "entity_recall": MetricResult(name="entity_recall", value=round(recall, 4), count=len(results)),
            "entity_f1": MetricResult(name="entity_f1", value=round(f1, 4), count=len(results)),
        }


def _parse_entities(text: str | None) -> set[tuple[str, str]]:
    """Parse entity output into a set of (span, label) tuples.

    Handles both ``{label: [span, ...]}`` dicts (private HTTP NER output) and
    ``[[span, label], ...]`` lists (bench ground-truth format).
    """
    if not text:
        return set()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return set()

    entities: set[tuple[str, str]] = set()
    if isinstance(data, dict):
        for label, spans in data.items():
            if isinstance(spans, list):
                for span in spans:
                    s = str(span).strip().lower()
                    entities.add((s, label))
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                entities.add((str(item[0]).strip().lower(), str(item[1])))
    return entities
