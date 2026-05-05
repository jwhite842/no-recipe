"""Extraction evaluator plugin — exact match + token-level F1.

Designed for SQuAD-style extractive QA where the model returns a text
span and we compare against a gold answer string.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

from ..metrics import MetricResult
from .task_plugins import BaseTaskEvaluator


def _normalize(s: str) -> str:
    """Lower-case, strip articles/punctuation/extra whitespace."""
    s = s.lower()
    # remove articles
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # remove punctuation
    s = s.translate(str.maketrans("", "", string.punctuation))
    # collapse whitespace
    return " ".join(s.split())


def _token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize(prediction).split()
    gold_tokens = _normalize(ground_truth).split()

    if not gold_tokens and not pred_tokens:
        return 1.0
    if not gold_tokens or not pred_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0

    precision = n_common / len(pred_tokens)
    recall = n_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


class ExtractionEvaluator(BaseTaskEvaluator):
    """Compute normalised exact match and token-level F1 for extraction tasks."""

    name = "extraction"

    def evaluate(self, results: list[Any]) -> dict[str, MetricResult]:
        em_scores: list[float] = []
        f1_scores: list[float] = []

        for r in results:
            pred = (r.output or "").strip()
            gold = (r.expected or "").strip()

            em = 1.0 if _normalize(pred) == _normalize(gold) else 0.0
            f1 = _token_f1(pred, gold)

            em_scores.append(em)
            f1_scores.append(f1)

        n = len(results)
        avg_em = sum(em_scores) / n if n else 0.0
        avg_f1 = sum(f1_scores) / n if n else 0.0

        return {
            "extraction_em": MetricResult(
                name="extraction_em",
                value=round(avg_em, 4),
                count=n,
                details={"n_exact": int(sum(em_scores))},
            ),
            "token_f1": MetricResult(
                name="token_f1",
                value=round(avg_f1, 4),
                count=n,
            ),
        }
