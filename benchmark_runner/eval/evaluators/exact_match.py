"""Exact match evaluator."""

from typing import Any

from ...tinker.inference import InferenceResult
from ..metrics import MetricResult


class ExactMatchEvaluator:
    """
    Evaluates exact match between outputs and expected.
    
    Supports various normalization options.
    """
    
    def __init__(
        self,
        normalize_whitespace: bool = True,
        case_sensitive: bool = True,
        strip_quotes: bool = False,
    ):
        self.normalize_whitespace = normalize_whitespace
        self.case_sensitive = case_sensitive
        self.strip_quotes = strip_quotes
    
    def _normalize(self, text: str) -> str:
        """Normalize text for comparison."""
        if self.normalize_whitespace:
            text = " ".join(text.strip().split())
        
        if not self.case_sensitive:
            text = text.lower()
        
        if self.strip_quotes:
            text = text.strip("\"'")
        
        return text
    
    def evaluate(self, results: list[InferenceResult]) -> dict[str, MetricResult]:
        """Evaluate exact match for all results."""
        
        paired = [(r.output, r.expected) for r in results if r.expected is not None]
        
        if not paired:
            return {}
        
        matches = [
            1 if self._normalize(output) == self._normalize(expected) else 0
            for output, expected in paired
        ]
        
        rate = sum(matches) / len(matches)
        
        return {
            "exact_match": MetricResult(
                name="exact_match",
                value=rate,
                count=len(matches),
                details={"n_matches": sum(matches)},
            )
        }
    
    def evaluate_single(self, output: str, expected: str) -> bool:
        """Check if a single output matches expected."""
        return self._normalize(output) == self._normalize(expected)
