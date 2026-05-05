"""Plugin system for task-specific evaluators."""

from abc import ABC, abstractmethod
from typing import Any, Type

from ..metrics import MetricResult
from ...tinker.inference import InferenceResult


class BaseTaskEvaluator(ABC):
    """
    Base class for custom task-specific evaluators.
    
    Implement this to add domain-specific evaluation logic.
    
    Example:
        class CodeExecutionEvaluator(BaseTaskEvaluator):
            name = "code_execution"
            
            def evaluate(self, results):
                # Run code and check outputs
                pass
    """
    
    name: str = "base"
    
    @abstractmethod
    def evaluate(self, results: list[InferenceResult]) -> dict[str, MetricResult]:
        """
        Evaluate results and return custom metrics.
        
        Args:
            results: List of inference results
            
        Returns:
            Dict mapping metric name to MetricResult
        """
        pass
    
    def evaluate_single(self, result: InferenceResult) -> dict[str, Any]:
        """
        Evaluate a single result.
        
        Override for custom single-result evaluation.
        """
        return {}


class TaskPluginRegistry:
    """
    Registry for task-specific evaluator plugins.
    
    Usage:
        # Register a plugin
        TaskPluginRegistry.register(MyCustomEvaluator)
        
        # Get a plugin by name
        evaluator = TaskPluginRegistry.get("my_task")
    """
    
    _plugins: dict[str, Type[BaseTaskEvaluator]] = {}
    
    @classmethod
    def register(cls, evaluator_class: Type[BaseTaskEvaluator]) -> None:
        """Register a task evaluator plugin."""
        cls._plugins[evaluator_class.name] = evaluator_class
    
    @classmethod
    def get(cls, name: str) -> BaseTaskEvaluator | None:
        """Get an evaluator by name."""
        if name in cls._plugins:
            return cls._plugins[name]()
        return None
    
    @classmethod
    def list_plugins(cls) -> list[str]:
        """List all registered plugin names."""
        return list(cls._plugins.keys())
    
    @classmethod
    def clear(cls) -> None:
        """Clear all registered plugins."""
        cls._plugins.clear()


# Example built-in plugins

class KeywordPresenceEvaluator(BaseTaskEvaluator):
    """Check if outputs contain required keywords."""
    
    name = "keyword_presence"
    
    def __init__(self, keywords: list[str] | None = None):
        self.keywords = keywords or []
    
    def evaluate(self, results: list[InferenceResult]) -> dict[str, MetricResult]:
        if not self.keywords:
            return {}
        
        matches = []
        for r in results:
            output_lower = r.output.lower()
            has_all = all(kw.lower() in output_lower for kw in self.keywords)
            matches.append(1 if has_all else 0)
        
        rate = sum(matches) / len(matches) if matches else 0.0
        
        return {
            "keyword_presence_rate": MetricResult(
                name="keyword_presence_rate",
                value=rate,
                count=len(matches),
                details={"keywords": self.keywords, "n_with_keywords": sum(matches)},
            )
        }


class HallucinationDetector(BaseTaskEvaluator):
    """
    Simple heuristic hallucination detection.
    
    Checks for:
    - Fabricated citations/references
    - Confidence markers without basis
    - Known hallucination patterns
    """
    
    name = "hallucination_detection"
    
    # Patterns that often indicate hallucination
    SUSPICIOUS_PATTERNS = [
        r"according to .{0,50}(2024|2025|2026)",  # Future dates in citations
        r"study (shows|found|demonstrates).{0,100}%",  # Fabricated statistics
        r"ISBN[:\s]+[\d-]+",  # Made-up ISBNs
        r"DOI[:\s]+10\.\d+",  # Made-up DOIs
    ]
    
    def __init__(self, blacklist_phrases: list[str] | None = None):
        import re
        self.blacklist_phrases = blacklist_phrases or []
        self.patterns = [re.compile(p, re.IGNORECASE) for p in self.SUSPICIOUS_PATTERNS]
    
    def evaluate(self, results: list[InferenceResult]) -> dict[str, MetricResult]:
        flags = []
        
        for r in results:
            is_suspicious = False
            
            # Check patterns
            for pattern in self.patterns:
                if pattern.search(r.output):
                    is_suspicious = True
                    break
            
            # Check blacklist phrases
            if not is_suspicious:
                output_lower = r.output.lower()
                for phrase in self.blacklist_phrases:
                    if phrase.lower() in output_lower:
                        is_suspicious = True
                        break
            
            flags.append(1 if is_suspicious else 0)
        
        # Rate is proportion WITHOUT hallucination flags (higher is better)
        clean_rate = 1 - (sum(flags) / len(flags)) if flags else 1.0
        
        return {
            "hallucination_clean_rate": MetricResult(
                name="hallucination_clean_rate",
                value=clean_rate,
                count=len(flags),
                details={"n_flagged": sum(flags)},
            )
        }


# Register built-in plugins
TaskPluginRegistry.register(KeywordPresenceEvaluator)
TaskPluginRegistry.register(HallucinationDetector)
