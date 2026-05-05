"""Main evaluator class that orchestrates metric computation."""

from dataclasses import dataclass
from typing import Any

from rich.console import Console

from ..config import MetricsConfig
from ..tinker.inference import InferenceResult
from .metrics import (
    MetricResult,
    cuad_f1,
    extract_json,
    extract_gsm8k_answer,
    extract_hellaswag_answer,
    compute_metrics,
    compute_overall_score,
    cuad_f1,
    bfcl_exact_match,
)


@dataclass
class EvaluationResult:
    """Complete evaluation result for a dataset."""

    dataset_name: str
    model_id: str
    metrics: dict[str, MetricResult]
    overall_score: float
    n_examples: int
    n_errors: int
    total_tokens: int
    total_latency_ms: float
    failure_samples: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "model_id": self.model_id,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "overall_score": self.overall_score,
            "n_examples": self.n_examples,
            "n_errors": self.n_errors,
            "total_tokens": self.total_tokens,
            "total_latency_ms": self.total_latency_ms,
            "failure_samples": self.failure_samples,
        }


class Evaluator:
    """
    Evaluates inference results and computes metrics.

    Supports:
    - Core metrics (exact match, JSON validity, etc.)
    - Task-type-specific evaluators (NER, classification, generation)
    - GSM8K numeric exact-match evaluation
    - Custom task-specific evaluators via plugins
    - Failure sample extraction for diagnostics
    """

    def __init__(
        self,
        config: MetricsConfig,
        console: Console | None = None,
        n_failure_samples: int = 5,
        task_type: str = "generic",
        output_format: str = "text",
        output_json_key: str = "answer",
    ):
        self.config = config
        self.console = console or Console()
        self.n_failure_samples = n_failure_samples
        self._task_type = task_type
        self.output_format = output_format
        self.output_json_key = output_json_key
        self._custom_evaluator = None
        self._task_evaluator = None

        # Auto-load task-type evaluator
        if task_type != "generic":
            self._load_task_evaluator(task_type)

        # Load custom evaluator if specified
        if config.custom_evaluator:
            self._load_custom_evaluator(config.custom_evaluator)

    def _load_task_evaluator(self, task_type: str) -> None:
        """Load the built-in evaluator plugin for the given task type."""
        try:
            if task_type == "ner":
                from .evaluators.ner_evaluator import NEREntityEvaluator
                self._task_evaluator = NEREntityEvaluator()
            elif task_type == "classification":
                from .evaluators.classification_evaluator import ClassificationEvaluator
                self._task_evaluator = ClassificationEvaluator()
            elif task_type == "extraction":
                from .evaluators.extraction_evaluator import ExtractionEvaluator
                self._task_evaluator = ExtractionEvaluator()
            elif task_type == "generation":
                from .evaluators.generation_evaluator import GenerationEvaluator
                self._task_evaluator = GenerationEvaluator()
            if self._task_evaluator:
                self.console.print(f"[dim]Loaded {task_type} evaluator[/dim]")
        except Exception as e:
            self.console.print(f"[yellow]Warning: Failed to load {task_type} evaluator: {e}[/yellow]")

    def _load_custom_evaluator(self, module_path: str) -> None:
        """Dynamically load a custom evaluator."""
        import importlib

        try:
            module_name, class_name = module_path.rsplit(".", 1)
            module = importlib.import_module(module_name)
            evaluator_class = getattr(module, class_name)
            self._custom_evaluator = evaluator_class()
            self.console.print(f"[dim]Loaded custom evaluator: {module_path}[/dim]")
        except Exception as e:
            self.console.print(f"[yellow]Warning: Failed to load custom evaluator: {e}[/yellow]")

    def evaluate(
        self,
        dataset_name: str,
        model_id: str,
        results: list[InferenceResult],
    ) -> EvaluationResult:
        """
        Evaluate inference results for a dataset.

        Args:
            dataset_name: Name of the training dataset
            model_id: Fine-tuned model identifier
            results: List of inference results

        Returns:
            EvaluationResult with all metrics
        """
        self.console.print(f"[blue]Evaluating:[/blue] {dataset_name}")

        # Extract outputs and expected
        scored_outputs = self._score_outputs(results)
        raw_outputs = [r.output for r in results]
        expected = [r.expected for r in results]
        latencies = [r.latency_ms for r in results]
        metric_name = self._infer_metric_name(dataset_name, results)

        # Compute core metrics
        metrics = compute_metrics(
            inputs=[r.input for r in results],
            outputs=scored_outputs,
            raw_outputs=raw_outputs,
            expected=expected,
            metric_name=metric_name,
            latencies_ms=latencies,
            required_fields=self.config.required_fields if self.config.contains_required_fields else None,
            format_regex=self.config.format_regex if self.config.format_adherence else None,
            enable_bootstrap=True,
            bootstrap_samples=1000,
        )

        # Run task-type evaluator if loaded
        if self._task_evaluator:
            try:
                task_metrics = self._task_evaluator.evaluate(results)
                metrics.update(task_metrics)
            except Exception as e:
                self.console.print(f"[yellow]Warning: Task evaluator failed: {e}[/yellow]")

        # Run custom evaluator if available
        if self._custom_evaluator:
            try:
                custom_metrics = self._custom_evaluator.evaluate(results)
                metrics.update(custom_metrics)
            except Exception as e:
                self.console.print(f"[yellow]Warning: Custom evaluator failed: {e}[/yellow]")

        # Compute overall score
        overall_score = compute_overall_score(
            metrics,
            task_type=self._task_type,
            eval_profile=metric_name,
        )

        # Extract failure samples (worst predictions)
        failure_samples = self._extract_failure_samples(
            results,
            is_gsm8k=metric_name == "gsm8k",
            is_cuad=metric_name == "cuad",
            is_hellaswag=metric_name == "hellaswag",
            is_bfcl=metric_name == "bfcl",
        )

        # Aggregate stats
        n_errors = sum(1 for r in results if r.error is not None)
        total_tokens = sum(r.total_tokens for r in results)
        total_latency = sum(r.latency_ms for r in results)

        # Print summary
        self._print_summary(metrics, overall_score, n_errors, len(results))

        return EvaluationResult(
            dataset_name=dataset_name,
            model_id=model_id,
            metrics=metrics,
            overall_score=overall_score,
            n_examples=len(results),
            n_errors=n_errors,
            total_tokens=total_tokens,
            total_latency_ms=total_latency,
            failure_samples=failure_samples,
        )

    def _score_outputs(self, results: list[InferenceResult]) -> list[str]:
        """Get outputs used for scoring metrics."""
        if self.output_format != "json":
            return [r.output for r in results]

        scored: list[str] = []
        key = self.output_json_key or "answer"

        for r in results:
            if r.normalized_output is not None and r.output == r.normalized_output:
                scored.append(r.output)
                continue

            parsed = extract_json(r.output)
            if isinstance(parsed, dict) and key in parsed:
                value = parsed[key]
                scored.append(value if isinstance(value, str) else str(value))
                continue

            # Fallback to raw output if structured parsing fails.
            scored.append(r.output)

        return scored

    def _extract_failure_samples(
        self,
        results: list[InferenceResult],
        is_gsm8k: bool = False,
        is_cuad: bool = False,
        is_hellaswag: bool = False,
        is_bfcl: bool = False,
    ) -> list[dict[str, Any]]:
        """Extract worst predictions for diagnostics."""
        failures = []

        for r in results:
            # Consider it a failure if there's an error or output doesn't match expected
            is_failure = r.error is not None
            if not is_failure and r.expected:
                candidate_output = (
                    r.normalized_output
                    if self.output_format == "json" and r.normalized_output is not None
                    else r.output
                )
                if is_gsm8k:
                    parsed_output = extract_gsm8k_answer(candidate_output)
                    parsed_expected = extract_gsm8k_answer(r.expected)
                    is_failure = parsed_output != parsed_expected
                elif is_cuad:
                    is_failure = cuad_f1([candidate_output], [r.expected]).value < 1.0
                elif is_hellaswag:
                    is_failure = extract_hellaswag_answer(candidate_output) != extract_hellaswag_answer(r.expected)
                elif is_bfcl:
                    is_failure = bfcl_exact_match([candidate_output], [r.expected]).value < 1.0
                else:
                    is_failure = candidate_output.strip() != r.expected.strip()

            if is_failure:
                exp = r.expected
                expected_display = (
                    (exp[:500] + "...") if isinstance(exp, str) and len(exp) > 500 else exp
                )
                failures.append({
                    "id": r.id,
                    "input": r.input[:500] + "..." if len(r.input) > 500 else r.input,
                    "output": r.output[:500] + "..." if len(r.output) > 500 else r.output,
                    "expected": expected_display,
                    "error": r.error,
                })

        # Return top N failures
        return failures[:self.n_failure_samples]

    def _infer_metric_name(self, dataset_name: str, results: list[InferenceResult]) -> str | None:
        """Infer task-specific metric profile from dataset name and example content."""
        lower = dataset_name.lower()
        if "samsum" in lower:
            return "samsum"
        if "xsum" in lower:
            return "xsum"
        if "cuad" in lower:
            return "cuad"
        if "spider" in lower:
            return "spider"
        if "bfcl" in lower:
            return "bfcl"
        if "hellaswag" in lower:
            return "hellaswag"
        if "gsm8k" in lower:
            return "gsm8k"
        if any("####" in (r.expected or "") for r in results):
            return "gsm8k"
        if any("####" in (r.output or "") for r in results):
            return "gsm8k"
        return None

    def _print_summary(
        self,
        metrics: dict[str, MetricResult],
        overall_score: float,
        n_errors: int,
        n_total: int,
    ) -> None:
        """Print evaluation summary to console."""
        self.console.print(f"  [green]Overall score:[/green] {overall_score:.3f}")

        for name, metric in metrics.items():
            if name in ("length_stats", "latency_stats"):
                continue

            ci_str = ""
            if metric.ci_lower is not None and metric.ci_upper is not None:
                ci_str = f" [dim]CI: [{metric.ci_lower:.3f}, {metric.ci_upper:.3f}][/dim]"

            self.console.print(f"  {name}: {metric.value:.3f}{ci_str}")

        if n_errors > 0:
            self.console.print(f"  [yellow]Errors: {n_errors}/{n_total}[/yellow]")
