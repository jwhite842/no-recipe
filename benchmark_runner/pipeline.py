"""Main pipeline orchestration for benchmark runs.

Supports pluggable training backends via the
TrainingBackend protocol defined in backends.base.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

from rich.console import Console
from rich.panel import Panel

from .backends.base import TrainingBackend, TrainResult
from .config import BenchmarkConfig
from .eval.evaluator import EvaluationResult
from .io.caching import CacheManager
from .io.loaders import load_dataset, sample_eval_subset, save_jsonl
from .model_names import resolve_private_http_model_name
from .report.render import ReportRenderer


class BenchmarkPipeline:
    """
    Orchestrates the complete benchmark pipeline.

    Steps:
    1. Load config and datasets, sample eval subset
    1.5. (optional) Distribution comparison across training sets
    2. Fine-tune models for each training set
    3+4. Evaluate via the private HTTP backend's server-side /v1/evaluations endpoint
    4b. (optional) Retention eval on original-distribution data
    5. Generate HTML report
    """

    def __init__(
        self,
        config: BenchmarkConfig,
        backend: TrainingBackend,
        console: Console | None = None,
    ):
        self.config = config
        self.backend = backend
        self.console = console or Console()

        self.run_id = config.get_run_id()
        self.output_dir = config.output_dir / self.run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.cache = CacheManager(self.output_dir)
        self.report_renderer = ReportRenderer(self.output_dir)

    # ------------------------------------------------------------------
    # public entry point
    # ------------------------------------------------------------------

    def run(self) -> Path:
        """Execute the full benchmark pipeline. Returns path to report.html."""
        self._print_header()

        # Step 1: Load and sample test data
        self.console.print("\n[bold blue]Step 1:[/bold blue] Loading test data...")
        test_df = load_dataset(self.config.test_set_path)
        self.console.print(f"  Loaded {len(test_df)} examples from test set")

        eval_df = sample_eval_subset(
            test_df,
            max_examples=self.config.max_eval_examples,
            seed=self.config.seed,
            stratify_by=self.config.stratify_by,
        )
        self.console.print(f"  Sampled {len(eval_df)} examples for evaluation")

        eval_examples = eval_df.to_dict(orient="records")
        eval_path = self.output_dir / "eval_subset.jsonl"
        save_jsonl(eval_examples, eval_path)

        # Inject few-shot examples as multi-turn messages if configured
        num_fewshot = self.config.eval_params.num_fewshot
        fewshot_as_multiturn = self.config.eval_params.fewshot_as_multiturn

        # Inherit preset defaults when CLI didn't override
        if self.config.preset_benchmark and num_fewshot == 0:
            from .presets.registry import PRESET_BENCHMARKS
            preset = PRESET_BENCHMARKS.get(self.config.preset_benchmark, {})
            num_fewshot = preset.get("num_fewshot", 0)
            if not fewshot_as_multiturn:
                fewshot_as_multiturn = preset.get("fewshot_as_multiturn", False)

        if num_fewshot > 0 and (fewshot_as_multiturn or self.config.text_completion):
            eval_examples, eval_path = self._inject_fewshot_multiturn(
                eval_examples, eval_path, num_fewshot,
            )

        eval_hash = self.cache.compute_data_hash(eval_examples)

        from .backends.private_http import _extract_canonical_system_prompt
        canonical_system_prompt, prompts_vary = _extract_canonical_system_prompt(eval_path)
        if canonical_system_prompt is None and not prompts_vary and self.config.preset_benchmark:
            from .presets.registry import get_canonical_system_prompt
            canonical_system_prompt = get_canonical_system_prompt(
                self.config.preset_benchmark,
                labels=getattr(self.config.backend, "labels", None),
            )
        if canonical_system_prompt:
            logger.info(
                "Canonical system prompt (will standardise training data): %.80s…",
                canonical_system_prompt,
            )
        elif prompts_vary:
            logger.info(
                "System prompts vary per row — "
                "preserving row-specific system prompts in training data"
            )
        else:
            logger.info(
                "No canonical system prompt — "
                "training data system prompts will not be standardised"
            )

        # Step 1.5 (optional): Distribution comparison
        distribution_results: dict | None = None
        if getattr(self.config, "compare_train_stats", False):
            distribution_results = self._run_distribution_comparison()

        d3_metrics: dict[str, Any] | None = None
        if getattr(self.config.metrics, "d3_enabled", False):
            d3_metrics = self._run_d3_metrics()

        # Step 2: Fine-tune models (concurrently via train_many)
        train_results: dict[str, TrainResult] = {}

        if self.config.training_sets:
            self.console.print("\n[bold blue]Step 2:[/bold blue] Fine-tuning models...")

            all_training_sets = list(self.config.training_sets)
            synth_sets = [ts for ts in all_training_sets if ts.name != "real"]
            training_sets = synth_sets if synth_sets else all_training_sets
            if synth_sets and any(ts.name == "real" for ts in all_training_sets):
                self.console.print(
                    "  [dim]Skipping training for 'real' (reference-only)[/dim]",
                )

            uncached_jobs: list[tuple[str, str, dict]] = []  # (name, cache_key, kwargs)
            for ts in training_sets:
                cache_key = self.cache.get_cache_key(ts.name, ts.path, self.config.target_model)
                cached_model_id = self.cache.get_model_id(cache_key)

                if cached_model_id:
                    self.console.print(f"\n  [green]✓[/green] Reusing cached model for {ts.name} ({cached_model_id})")
                    train_results[ts.name] = TrainResult(
                        model_id=cached_model_id, weights_path=None, final_loss=None,
                    )
                else:
                    uncached_jobs.append((ts.name, cache_key, {
                        "base_model": self.config.target_model,
                        "training_file": ts.path,
                        "name": ts.name,
                        "epochs": self.config.fine_tune_params.epochs,
                        "batch_size": self.config.fine_tune_params.batch_size,
                        "learning_rate": self.config.fine_tune_params.learning_rate,
                        "lora_rank": self.config.fine_tune_params.lora_rank or 16,
                        "canonical_system_prompt": canonical_system_prompt,
                    }))

            if uncached_jobs:
                max_par = getattr(self.config, "max_train_parallel", len(uncached_jobs))
                names = [j[0] for j in uncached_jobs]
                self.console.print(
                    f"\n  [blue]Training {len(uncached_jobs)} model(s) "
                    f"(max {max_par} concurrent):[/blue] {', '.join(names)}"
                )

                for batch_start in range(0, len(uncached_jobs), max_par):
                    batch = uncached_jobs[batch_start : batch_start + max_par]
                    batch_names = [j[0] for j in batch]
                    if len(uncached_jobs) > max_par:
                        self.console.print(
                            f"  [dim]Batch {batch_start // max_par + 1}: "
                            f"{', '.join(batch_names)}[/dim]"
                        )
                    try:
                        batch_results = self.backend.train_many([j[2] for j in batch])
                    except Exception as e:
                        error_detail = str(e).strip() or f"{type(e).__name__} (no additional detail)"
                        self.console.print(f"  [red]✗[/red] Batch training failed: {error_detail}")
                        batch_results = [None] * len(batch)

                    for (name, cache_key, _kwargs), result in zip(batch, batch_results):
                        if result is None:
                            self.console.print(f"  [red]✗[/red] {name} training failed")
                            continue
                        train_results[name] = result
                        self.cache.set_model_id(cache_key, result.model_id)
                        self.console.print(f"  [green]✓[/green] {name} trained (model={result.model_id})")

            if not train_results:
                raise RuntimeError("No models were successfully fine-tuned")
        else:
            self.console.print("\n[bold blue]Step 2:[/bold blue] No training sets — skipping fine-tuning")

        # Step 3+4: Evaluation
        # Determine eval mode from preset (with optional CLI override)
        eval_mode = "generate"
        if self.config.preset_benchmark:
            from .presets.registry import PRESET_BENCHMARKS
            preset = PRESET_BENCHMARKS.get(self.config.preset_benchmark, {})
            eval_mode = preset.get("eval_mode", "generate")
        if getattr(self.config, "eval_mode_override", None):
            eval_mode = self.config.eval_mode_override

        if eval_mode == "loglikelihood" and self.config.inference_provider:
            self.console.print(
                f"\n[bold blue]Step 3+4:[/bold blue] Running loglikelihood evaluation "
                f"via {self.config.inference_provider}..."
            )
            evaluation_results = self._run_loglikelihood_eval(
                eval_examples,
            )
        elif self.config.inference_provider:
            self.console.print(
                f"\n[bold blue]Step 3+4:[/bold blue] Running direct inference "
                f"via {self.config.inference_provider}..."
            )
            evaluation_results = self._run_client_eval(
                train_results, eval_examples,
            )
        elif self.config.backend.name == "tinker":
            self.console.print(
                "\n[bold blue]Step 3+4:[/bold blue] Running cloud-adapter inference + "
                "client-side evaluation..."
            )
            evaluation_results = self._run_tinker_eval(
                train_results, eval_examples,
            )
        else:
            self.console.print(
                "\n[bold blue]Step 3+4:[/bold blue] Running server-side evaluation "
                "(private HTTP /v1/evaluations)..."
            )
            evaluation_results = self._run_server_eval(
                train_results, eval_path, eval_hash,
            )

        # Step 5: Generate report
        self.console.print("\n[bold blue]Step 5:[/bold blue] Generating report...")

        metadata = self.config.to_metadata_dict()
        metadata["run_id"] = self.run_id
        metadata["eval_subset_size"] = len(eval_examples)

        report_path = self.report_renderer.render(
            results=evaluation_results,
            metadata=metadata,
            baseline_name=self.config.baseline_dataset,
            distribution_results=distribution_results,
            d3_metrics=d3_metrics,
        )

        self._print_summary(evaluation_results, report_path)
        self._cleanup()
        return report_path

    def _cleanup(self) -> None:
        """Release backend resources so client sessions can expire."""
        import gc
        if self.backend is not None:
            if hasattr(self.backend, '_client'):
                self.backend._client.close()
            if hasattr(self.backend, '_sampling_clients'):
                self.backend._sampling_clients.clear()
        gc.collect()

    # ------------------------------------------------------------------
    # D3 metrics
    # ------------------------------------------------------------------

    def _run_d3_metrics(self) -> dict[str, Any] | None:
        """Compute D3 dataset-quality metrics for each training set."""
        from .eval.d3_metrics import compute_d3_metrics
        from .io.loaders import load_jsonl
        from .presets.loader import ensure_preset

        if not self.config.preset_benchmark:
            self.console.print(
                "\n[dim]Step 1.6: Skipping D3 metrics (requires --benchmark preset)[/dim]"
            )
            return None

        self.console.print(
            "\n[bold blue]Step 1.6:[/bold blue] Computing D3 dataset-quality metrics..."
        )
        train_path, _test_path = ensure_preset(self.config.preset_benchmark, seed=self.config.seed)
        reference_rows = load_jsonl(train_path)
        training_rows_by_name = {
            training_set.name: load_jsonl(training_set.path)
            for training_set in self.config.training_sets
        }
        return compute_d3_metrics(
            reference_rows=reference_rows,
            training_rows_by_name=training_rows_by_name,
            task_type=self.config.task_type,
            target_model=self.config.target_model,
            metrics_config=self.config.metrics,
            output_dir=self.output_dir,
            seed=self.config.seed,
            reference_label=f"{self.config.preset_benchmark}:train",
            console=self.console,
        )

    # ------------------------------------------------------------------
    # server-side evaluation (private HTTP /v1/evaluations)
    # ------------------------------------------------------------------

    def _run_server_eval(
        self,
        train_results: dict[str, TrainResult],
        eval_path: Path,
        eval_hash: str,
    ) -> list[EvaluationResult]:
        """Evaluate all models via the private HTTP backend's /v1/evaluations endpoint (concurrently)."""
        from .eval.evaluator import EvaluationResult, MetricResult

        # Build eval jobs list — fine-tuned models + optional base model
        eval_jobs: list[tuple[str, str, dict]] = []  # (display_name, model_id, kwargs)
        for name, tr in train_results.items():
            eval_jobs.append((name, tr.model_id, {
                "model_id": tr.model_id,
                "eval_dataset_path": eval_path,
                "dataset_name_prefix": f"{self.config.preset_benchmark or 'custom'}-{name}",
                "task_type": self.config.task_type,
                "max_examples": self.config.max_eval_examples,
            }))

        if getattr(self.config, "eval_base", False):
            base_model_id = resolve_private_http_model_name(self.config.target_model)
            eval_jobs.append(("__base__", base_model_id, {
                "model_id": base_model_id,
                "eval_dataset_path": eval_path,
                "dataset_name_prefix": f"{self.config.preset_benchmark or 'custom'}-base",
                "task_type": self.config.task_type,
                "max_examples": self.config.max_eval_examples,
            }))

        job_names = [j[0] for j in eval_jobs]
        self.console.print(
            f"\n  [blue]Evaluating {len(eval_jobs)} model(s) concurrently:[/blue] {', '.join(job_names)}"
        )

        try:
            raw_results = self.backend.evaluate_many([j[2] for j in eval_jobs])
        except Exception as e:
            raise RuntimeError(f"Batch evaluation failed: {e}") from e

        results: list[EvaluationResult] = []
        for (name, model_id, _kwargs), eval_data in zip(eval_jobs, raw_results):
            try:
                metrics = self._parse_server_eval_metrics(eval_data)
                f1 = eval_data.get("f1_score")
                acc = eval_data.get("accuracy")
                overall = f1 if f1 is not None else (acc if acc is not None else 0.0)

                server_preds = eval_data.get("predictions", [])
                failed = eval_data.get("failed_examples", [])

                eval_result = EvaluationResult(
                    dataset_name=name,
                    model_id=model_id,
                    metrics=metrics,
                    overall_score=float(overall),
                    n_examples=eval_data.get("sample_count") or 0,
                    n_errors=eval_data.get("error_count") or 0,
                    total_tokens=eval_data.get("total_tokens") or 0,
                    total_latency_ms=eval_data.get("evaluation_time_ms") or 0,
                    failure_samples=failed,
                )
                results.append(eval_result)

                self._save_server_eval_predictions(
                    name, eval_data, server_preds, failed,
                )

                bench_name = self.config.preset_benchmark
                if bench_name and server_preds:
                    custom_metric = self._compute_custom_metric(bench_name, server_preds)
                    if custom_metric:
                        from .eval.metrics import attach_ci_to_benchmark_metric

                        attach_ci_to_benchmark_metric(
                            custom_metric,
                            enable_bootstrap=self.config.enable_bootstrap,
                            bootstrap_samples=self.config.bootstrap_samples,
                            seed=self.config.seed,
                        )
                        metrics[custom_metric.name] = custom_metric
                        eval_result.metrics = metrics
                        eval_result.overall_score = custom_metric.value
                        self.console.print(
                            f"  [green]✓[/green] {name}: "
                            f"{custom_metric.name}={custom_metric.value:.4f} "
                            f"({custom_metric.details.get('n_correct', '?')}/{custom_metric.count} correct)"
                        )
                    else:
                        self.console.print(
                            f"  [green]✓[/green] {name}: "
                            f"f1={eval_data.get('f1_score', 'N/A')} "
                            f"precision={eval_data.get('precision_score', 'N/A')} "
                            f"recall={eval_data.get('recall_score', 'N/A')} "
                            f"accuracy={eval_data.get('accuracy', 'N/A')} "
                            f"({len(server_preds)} predictions saved)"
                        )
                else:
                    self.console.print(
                        f"  [green]✓[/green] {name}: "
                        f"f1={eval_data.get('f1_score', 'N/A')} "
                        f"precision={eval_data.get('precision_score', 'N/A')} "
                        f"recall={eval_data.get('recall_score', 'N/A')} "
                        f"accuracy={eval_data.get('accuracy', 'N/A')} "
                        f"({len(server_preds)} predictions saved)"
                    )

            except Exception as e:
                self.console.print(f"  [red]✗[/red] Server eval failed for {name}: {e}")
                continue

        if not results:
            raise RuntimeError("All server-side evaluations failed")

        return results

    @staticmethod
    def _compute_custom_metric(
        benchmark: str,
        predictions: list[dict],
    ):
        """Compute benchmark-specific metric (GSM8K, Spider, BFCL) if applicable."""
        from .eval.benchmark_metrics import compute_benchmark_metric
        return compute_benchmark_metric(benchmark, predictions)

    def _save_server_eval_predictions(
        self,
        name: str,
        eval_data: dict,
        predictions: list[dict],
        failed_examples: list[dict],
    ) -> None:
        """Save raw server-side evaluation results for offline metric computation."""
        out_dir = self.output_dir / "server_eval"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save full response (metrics + metadata)
        with open(out_dir / f"{name}_eval_response.json", "w") as f:
            json.dump(eval_data, f, indent=2, ensure_ascii=False, default=str)

        # Save per-example predictions as JSONL
        if predictions:
            with open(out_dir / f"{name}_predictions.jsonl", "w") as f:
                for pred in predictions:
                    f.write(json.dumps(pred, ensure_ascii=False) + "\n")

        if failed_examples:
            with open(out_dir / f"{name}_failed.jsonl", "w") as f:
                for ex in failed_examples:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    @staticmethod
    def _parse_server_eval_metrics(eval_data: dict) -> dict[str, Any]:
        """Convert private HTTP evaluation response to MetricResult dict."""
        from .eval.evaluator import MetricResult

        metrics: dict[str, MetricResult] = {}

        if eval_data.get("f1_score") is not None:
            metrics["f1_score"] = MetricResult(
                name="f1_score", value=eval_data["f1_score"],
            )
        if eval_data.get("precision_score") is not None:
            metrics["precision"] = MetricResult(
                name="precision", value=eval_data["precision_score"],
            )
        if eval_data.get("recall_score") is not None:
            metrics["recall"] = MetricResult(
                name="recall", value=eval_data["recall_score"],
            )
        if eval_data.get("accuracy") is not None:
            metrics["accuracy"] = MetricResult(
                name="accuracy", value=eval_data["accuracy"],
            )
        if eval_data.get("bleu_score") is not None:
            metrics["bleu"] = MetricResult(
                name="bleu", value=eval_data["bleu_score"],
            )
        if eval_data.get("rouge_l_score") is not None:
            metrics["rouge_l"] = MetricResult(
                name="rouge_l", value=eval_data["rouge_l_score"],
            )

        return metrics


    # ------------------------------------------------------------------
    # Loglikelihood evaluation (classification via token log-probabilities)
    # ------------------------------------------------------------------

    def _run_loglikelihood_eval(
        self,
        eval_examples: list[dict],
    ) -> list[EvaluationResult]:
        """Score classification examples by comparing log-likelihoods of candidate labels.

        For each example, computes log P(label | context) for every candidate
        label by sending context+label to /v1/completions with echo+logprobs
        and summing the continuation token log-probabilities.
        """
        from .inference.openai_compat import OpenAICompatClient
        from .eval.evaluator import EvaluationResult
        from .eval.metrics import MetricResult
        from .tinker.inference import InferenceResult
        from .presets.registry import PRESET_BENCHMARKS

        client = OpenAICompatClient(
            model=self._resolve_inference_model_id(),
            api_key=self.config.inference_api_key,
            base_url=self.config.inference_api_url,
            provider=self.config.inference_provider,
        )

        preset = PRESET_BENCHMARKS.get(self.config.preset_benchmark, {})
        labels = preset.get("labels") or []
        if not labels:
            # Derive labels from training data
            from .presets.loader import _CACHE_ROOT
            from .io.loaders import load_jsonl
            train_path = _CACHE_ROOT / self.config.preset_benchmark / "train.jsonl"
            if train_path.exists():
                all_labels: set[str] = set()
                for row in load_jsonl(train_path):
                    lbl = row.get("label", row.get("expected", row.get("output", "")))
                    if lbl:
                        all_labels.add(str(lbl))
                labels = sorted(all_labels)
                self.console.print(f"  Derived {len(labels)} labels from training data")
        if not labels:
            raise ValueError(
                f"Loglikelihood eval requires labels in preset config or training data "
                f"(preset={self.config.preset_benchmark})"
            )

        # Build few-shot prefix from training data
        num_fewshot = self.config.eval_params.num_fewshot
        fewshot_prefix = ""
        if num_fewshot > 0 and self.config.preset_benchmark:
            from .presets.loader import _CACHE_ROOT
            from .io.loaders import load_jsonl
            train_path = _CACHE_ROOT / self.config.preset_benchmark / "train.jsonl"
            if train_path.exists():
                shots = load_jsonl(train_path)[:num_fewshot]
                parts = []
                for shot in shots:
                    text = shot.get("input", shot.get("text", ""))
                    label = shot.get("expected", shot.get("output", shot.get("label", "")))
                    parts.append(f"{text}\n{label}")
                fewshot_prefix = "\n\n".join(parts) + "\n\n"
                self.console.print(f"  Few-shot prefix: {num_fewshot} examples ({len(fewshot_prefix)} chars)")

        # Prepend classification instruction with label list
        label_list_str = ", ".join(labels)
        instruction = f"Classify the following text into one of these categories: {label_list_str}\nRespond with only the category name.\n\n"
        fewshot_prefix = instruction + fewshot_prefix

        self.console.print(f"  Labels: {labels}")
        self.console.print(f"  Scoring {len(eval_examples)} examples × {len(labels)} candidates")

        correct = 0
        total = 0
        import math
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _norm(s: str) -> str:
            return s.lower().strip().replace("_", " ")

        continuations = [" " + label for label in labels]

        def _score_example(ex: dict) -> InferenceResult:
            expected = ex.get("expected", "")
            if "messages" in ex:
                msgs = ex["messages"]
                context_parts = []
                for msg in msgs:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    if role == "system":
                        context_parts.append(content)
                    elif role == "user":
                        context_parts.append(content)
                    elif role == "assistant" and content != expected:
                        context_parts.append(content)
                context = "\n".join(context_parts) + "\n"
            else:
                context = ex.get("input", "") + "\n"

            context = fewshot_prefix + context
            scores = client.loglikelihood_batch(context, continuations)
            best_idx = max(range(len(scores)), key=lambda i: scores[i])
            best_label = labels[best_idx]

            max_s = max(scores)
            exp_scores = [math.exp(s - max_s) for s in scores]
            Z = sum(exp_scores)
            probs = [e / Z for e in exp_scores]
            confidence = probs[best_idx]

            return InferenceResult(
                id=ex.get("id", f"example_{ex.get('_idx', 0)}"),
                input=context[:200],
                output=best_label or "",
                expected=expected,
                metadata={
                    **ex.get("metadata", {}),
                    "label_scores": dict(zip(labels, scores)),
                    "label_probs": dict(zip(labels, probs)),
                    "confidence": confidence,
                },
            )

        inference_results: list[InferenceResult] = []
        max_example_workers = min(2, len(eval_examples))

        from rich.progress import Progress, BarColumn, TextColumn, TaskProgressColumn
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=self.console,
        ) as progress:
            task = progress.add_task("Loglikelihood scoring...", total=len(eval_examples))

            with ThreadPoolExecutor(max_workers=max_example_workers) as pool:
                futures = {
                    pool.submit(_score_example, ex): i
                    for i, ex in enumerate(eval_examples)
                }
                for future in as_completed(futures):
                    result = future.result()
                    inference_results.append(result)
                    is_correct = result.output and _norm(result.output) == _norm(result.expected or "")
                    if is_correct:
                        correct += 1
                    total += 1
                    progress.advance(task)

        accuracy = correct / total if total > 0 else 0.0
        self.console.print(f"\n  [green]Accuracy:[/green] {accuracy:.1%} ({correct}/{total})")

        # Compute ECE (expected calibration error)
        from .eval.metrics import expected_calibration_error
        confidences = [r.metadata.get("confidence", 0.0) for r in inference_results]
        correctness = [
            1.0 if _norm(r.output) == _norm(r.expected) else 0.0
            for r in inference_results
        ]
        ece_val = expected_calibration_error(confidences, correctness)
        self.console.print(f"  [green]ECE:[/green] {ece_val:.4f}")

        metrics = {
            "accuracy": MetricResult(name="accuracy", value=accuracy, count=total,
                                     details={"n_correct": correct}),
            "ece": MetricResult(name="ece", value=ece_val, count=total),
        }

        result = EvaluationResult(
            dataset_name="__base__",
            model_id=self.config.target_model,
            metrics=metrics,
            overall_score=accuracy,
            n_examples=total,
            n_errors=0,
            total_tokens=0,
            total_latency_ms=0,
            failure_samples=[],
        )

        # Save predictions with full label scores
        pred_path = self.output_dir / "predictions" / "loglikelihood.jsonl"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        save_jsonl(
            [{
                "id": r.id,
                "input": r.input,
                "output": r.output,
                "expected": r.expected,
                "label_scores": r.metadata.get("label_scores", {}),
                "label_probs": r.metadata.get("label_probs", {}),
                "confidence": r.metadata.get("confidence", 0.0),
            } for r in inference_results],
            pred_path,
        )

        return [result]

    # ------------------------------------------------------------------
    # BFCL evaluation (official harness)
    # ------------------------------------------------------------------

    def _run_bfcl_eval(self) -> list[EvaluationResult]:
        """Run BFCL evaluation using the official bfcl-eval harness."""
        from .eval.bfcl_harness import run_bfcl_evaluation
        from .eval.evaluator import EvaluationResult
        from .eval.metrics import MetricResult

        bfcl_output = self.output_dir / "bfcl"
        # Use configured provider, or fall back to openrouter for BFCL
        provider = self.config.inference_provider or "openrouter"
        api_key = self.config.inference_api_key or os.environ.get("OPENROUTER_API_KEY")
        scores = run_bfcl_evaluation(
            model=self.config.target_model,
            provider=provider,
            api_key=api_key,
            api_url=self.config.inference_api_url,
            output_dir=bfcl_output,
            hf_token=os.environ.get("HF_TOKEN"),
        )

        # Convert BFCL scores to EvaluationResult
        overall = scores.get("data_overall", {})
        overall_acc_str = overall.get("Overall Acc", "0%").rstrip("%")
        try:
            overall_acc = float(overall_acc_str) / 100
        except ValueError:
            overall_acc = 0.0

        metrics: dict[str, MetricResult] = {}

        # Extract category scores
        for key, value in overall.items():
            if "Acc" in key or "AST" in key:
                try:
                    val = float(value.rstrip("%")) / 100
                    metric_name = key.lower().replace(" ", "_")
                    metrics[metric_name] = MetricResult(
                        name=metric_name, value=val, count=0,
                    )
                except (ValueError, AttributeError):
                    pass

        result = EvaluationResult(
            dataset_name="__base__",
            model_id=self.config.target_model,
            metrics=metrics,
            overall_score=overall_acc,
            n_examples=0,
            n_errors=0,
            total_tokens=0,
            total_latency_ms=0,
            failure_samples=[],
        )

        # Print summary
        self.console.print(f"\n  [green]BFCL Overall Accuracy:[/green] {overall_acc:.1%}")
        for name, m in metrics.items():
            self.console.print(f"  {name}: {m.value:.1%}")

        return [result]

    # ------------------------------------------------------------------
    # client-side eval (direct inference via OpenAI-compatible API)
    # ------------------------------------------------------------------

    def _run_client_eval(
        self,
        train_results: dict[str, TrainResult],
        eval_examples: list[dict],
    ) -> list[EvaluationResult]:
        """Run inference via OpenAI-compatible API and evaluate client-side."""
        from concurrent.futures import ThreadPoolExecutor
        from .inference.openai_compat import OpenAICompatClient
        from .eval.evaluator import Evaluator, EvaluationResult
        from .tinker.inference import InferenceResult

        client = OpenAICompatClient(
            model=self._resolve_inference_model_id(),
            api_key=self.config.inference_api_key,
            base_url=self.config.inference_api_url,
            provider=self.config.inference_provider,
        )

        evaluator = Evaluator(
            self.config.metrics,
            self.console,
            task_type=self.config.task_type,
        )

        # Build model list: trained models + optional base
        models_to_eval: list[tuple[str, str]] = []  # (display_name, model_id)
        for name, tr in train_results.items():
            models_to_eval.append((name, tr.model_id))
        if getattr(self.config, "eval_base", False):
            models_to_eval.append(("__base__", client.model))

        if not models_to_eval:
            # eval-base only, no training
            models_to_eval.append(("__base__", client.model))

        eval_params = self.config.eval_params
        results: list[EvaluationResult] = []

        for display_name, model_id in models_to_eval:
            self.console.print(f"\n  [blue]Inference:[/blue] {display_name} ({client.model})")

            inference_results: list[InferenceResult] = []
            errors = 0

            from rich.progress import Progress, BarColumn, TextColumn, TaskProgressColumn
            with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=self.console,
            ) as progress:
                task = progress.add_task(f"Running inference...", total=len(eval_examples))

                use_text_completion = self.config.text_completion

                def _messages_to_prompt(messages: list[dict]) -> str:
                    """Convert chat messages to a raw text prompt for base model eval."""
                    parts = []
                    for msg in messages:
                        role = msg.get("role", "")
                        content = msg.get("content", "")
                        if role == "system":
                            parts.append(content)
                        elif role == "user":
                            parts.append(f"Q: {content}")
                        elif role == "assistant":
                            parts.append(f"A: {content}")
                    parts.append("A:")
                    return "\n\n".join(parts)

                def _infer_one(ex: dict) -> InferenceResult:
                    example_id = ex.get("id", "unknown")
                    expected = ex.get("expected")

                    # Build messages from the example
                    if "messages" in ex:
                        messages = list(ex["messages"])
                        # Strip the last assistant message (that's the expected answer)
                        if messages and messages[-1].get("role") == "assistant":
                            if expected is None:
                                expected = messages[-1]["content"]
                            messages = messages[:-1]
                    else:
                        messages = [{"role": "user", "content": ex.get("input", "")}]
                        # Inject canonical system prompt for presets (includes label list for classification)
                        if self.config.preset_benchmark:
                            from .presets.registry import get_canonical_system_prompt
                            sys_prompt = get_canonical_system_prompt(
                                self.config.preset_benchmark,
                                labels=getattr(self.config.backend, "labels", None),
                            )
                            if sys_prompt:
                                messages.insert(0, {"role": "system", "content": sys_prompt})

                    input_text = messages[-1].get("content", "") if messages else ""

                    try:
                        if use_text_completion:
                            prompt = _messages_to_prompt(messages)
                            resp = client.text_complete(
                                prompt=prompt,
                                temperature=eval_params.temperature,
                                max_tokens=eval_params.max_tokens,
                                stop=eval_params.stop_sequences or None,
                                logprobs=1,
                            )
                        else:
                            resp = client.chat_complete(
                                messages=messages,
                                temperature=eval_params.temperature,
                                max_tokens=eval_params.max_tokens,
                                top_p=eval_params.top_p,
                                stop=eval_params.stop_sequences or None,
                                logprobs=True,
                                top_logprobs=5,
                            )

                        output = resp.content
                        meta = dict(ex.get("metadata", {}))
                        if resp.token_logprobs is not None:
                            import math
                            lps = [t["logprob"] for t in resp.token_logprobs]
                            mean_lp = sum(lps) / len(lps) if lps else float("-inf")
                            meta["mean_token_logprob"] = mean_lp
                            meta["sequence_logprob"] = sum(lps)
                            meta["token_count"] = len(lps)
                            meta["mean_token_prob"] = math.exp(mean_lp) if mean_lp > -50 else 0.0

                        return InferenceResult(
                            id=example_id,
                            input=input_text,
                            output=output,
                            expected=expected,
                            latency_ms=resp.latency_ms,
                            prompt_tokens=resp.prompt_tokens,
                            completion_tokens=resp.completion_tokens,
                            total_tokens=resp.total_tokens,
                            metadata=meta,
                        )
                    except Exception as e:
                        return InferenceResult(
                            id=example_id,
                            input=input_text,
                            output="",
                            expected=expected,
                            error=str(e),
                            metadata=ex.get("metadata", {}),
                        )

                with ThreadPoolExecutor(max_workers=self.config.concurrency) as executor:
                    futures = [executor.submit(_infer_one, ex) for ex in eval_examples]
                    for future in futures:
                        result = future.result()
                        inference_results.append(result)
                        if result.error:
                            errors += 1
                        progress.advance(task)

            n_success = len(inference_results) - errors
            self.console.print(
                f"  [green]✓[/green] {n_success}/{len(inference_results)} successful"
                + (f" [yellow]({errors} errors)[/yellow]" if errors else "")
            )

            # Save predictions (include logprob metadata when available)
            pred_path = self.output_dir / "predictions" / f"{display_name}.jsonl"
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            save_jsonl(
                [{
                    "id": r.id, "input": r.input, "output": r.output,
                    "expected": r.expected, "error": r.error,
                    "latency_ms": r.latency_ms,
                    **({"mean_token_logprob": r.metadata["mean_token_logprob"],
                        "sequence_logprob": r.metadata["sequence_logprob"],
                        "mean_token_prob": r.metadata["mean_token_prob"],
                       } if "mean_token_logprob" in r.metadata else {}),
                } for r in inference_results],
                pred_path,
            )

            # Evaluate
            eval_result = evaluator.evaluate(
                dataset_name=display_name,
                model_id=model_id,
                results=inference_results,
            )
            results.append(eval_result)

            # Compute benchmark-specific metric if applicable
            if self.config.preset_benchmark:
                from .eval.benchmark_metrics import compute_benchmark_metric
                from .eval.metrics import attach_ci_to_benchmark_metric

                predictions = [
                    {"reference": r.expected, "prediction": r.output,
                     "input": r.input}
                    for r in inference_results
                ]
                custom = compute_benchmark_metric(self.config.preset_benchmark, predictions)
                if custom:
                    attach_ci_to_benchmark_metric(
                        custom,
                        enable_bootstrap=self.config.enable_bootstrap,
                        bootstrap_samples=self.config.bootstrap_samples,
                        seed=self.config.seed,
                    )
                    eval_result.metrics[custom.name] = custom
                    eval_result.overall_score = custom.value
                    self.console.print(
                        f"  [green]✓[/green] {custom.name}={custom.value:.4f} "
                        f"({custom.details.get('n_correct', '?')}/{custom.count} correct)"
                    )

            # Compute MSP-based ECE when logprob data is available
            results_with_lp = [
                r for r in inference_results
                if "mean_token_logprob" in r.metadata and not r.error
            ]
            if results_with_lp:
                import math
                from .eval.metrics import expected_calibration_error, MetricResult

                msp_confidences = [
                    r.metadata["mean_token_prob"] for r in results_with_lp
                ]
                # Determine correctness from the primary metric
                def _is_correct(r):
                    if r.expected is None:
                        return 0.0
                    o = r.output.strip()
                    e = r.expected.strip()
                    if o == e:
                        return 1.0
                    if o.lower() == e.lower():
                        return 1.0
                    return 0.0

                correctness = [_is_correct(r) for r in results_with_lp]
                ece_val = expected_calibration_error(msp_confidences, correctness)
                eval_result.metrics["ece"] = MetricResult(
                    name="ece", value=ece_val, count=len(results_with_lp),
                )
                self.console.print(f"  [green]ECE (MSP):[/green] {ece_val:.4f}")

        return results

    # ------------------------------------------------------------------
    # Cloud-adapter evaluation (sampling API + client-side Evaluator)
    # ------------------------------------------------------------------

    def _run_tinker_eval(
        self,
        train_results: dict[str, TrainResult],
        eval_examples: list[dict],
    ) -> list[EvaluationResult]:
        """Run inference via the cloud adapter's sampling API and evaluate client-side."""
        from .eval.evaluator import Evaluator, EvaluationResult
        from .tinker.inference import InferenceRunner, InferenceResult
        from .backends.tinker import TinkerBackend

        backend: TinkerBackend = self.backend  # type: ignore[assignment]

        evaluator = Evaluator(
            self.config.metrics,
            self.console,
            task_type=self.config.task_type,
        )

        runner = InferenceRunner(
            client=backend._client,
            console=self.console,
            max_concurrency=backend._max_concurrency,
        )

        models_to_eval: list[tuple[str, str]] = []
        for name, tr in train_results.items():
            models_to_eval.append((name, tr.model_id))
        if getattr(self.config, "eval_base", False):
            models_to_eval.append(("__base__", self.config.target_model))
        if not models_to_eval:
            models_to_eval.append(("__base__", self.config.target_model))

        from .tinker.prompt_format import _row_to_messages

        backend_labels = getattr(backend, "_labels", None)
        tinker_examples = []
        for i, ex in enumerate(eval_examples):
            msgs = _row_to_messages(ex, labels=backend_labels)
            prompt_messages = [m for m in msgs if m["role"] != "assistant"]
            tinker_examples.append({
                "id": ex.get("id", f"example_{i}"),
                "input": ex.get("input", ex.get("text", "")),
                "expected": ex.get("expected", ex.get("label", "")),
                "messages": prompt_messages,
            })

        eval_params = self.config.eval_params
        results: list[EvaluationResult] = []

        for display_name, model_id in models_to_eval:
            self.console.print(f"\n  [blue]Inference:[/blue] {display_name} ({model_id})")

            sampling_client = backend.get_sampling_client(model_id)
            inference_results = runner.run_inference(
                sampling_client=sampling_client,
                examples=tinker_examples,
                temperature=eval_params.temperature,
                max_tokens=eval_params.max_tokens,
                top_p=eval_params.top_p,
                stop_sequences=eval_params.stop_sequences or None,
                json_output=eval_params.output_format == "json",
                json_output_key=eval_params.json_output_key,
            )

            errors = sum(1 for r in inference_results if r.error)
            n_success = len(inference_results) - errors
            self.console.print(
                f"  [green]✓[/green] {n_success}/{len(inference_results)} successful"
                + (f" [yellow]({errors} errors)[/yellow]" if errors else "")
            )

            pred_path = self.output_dir / "predictions" / f"{display_name}.jsonl"
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            save_jsonl(
                [{"id": r.id, "input": r.input, "output": r.output,
                  "expected": r.expected, "error": r.error,
                  "latency_ms": r.latency_ms} for r in inference_results],
                pred_path,
            )

            eval_result = evaluator.evaluate(
                dataset_name=display_name,
                model_id=model_id,
                results=inference_results,
            )
            results.append(eval_result)

            if self.config.preset_benchmark:
                from .eval.benchmark_metrics import compute_benchmark_metric
                from .eval.metrics import attach_ci_to_benchmark_metric

                predictions = [
                    {"reference": r.expected, "prediction": r.output,
                     "input": r.input}
                    for r in inference_results
                ]
                custom = compute_benchmark_metric(self.config.preset_benchmark, predictions)
                if custom:
                    attach_ci_to_benchmark_metric(
                        custom,
                        enable_bootstrap=self.config.enable_bootstrap,
                        bootstrap_samples=self.config.bootstrap_samples,
                        seed=self.config.seed,
                    )
                    eval_result.metrics[custom.name] = custom
                    eval_result.overall_score = custom.value
                    self.console.print(
                        f"  [green]✓[/green] {custom.name}={custom.value:.4f} "
                        f"({custom.details.get('n_correct', '?')}/{custom.count} correct)"
                    )

        return results

    def _resolve_inference_model_id(self) -> str:
        """Resolve the model ID for the inference provider.

        Uses the provider catalog (when available) to map HF model IDs to
        otherwise passes the HuggingFace ID as-is.
        """
        model = self.config.target_model
        if self.config.inference_provider == "fireworks":
            from .presets.registry import PRESET_BENCHMARKS
            # Check provider catalog for the HF ID → resource ID mapping
            try:
                from infrastructure.provider.models import PROVIDER_MODEL_CATALOG
                if model in PROVIDER_MODEL_CATALOG:
                    return PROVIDER_MODEL_CATALOG[model]
            except ImportError:
                pass
            # Hardcoded fallbacks for common models
            _FW_MODELS = {
                "meta-llama/Llama-3.1-8B-Instruct": "meta-llama/Llama-3.1-8B-Instruct",
                "meta-llama/Llama-3.3-70B-Instruct": "meta-llama/Llama-3.3-70B-Instruct",
            }
            return _FW_MODELS.get(model, model)
        return model

    # ------------------------------------------------------------------
    # distribution comparison
    # ------------------------------------------------------------------

    def _run_distribution_comparison(self) -> dict[str, Any]:
        from .eval.distribution import compare_distributions, dataset_stats
        from .io.loaders import load_jsonl

        self.console.print("\n[bold blue]Step 1.5:[/bold blue] Comparing training-set distributions...")
        datasets: dict[str, list[dict]] = {}
        for ts in self.config.training_sets:
            datasets[ts.name] = load_jsonl(ts.path)

        task_type = getattr(self.config, "task_type", "generic")

        # Independent stats for every dataset
        per_dataset: dict[str, Any] = {}
        for name, rows in datasets.items():
            per_dataset[name] = dataset_stats(rows, task_type)
            self.console.print(f"  [green]✓[/green] stats: {name} ({per_dataset[name]['count']} rows)")

        # Pairwise comparisons only against "real" (if present)
        pairwise: dict[str, Any] = {}
        if "real" in datasets:
            for name, rows in datasets.items():
                if name == "real":
                    continue
                key = f"real vs {name}"
                pairwise[key] = compare_distributions(
                    datasets["real"], rows,
                    task_type=task_type,
                    label_a="real", label_b=name,
                )
                self.console.print(f"  [green]✓[/green] {key}")
        else:
            # No real set -- fall back to all-pairs comparison
            names = list(datasets.keys())
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    key = f"{names[i]} vs {names[j]}"
                    pairwise[key] = compare_distributions(
                        datasets[names[i]], datasets[names[j]],
                        task_type=task_type,
                        label_a=names[i], label_b=names[j],
                    )
                    self.console.print(f"  [green]✓[/green] {key}")

        return {"per_dataset": per_dataset, "pairwise": pairwise}

    # ------------------------------------------------------------------
    # few-shot injection
    # ------------------------------------------------------------------

    def _inject_fewshot_multiturn(
        self,
        eval_examples: list[dict],
        eval_path: Path,
        num_fewshot: int,
    ) -> tuple[list[dict], Path]:
        """Prepend few-shot examples as multi-turn chat messages to each eval example.

        For instruct models (per HF discussion meta-llama/Llama-3.1-8B-Instruct#81),
        few-shot examples must be formatted as alternating user/assistant turns
        within the chat template, not concatenated as raw text.

        Returns the updated eval_examples list and rewritten eval_path.
        """
        from .io.loaders import load_jsonl

        # Load few-shot source: preset training data or first training set
        fewshot_source = None
        if self.config.preset_benchmark:
            from .presets.loader import _CACHE_ROOT
            preset_train = _CACHE_ROOT / self.config.preset_benchmark / "train.jsonl"
            if preset_train.exists():
                fewshot_source = preset_train
        if fewshot_source is None and self.config.training_sets:
            fewshot_source = self.config.training_sets[0].path

        if fewshot_source is None:
            self.console.print("  [yellow]Warning:[/yellow] No few-shot source available, skipping")
            return eval_examples, eval_path

        raw_shots = load_jsonl(fewshot_source)[:num_fewshot]
        if len(raw_shots) < num_fewshot:
            self.console.print(
                f"  [yellow]Warning:[/yellow] Only {len(raw_shots)} few-shot examples "
                f"available (requested {num_fewshot})"
            )

        # Extract user/assistant turns from few-shot examples
        fewshot_turns: list[dict[str, str]] = []
        for shot in raw_shots:
            if "messages" in shot:
                for msg in shot["messages"]:
                    if msg["role"] in ("user", "assistant"):
                        fewshot_turns.append({"role": msg["role"], "content": msg["content"]})
            elif "input" in shot and "output" in shot:
                fewshot_turns.append({"role": "user", "content": shot["input"]})
                fewshot_turns.append({"role": "assistant", "content": shot["output"]})

        if not fewshot_turns:
            return eval_examples, eval_path

        self.console.print(
            f"  Injecting {num_fewshot}-shot examples as multi-turn messages "
            f"({len(fewshot_turns)} turns)"
        )

        # Prepend few-shot turns to each eval example
        augmented: list[dict] = []
        for ex in eval_examples:
            if "messages" in ex:
                msgs = list(ex["messages"])
                # Find insertion point: after system message, before the eval user turn
                insert_idx = 0
                if msgs and msgs[0].get("role") == "system":
                    insert_idx = 1
                msgs = msgs[:insert_idx] + fewshot_turns + msgs[insert_idx:]
                augmented.append({**ex, "messages": msgs})
            else:
                # Flat format: wrap as messages with few-shot turns
                msgs: list[dict[str, str]] = list(fewshot_turns)
                msgs.append({"role": "user", "content": ex.get("input", "")})
                if ex.get("expected"):
                    msgs.append({"role": "assistant", "content": ex["expected"]})
                augmented.append({**ex, "messages": msgs})

        # Rewrite eval JSONL
        save_jsonl(augmented, eval_path)
        return augmented, eval_path

    # ------------------------------------------------------------------
    # display helpers
    # ------------------------------------------------------------------

    def _print_header(self) -> None:
        self.console.print(Panel.fit(
            f"[bold]Benchmark Pipeline[/bold]\n"
            f"Model: {self.config.target_model}\n"
            f"Datasets: {len(self.config.training_sets)}\n"
            f"Run ID: {self.run_id}",
            title="no-recipe",
            border_style="blue",
        ))

    def _print_summary(self, results: list[EvaluationResult], report_path: Path) -> None:
        self.console.print("\n" + "=" * 60)
        self.console.print("[bold green]Pipeline Complete![/bold green]\n")

        sorted_results = sorted(results, key=lambda x: x.overall_score or 0, reverse=True)
        self.console.print("[bold]Top Results:[/bold]")
        for i, r in enumerate(sorted_results[:3], 1):
            medal = {1: "1.", 2: "2.", 3: "3."}.get(i, f"{i}.")
            score = r.overall_score or 0
            self.console.print(f"  {medal} {r.dataset_name}: {score:.4f}")

        self.console.print(f"\n[bold]Output:[/bold]")
        self.console.print(f"  Report: {report_path}")
        self.console.print(f"  Summary: {self.output_dir / 'summary.json'}")
        self.console.print(f"  Predictions: {self.output_dir / 'cache' / 'predictions'}/")
