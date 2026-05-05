"""D3-style dataset quality metrics for benchmark training sets."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import re
import statistics
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn

from ..config import MetricsConfig
from ..io.loaders import save_jsonl
from ..tinker.client import TinkerClient
from .distribution import dataset_stats, embedding_coverage_metrics
from .metrics_cache import MetricsCache


_D3_CONCURRENCY = 50


def _build_openai_client(model: str | None = None) -> Any:
    from openai import OpenAI

    if model and model.startswith("meta-llama/Llama-3.1-8B-Instruct"):
        api_key = os.getenv("FIREWORKS_API_KEY")
        if not api_key:
            raise ValueError("INFERENCE_API_KEY must be set for hosted-LLM judge models.")
        return OpenAI(api_key=api_key, base_url="https://api.fireworks.ai/inference/v1")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY must be set to compute D3 metrics.")
    return OpenAI(api_key=api_key)


def _safe_mean(values: list[float]) -> float:
    return round(float(sum(values) / len(values)), 6) if values else 0.0


def _safe_median(values: list[float]) -> float:
    return round(float(statistics.median(values)), 6) if values else 0.0


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return cleaned.strip("_") or "dataset"


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _stringify_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


@dataclass
class PreparedExample:
    """Canonical training example view for D3 metrics."""

    sample_id: str
    input_text: str
    output_text: str
    source_index: int


def _extract_messages(row: dict[str, Any], role: str) -> list[str]:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return []
    contents: list[str] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != role:
            continue
        contents.append(str(message.get("content", "")))
    return [content for content in contents if content]


def _prepare_example(row: dict[str, Any], task_type: str, source_index: int) -> PreparedExample:
    sample_id = str(row.get("id") or f"row_{source_index}")

    system_parts = _extract_messages(row, "system")
    user_parts = _extract_messages(row, "user")
    assistant_parts = _extract_messages(row, "assistant")

    if user_parts or assistant_parts or system_parts:
        prompt_parts: list[str] = []
        if system_parts:
            prompt_parts.append("System:\n" + "\n".join(system_parts))
        if user_parts:
            prompt_parts.append("User:\n" + "\n".join(user_parts))
        input_text = "\n\n".join(prompt_parts).strip()
        output_text = "\n".join(assistant_parts).strip()
    else:
        input_text = str(row.get("input") or row.get("text") or "")
        if task_type == "ner":
            output_text = _stringify_value(row.get("entities", []))
        elif "label" in row:
            output_text = _stringify_value(row.get("label"))
        elif "expected" in row:
            output_text = _stringify_value(row.get("expected"))
        elif "output" in row:
            output_text = _stringify_value(row.get("output"))
        else:
            output_text = ""

    return PreparedExample(
        sample_id=sample_id,
        input_text=input_text.strip(),
        output_text=output_text.strip(),
        source_index=source_index,
    )


def _sample_rows(
    rows: list[dict[str, Any]],
    max_examples: int | None,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if max_examples is None or len(rows) <= max_examples:
        return rows, {
            "original_count": len(rows),
            "sampled_count": len(rows),
            "truncated": False,
        }

    import random

    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), max_examples))
    sampled = [rows[i] for i in indices]
    return sampled, {
        "original_count": len(rows),
        "sampled_count": len(sampled),
        "truncated": True,
    }


def _estimate_entropy_from_topk(
    topk_logprobs: list[tuple[int, float]] | None,
    vocab_size: int,
) -> float:
    if not topk_logprobs:
        return 0.0

    probs = [math.exp(logprob) for _token_id, logprob in topk_logprobs]
    topk_entropy = 0.0
    for prob in probs:
        if prob > 0:
            topk_entropy -= prob * math.log(prob)

    total_mass = sum(probs)
    remainder_mass = min(max(1.0 - total_mass, 0.0), 1.0)
    remaining_vocab = max(vocab_size - len(probs), 1)
    if remainder_mass <= 0:
        return topk_entropy

    tail_prob = remainder_mass / remaining_vocab
    if tail_prob <= 0:
        return topk_entropy
    return topk_entropy - remainder_mass * math.log(tail_prob)


def _aggregate_difficulty(samples: list[dict[str, Any]], beta: float) -> dict[str, Any]:
    upd_values = [sample["mean_upd"] for sample in samples if sample.get("mean_upd") is not None]
    entropy_values = [
        sample["mean_entropy"] for sample in samples if sample.get("mean_entropy") is not None
    ]
    loss_values = [sample["mean_loss"] for sample in samples if sample.get("mean_loss") is not None]
    token_counts = [sample["token_count"] for sample in samples if sample.get("token_count") is not None]

    failed_count = sum(1 for s in samples if "error" in s)
    return {
        "metric": "difficulty",
        "upd_beta": beta,
        "sample_count": len(samples),
        "scored_count": len(upd_values),
        "failed_count": failed_count,
        "mean_upd": _safe_mean(upd_values),
        "median_upd": _safe_median(upd_values),
        "mean_entropy": _safe_mean(entropy_values),
        "median_entropy": _safe_median(entropy_values),
        "mean_loss": _safe_mean(loss_values),
        "median_loss": _safe_median(loss_values),
        "mean_completion_tokens": round(_safe_mean([float(v) for v in token_counts]), 3),
    }


def _aggregate_dependability(samples: list[dict[str, Any]], judge_model: str) -> dict[str, Any]:
    scores = [int(sample["score"]) for sample in samples if sample.get("score") is not None]
    distribution = {str(score): 0 for score in range(1, 6)}
    for score in scores:
        distribution[str(score)] += 1

    failed_count = sum(1 for s in samples if "error" in s)
    return {
        "metric": "dependability",
        "judge_model": judge_model,
        "sample_count": len(samples),
        "scored_count": len(scores),
        "failed_count": failed_count,
        "mean_judge_score": _safe_mean([float(score) for score in scores]),
        "median_judge_score": _safe_median([float(score) for score in scores]),
        "score_distribution": distribution,
    }
class DifficultyScorer:
    """Token-level difficulty estimator.

    Uses a single shared client/sampling client across all threads to
    avoid exhausting the backend session limit.
    """

    def __init__(
        self,
        model_id: str,
        top_k_logprobs: int,
        upd_beta: float,
        cache: MetricsCache | None = None,
    ):
        self.model_id = model_id
        self.top_k_logprobs = top_k_logprobs
        self.upd_beta = upd_beta
        self._cache = cache
        self._api_key = os.getenv("TINKER_API_KEY")
        self._client = TinkerClient(api_key=self._api_key)
        self._sampling_client = self._client.create_sampling_client(base_model=self.model_id)
        self._scoring_lock = threading.Lock()
        tokenizer = self._sampling_client.get_tokenizer()
        self.vocab_size = max(int(getattr(tokenizer, "vocab_size", 0) or 0), 1)
        self.entropy_denominator = max(math.log(self.vocab_size), 1e-12)

    def _get_sampling_client(self):
        return self._sampling_client

    def score_example(self, example: PreparedExample) -> dict[str, Any]:
        if not example.output_text:
            return {
                "sample_id": example.sample_id,
                "source_index": example.source_index,
                "token_count": 0,
                "mean_loss": 0.0,
                "mean_entropy": 0.0,
                "mean_upd": 0.0,
            }

        if self._cache is not None:
            cached = self._cache.get_difficulty(
                model=self.model_id,
                input_text=example.input_text,
                output_text=example.output_text,
                top_k=self.top_k_logprobs,
                upd_beta=self.upd_beta,
            )
            if cached is not None:
                cached["sample_id"] = example.sample_id
                cached["source_index"] = example.source_index
                return cached

        with self._scoring_lock:
            score = self._get_sampling_client().score_completion(
                prompt=example.input_text,
                target=example.output_text,
                top_k_prompt_logprobs=self.top_k_logprobs,
            )
        token_stats = score.get("token_stats", [])
        losses: list[float] = []
        entropies: list[float] = []
        upd_scores: list[float] = []

        for token_stat in token_stats:
            logprob = token_stat.get("logprob")
            if logprob is None:
                continue
            loss = -float(logprob)
            entropy = _estimate_entropy_from_topk(
                token_stat.get("topk_logprobs"),
                vocab_size=self.vocab_size,
            )
            normalized_entropy = min(max(entropy / self.entropy_denominator, 0.0), 1.0)
            upd = _sigmoid(loss) * max(1.0 - (normalized_entropy ** self.upd_beta), 0.0)
            losses.append(loss)
            entropies.append(entropy)
            upd_scores.append(upd)

        result = {
            "sample_id": example.sample_id,
            "source_index": example.source_index,
            "token_count": len(losses),
            "mean_loss": _safe_mean(losses),
            "mean_entropy": _safe_mean(entropies),
            "mean_upd": _safe_mean(upd_scores),
        }

        if self._cache is not None:
            self._cache.store_difficulty(
                model=self.model_id,
                input_text=example.input_text,
                output_text=example.output_text,
                top_k=self.top_k_logprobs,
                upd_beta=self.upd_beta,
                result=result,
            )

        return result

    def close(self) -> None:
        import gc
        self._sampling_client = None
        self._client.close()
        self._client = None
        gc.collect()


class DependabilityJudge:
    """LLM-as-judge scorer for dataset sensibility."""

    def __init__(self, model: str, cache: MetricsCache | None = None):
        self.model = model
        self._cache = cache
        self._thread_local = threading.local()

    def _get_client(self) -> Any:
        client = getattr(self._thread_local, "client", None)
        if client is None:
            client = _build_openai_client(self.model)
            self._thread_local.client = client
        return client

    def score_example(self, example: PreparedExample, task_type: str) -> dict[str, Any]:
        if self._cache is not None:
            cached = self._cache.get_dependability(
                judge_model=self.model,
                task_type=task_type,
                input_text=example.input_text,
                output_text=example.output_text,
            )
            if cached is not None:
                cached["sample_id"] = example.sample_id
                cached["source_index"] = example.source_index
                return cached

        input_text = _truncate(example.input_text, 4000)
        output_text = _truncate(example.output_text, 2000)

        response = self._get_client().chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are rating the dependability of a synthetic training example. "
                        "Return strict JSON with keys score and rationale. "
                        "Score must be an integer from 1 to 5. "
                        "A score of 5 means the example is sensible, coherent, self-consistent, "
                        "and appropriate for the task. "
                        "A score of 1 means it is nonsensical, contradictory, or unusable."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Task type: {task_type}\n\n"
                        f"Input:\n{input_text}\n\n"
                        f"Output:\n{output_text}\n\n"
                        "Return JSON only, for example: "
                        '{"score": 4, "rationale": "Short explanation"}'
                    ),
                },
            ],
        )
        content = response.choices[0].message.content or "{}"
        parsed = json.loads(content)
        score = int(parsed["score"])
        if score < 1 or score > 5:
            raise ValueError(f"Judge score out of range: {score}")
        result = {
            "sample_id": example.sample_id,
            "source_index": example.source_index,
            "score": score,
            "rationale": str(parsed.get("rationale", "")).strip(),
        }

        if self._cache is not None:
            self._cache.store_dependability(
                judge_model=self.model,
                task_type=task_type,
                input_text=example.input_text,
                output_text=example.output_text,
                result=result,
            )

        return result


def _run_examples_concurrently(
    *,
    examples: list[PreparedExample],
    worker,
    console: Console,
    description: str,
    max_workers: int = _D3_CONCURRENCY,
) -> list[dict[str, Any]]:
    if not examples:
        return []

    results_by_index: dict[int, dict[str, Any]] = {}
    worker_count = max(1, min(max_workers, len(examples)))
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task_id = progress.add_task(description, total=len(examples))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_to_index = {
                executor.submit(worker, example): example.source_index
                for example in examples
            }
            for future in as_completed(future_to_index):
                source_index = future_to_index[future]
                try:
                    results_by_index[source_index] = future.result()
                except Exception as exc:
                    logger.warning("Example %s failed: %s", source_index, exc)
                    results_by_index[source_index] = {
                        "source_index": source_index,
                        "error": str(exc),
                    }
                progress.advance(task_id)

    return [results_by_index[example.source_index] for example in examples]
def compute_d3_metrics(
    reference_rows: list[dict[str, Any]],
    training_rows_by_name: dict[str, list[dict[str, Any]]],
    task_type: str,
    target_model: str,
    metrics_config: MetricsConfig,
    output_dir: Path,
    seed: int,
    reference_label: str,
    canonical_system_prompt: str | None = None,
    console: Console | None = None,
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute D3 metrics for each training dataset and save artifacts."""

    console = console or Console()
    d3_dir = output_dir / "d3_samples"
    d3_dir.mkdir(parents=True, exist_ok=True)
    cache = MetricsCache(cache_path)

    reference_for_diversity, reference_sampling = _sample_rows(
        reference_rows,
        metrics_config.d3_reference_max_examples,
        seed,
    )

    metrics_report: dict[str, Any] = {
        "reference_dataset": {
            "name": reference_label,
            "row_count": len(reference_rows),
            "diversity_sampling": reference_sampling,
        },
        "config": {
            "embedding_model": metrics_config.d3_embedding_model,
            "judge_model": metrics_config.d3_judge_model,
            "target_model": target_model,
            "top_k_logprobs": metrics_config.d3_topk_logprobs,
            "upd_beta": metrics_config.d3_upd_beta,
            "canonical_system_prompt": canonical_system_prompt,
        },
        "datasets": {},
    }

    analysis_cap = max(
        metrics_config.d3_difficulty_max_examples,
        metrics_config.d3_dependability_max_examples,
    )

    difficulty_scorer: DifficultyScorer | None = None
    difficulty_error: str | None = None
    try:
        difficulty_scorer = DifficultyScorer(
            model_id=target_model,
            top_k_logprobs=metrics_config.d3_topk_logprobs,
            upd_beta=metrics_config.d3_upd_beta,
            cache=cache,
        )
    except Exception as exc:
        difficulty_error = str(exc)
        console.print(
            f"[yellow]Warning:[/yellow] Difficulty scoring unavailable: {difficulty_error}"
        )

    judge: DependabilityJudge | None = None
    judge_error: str | None = None
    try:
        judge = DependabilityJudge(metrics_config.d3_judge_model, cache=cache)
    except Exception as exc:
        judge_error = str(exc)
        console.print(
            f"[yellow]Warning:[/yellow] Dependability judging unavailable: {judge_error}"
        )

    for offset, (name, rows) in enumerate(training_rows_by_name.items(), start=1):
        console.print(f"  [blue]D3 metrics:[/blue] {name}")
        dataset_report: dict[str, Any] = {"row_count": len(rows)}

        candidate_for_diversity, candidate_sampling = _sample_rows(
            rows,
            metrics_config.d3_candidate_max_examples,
            seed + offset,
        )
        try:
            diversity = embedding_coverage_metrics(
                dataset_a=reference_for_diversity,
                dataset_b=candidate_for_diversity,
                task_type=task_type,
                label_a=reference_label,
                label_b=name,
                embedding_model=metrics_config.d3_embedding_model,
            )
            diversity["reference_sampling"] = reference_sampling
            diversity["candidate_sampling"] = candidate_sampling
            dataset_report["diversity"] = diversity
        except Exception as exc:
            dataset_report["diversity"] = {
                "metric": "diversity",
                "error": str(exc),
                "reference_sampling": reference_sampling,
                "candidate_sampling": candidate_sampling,
            }

        analysis_rows, analysis_sampling = _sample_rows(rows, analysis_cap, seed + (offset * 100))
        prepared_examples = [
            _prepare_example(row, task_type=task_type, source_index=index)
            for index, row in enumerate(analysis_rows)
        ]
        sample_records = [
            {
                "sample_id": example.sample_id,
                "source_index": example.source_index,
                "input_text": example.input_text,
                "output_text": example.output_text,
            }
            for example in prepared_examples
        ]
        dataset_report["analysis_sampling"] = analysis_sampling

        if difficulty_scorer is not None:
            try:
                difficulty_samples = _run_examples_concurrently(
                    examples=prepared_examples,
                    worker=difficulty_scorer.score_example,
                    console=console,
                    description=f"    Difficulty ({name})",
                )
                for sample_record, difficulty in zip(sample_records, difficulty_samples):
                    sample_record["difficulty"] = difficulty
                dataset_report["difficulty"] = _aggregate_difficulty(
                    difficulty_samples,
                    beta=metrics_config.d3_upd_beta,
                )
            except Exception as exc:
                dataset_report["difficulty"] = {
                    "metric": "difficulty",
                    "error": str(exc),
                }
        else:
            dataset_report["difficulty"] = {
                "metric": "difficulty",
                "error": difficulty_error or "Difficulty scorer unavailable.",
            }

        if judge is not None:
            try:
                dependability_samples = _run_examples_concurrently(
                    examples=prepared_examples,
                    worker=lambda example: judge.score_example(example, task_type=task_type),
                    console=console,
                    description=f"    Dependability ({name})",
                )
                for sample_record, judged in zip(sample_records, dependability_samples):
                    sample_record["dependability"] = judged
                dataset_report["dependability"] = _aggregate_dependability(
                    dependability_samples,
                    judge_model=metrics_config.d3_judge_model,
                )
            except Exception as exc:
                dataset_report["dependability"] = {
                    "metric": "dependability",
                    "error": str(exc),
                }
        else:
            dataset_report["dependability"] = {
                "metric": "dependability",
                "error": judge_error or "Dependability judge unavailable.",
            }

        metrics_report["datasets"][name] = dataset_report
        save_jsonl(sample_records, d3_dir / f"{_sanitize_name(name)}.jsonl")

    if difficulty_scorer is not None:
        difficulty_scorer.close()
    cache.close()

    output_path = output_dir / "d3_metrics.json"
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(metrics_report, handle, indent=2, ensure_ascii=False)

    return metrics_report
