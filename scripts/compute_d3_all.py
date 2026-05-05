#!/usr/bin/env python3
"""Compute D3 metrics for all benchmarks in datasets.json.

Reuses a single DifficultyScorer and DependabilityJudge across all
benchmarks to avoid creating excess client sessions.

Usage:
  python scripts/compute_d3_all.py
  python scripts/compute_d3_all.py --datasets artifacts/rag_experiment/datasets.json
  python scripts/compute_d3_all.py --benchmarks clinc150 mnli
  python scripts/compute_d3_all.py --skip-difficulty   # safe to run during training
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console

from benchmark_runner.config import MetricsConfig
from benchmark_runner.eval.d3_metrics import (
    DependabilityJudge,
    DifficultyScorer,
    _aggregate_dependability,
    _aggregate_difficulty,
    _prepare_example,
    _run_examples_concurrently,
    _sample_rows,
    _sanitize_name,
)
from benchmark_runner.eval.distribution import embedding_coverage_metrics
from benchmark_runner.eval.metrics_cache import MetricsCache
from benchmark_runner.io.loaders import load_jsonl, save_jsonl
from benchmark_runner.presets.loader import ensure_preset


def discover_variants(dataset_dir: Path) -> dict[str, Path]:
    """Scan a benchmark directory for ``<variant>/normalized.jsonl`` files.

    Each subdirectory is one method variant; its ``normalized.jsonl`` is
    treated as the candidate dataset for D3 metric computation.
    """
    if not dataset_dir.exists():
        return {}
    variants: dict[str, Path] = {}
    for child in sorted(dataset_dir.iterdir()):
        if not child.is_dir():
            continue
        candidate = child / "normalized.jsonl"
        if candidate.exists():
            variants[child.name] = candidate
    return variants


VARIANT_DISPLAY: dict[str, str] = {}

BENCHMARK_TASK_TYPE = {
    "clinc150": "classification",
    "banking77": "classification",
    "mnli": "classification",
    "conll2003": "ner",
    "gsm8k": "generic",
    "cuad": "generic",
    "samsum": "generic",
    "spider": "generic",
    "squad_v2": "generic",
    "bfcl": "generic",
}

console = Console()


def run_d3_for_benchmark(
    benchmark: str,
    dataset_dir: Path,
    output_dir: Path,
    metrics_config: MetricsConfig,
    difficulty_scorer: DifficultyScorer | None,
    judge: DependabilityJudge | None,
    cache: MetricsCache,
    task_type: str = "classification",
    seed: int = 42,
) -> dict | None:
    variants = discover_variants(dataset_dir)
    if not variants:
        console.print(f"  [yellow]SKIP[/yellow] {benchmark}: no variants found in {dataset_dir}")
        return None

    try:
        train_path, _test_path = ensure_preset(benchmark, seed=seed)
    except Exception as e:
        console.print(f"  [yellow]SKIP[/yellow] {benchmark}: preset not available ({e})")
        return None

    reference_rows = load_jsonl(train_path)
    reference_label = f"{benchmark}:train"

    training_rows_by_name = {}
    for variant_key, variant_path in sorted(variants.items()):
        display_name = VARIANT_DISPLAY.get(variant_key, variant_key)
        training_rows_by_name[display_name] = load_jsonl(Path(variant_path))

    bench_out = output_dir / benchmark
    bench_out.mkdir(parents=True, exist_ok=True)
    d3_dir = bench_out / "d3_samples"
    d3_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"\n[bold blue]{benchmark}[/bold blue]: {', '.join(training_rows_by_name.keys())}")

    reference_for_diversity, reference_sampling = _sample_rows(
        reference_rows, metrics_config.d3_reference_max_examples, seed,
    )

    analysis_cap = max(
        metrics_config.d3_difficulty_max_examples,
        metrics_config.d3_dependability_max_examples,
    )

    metrics_report: dict = {
        "reference_dataset": {
            "name": reference_label,
            "row_count": len(reference_rows),
            "diversity_sampling": reference_sampling,
        },
        "config": {
            "embedding_model": metrics_config.d3_embedding_model,
            "judge_model": metrics_config.d3_judge_model,
            "target_model": "llama-3.1-8b",
            "top_k_logprobs": metrics_config.d3_topk_logprobs,
            "upd_beta": metrics_config.d3_upd_beta,
        },
        "datasets": {},
    }

    for offset, (name, rows) in enumerate(training_rows_by_name.items(), start=1):
        console.print(f"  D3 metrics: {name}")
        dataset_report: dict = {"row_count": len(rows)}

        candidate_for_diversity, candidate_sampling = _sample_rows(
            rows, metrics_config.d3_candidate_max_examples, seed + offset,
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
            console.print(f"    [yellow]Diversity error:[/yellow] {exc}")
            dataset_report["diversity"] = {"metric": "diversity", "error": str(exc)}

        analysis_rows, analysis_sampling = _sample_rows(rows, analysis_cap, seed + (offset * 100))
        prepared_examples = [
            _prepare_example(row, task_type=task_type, source_index=i)
            for i, row in enumerate(analysis_rows)
        ]
        sample_records = [
            {"sample_id": ex.sample_id, "source_index": ex.source_index,
             "input_text": ex.input_text, "output_text": ex.output_text}
            for ex in prepared_examples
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
                for rec, diff in zip(sample_records, difficulty_samples):
                    rec["difficulty"] = diff
                dataset_report["difficulty"] = _aggregate_difficulty(
                    difficulty_samples, beta=metrics_config.d3_upd_beta,
                )
            except Exception as exc:
                console.print(f"    [yellow]Difficulty error:[/yellow] {exc}")
                dataset_report["difficulty"] = {"metric": "difficulty", "error": str(exc)}
        else:
            dataset_report["difficulty"] = {"metric": "difficulty", "error": "Skipped (--skip-difficulty)"}

        if judge is not None:
            try:
                dep_samples = _run_examples_concurrently(
                    examples=prepared_examples,
                    worker=lambda ex, _tt=task_type: judge.score_example(ex, task_type=_tt),
                    console=console,
                    description=f"    Dependability ({name})",
                )
                for rec, dep in zip(sample_records, dep_samples):
                    rec["dependability"] = dep
                dataset_report["dependability"] = _aggregate_dependability(
                    dep_samples, judge_model=metrics_config.d3_judge_model,
                )
            except Exception as exc:
                console.print(f"    [yellow]Dependability error:[/yellow] {exc}")
                dataset_report["dependability"] = {"metric": "dependability", "error": str(exc)}
        else:
            dataset_report["dependability"] = {"metric": "dependability", "error": "Judge unavailable"}

        metrics_report["datasets"][name] = dataset_report
        save_jsonl(sample_records, d3_dir / f"{_sanitize_name(name)}.jsonl")

    with open(bench_out / "d3_metrics.json", "w") as f:
        json.dump(metrics_report, f, indent=2)
    console.print(f"  [green]✓[/green] Saved {bench_out / 'd3_metrics.json'}")
    return metrics_report


_NUMERIC_FIELDS = [
    "row_count",
    "diversity:vendi_score",
    "diversity:mean_min_distance",
    "diversity:median_min_distance",
    "diversity:p90_min_distance",
    "diversity:min_min_distance",
    "diversity:max_min_distance",
    "difficulty:mean_upd",
    "difficulty:median_upd",
    "difficulty:mean_entropy",
    "difficulty:median_entropy",
    "difficulty:mean_loss",
    "difficulty:median_loss",
    "difficulty:mean_completion_tokens",
    "dependability:mean_judge_score",
    "dependability:median_judge_score",
    "dependability:score_1",
    "dependability:score_2",
    "dependability:score_3",
    "dependability:score_4",
    "dependability:score_5",
    "difficulty:sample_count",
    "dependability:sample_count",
]

_FIELDNAMES = ["benchmark", "variant"] + _NUMERIC_FIELDS


def _build_row(bench: str, variant: str, vdata: dict) -> dict:
    div = vdata.get("diversity", {})
    diff = vdata.get("difficulty", {})
    dep = vdata.get("dependability", {})
    return {
        "benchmark": bench,
        "variant": variant,
        "row_count": vdata.get("row_count", ""),
        "diversity:vendi_score": div.get("vendi_score", ""),
        "diversity:mean_min_distance": div.get("mean_min_distance", ""),
        "diversity:median_min_distance": div.get("median_min_distance", ""),
        "diversity:p90_min_distance": div.get("p90_min_distance", ""),
        "diversity:min_min_distance": div.get("min_min_distance", ""),
        "diversity:max_min_distance": div.get("max_min_distance", ""),
        "difficulty:mean_upd": diff.get("mean_upd", ""),
        "difficulty:median_upd": diff.get("median_upd", ""),
        "difficulty:mean_entropy": diff.get("mean_entropy", ""),
        "difficulty:median_entropy": diff.get("median_entropy", ""),
        "difficulty:mean_loss": diff.get("mean_loss", ""),
        "difficulty:median_loss": diff.get("median_loss", ""),
        "difficulty:mean_completion_tokens": diff.get("mean_completion_tokens", ""),
        "dependability:mean_judge_score": dep.get("mean_judge_score", ""),
        "dependability:median_judge_score": dep.get("median_judge_score", ""),
        "dependability:score_1": dep.get("score_distribution", {}).get("1", ""),
        "dependability:score_2": dep.get("score_distribution", {}).get("2", ""),
        "dependability:score_3": dep.get("score_distribution", {}).get("3", ""),
        "dependability:score_4": dep.get("score_distribution", {}).get("4", ""),
        "dependability:score_5": dep.get("score_distribution", {}).get("5", ""),
        "difficulty:sample_count": diff.get("sample_count", ""),
        "dependability:sample_count": dep.get("sample_count", ""),
    }


def _average_rows(rows: list[dict], variant: str) -> dict:
    """Compute per-column averages for all rows matching *variant*."""
    matching = [r for r in rows if r["variant"] == variant]
    if not matching:
        return {}
    avg: dict[str, object] = {"benchmark": "AVERAGE", "variant": variant}
    for field in _NUMERIC_FIELDS:
        values = []
        for r in matching:
            v = r.get(field, "")
            if v != "" and v is not None:
                try:
                    values.append(float(v))
                except (ValueError, TypeError):
                    pass
        avg[field] = round(sum(values) / len(values), 6) if values else ""
    return avg


def results_to_csv(all_results: dict[str, dict], output_path: Path) -> None:
    rows: list[dict] = []
    for bench, data in sorted(all_results.items()):
        for variant, vdata in sorted(data.get("datasets", {}).items()):
            rows.append(_build_row(bench, variant, vdata))

    if not rows:
        console.print("[yellow]No results to write[/yellow]")
        return

    variants = sorted({r["variant"] for r in rows})
    avg_rows = [_average_rows(rows, v) for v in variants]
    all_rows = rows + [r for r in avg_rows if r]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_rows)
    console.print(f"\n[green]✓[/green] CSV written: {output_path} ({len(all_rows)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Compute D3 metrics for all benchmarks")
    parser.add_argument("--datasets", type=Path,
                        default=Path("artifacts/rag_experiment/datasets.json"))
    parser.add_argument("--benchmarks", nargs="*", default=None)
    parser.add_argument("--out", type=Path,
                        default=Path("artifacts/rag_experiment/d3_all"))
    parser.add_argument("--skip-difficulty", action="store_true",
                        help="Skip difficulty scoring (avoids client sessions)")
    args = parser.parse_args()

    manifest = json.loads(args.datasets.read_text())
    bench_paths = manifest["benchmarks"]
    benchmarks = args.benchmarks or list(bench_paths.keys())

    args.out.mkdir(parents=True, exist_ok=True)

    metrics_config = MetricsConfig()
    cache = MetricsCache()

    difficulty_scorer: DifficultyScorer | None = None
    if not args.skip_difficulty:
        try:
            difficulty_scorer = DifficultyScorer(
                model_id="llama-3.1-8b",
                top_k_logprobs=metrics_config.d3_topk_logprobs,
                upd_beta=metrics_config.d3_upd_beta,
                cache=cache,
            )
            console.print("[green]✓[/green] Difficulty scorer ready")
        except Exception as e:
            console.print(f"[yellow]Warning:[/yellow] Difficulty scoring unavailable: {e}")
    else:
        console.print("[dim]Skipping difficulty scoring (--skip-difficulty)[/dim]")

    judge: DependabilityJudge | None = None
    try:
        judge = DependabilityJudge(metrics_config.d3_judge_model, cache=cache)
        console.print("[green]✓[/green] Dependability judge ready (GPT-4.1-mini)")
    except Exception as e:
        console.print(f"[yellow]Warning:[/yellow] Dependability judging unavailable: {e}")

    all_results = {}
    try:
        for bench in benchmarks:
            if bench not in bench_paths:
                console.print(f"  [yellow]SKIP[/yellow] {bench}: not in datasets.json")
                continue
            result = run_d3_for_benchmark(
                benchmark=bench,
                dataset_dir=Path(bench_paths[bench]),
                output_dir=args.out,
                metrics_config=metrics_config,
                difficulty_scorer=difficulty_scorer,
                judge=judge,
                cache=cache,
                task_type=BENCHMARK_TASK_TYPE.get(bench, "generic"),
            )
            if result:
                all_results[bench] = result
    finally:
        if difficulty_scorer is not None:
            difficulty_scorer.close()
        cache.close()

    csv_path = args.out / "d3_metrics_all.csv"
    results_to_csv(all_results, csv_path)

    console.print(f"\n{'=' * 60}")
    console.print(f"  D3 metrics computed for {len(all_results)}/{len(benchmarks)} benchmarks")
    console.print(f"  CSV: {csv_path}")
    console.print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
