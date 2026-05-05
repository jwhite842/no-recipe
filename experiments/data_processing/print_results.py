#!/usr/bin/env python3
"""Aggregate data-processing experiment results into comparison tables.

Reads summary.json files from benchmark-runner output directories and
filter_metrics.jsonl from the pipeline to produce:
  - Per-benchmark x method score table
  - Mean score across benchmarks
  - Acceptance-rate summary

Usage:
    python experiments/data_processing/print_results.py
    python experiments/data_processing/print_results.py --experiment individual
    python experiments/data_processing/print_results.py --latex
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generate import BENCHMARK_LIST, NO_RECIPE_DIR

ARTIFACTS = NO_RECIPE_DIR / "artifacts" / "data_processing"

EXPERIMENT_DIRS = {
    "individual": ARTIFACTS / "individual",
    "stacking": ARTIFACTS / "stacking",
    "thresholds": ARTIFACTS / "thresholds",
}


# ── Data loading ─────────────────────────────────────────────────────────


def _find_summaries(root: Path) -> dict[str, dict[str, dict]]:
    """Return ``{variant: {bench: summary_dict}}``."""
    results: dict[str, dict[str, dict]] = defaultdict(dict)
    for summary_path in root.rglob("summary.json"):
        parts = summary_path.relative_to(root).parts
        if len(parts) < 3:
            continue
        variant = parts[0]
        bench = parts[1]
        with open(summary_path) as f:
            results[variant][bench] = json.load(f)
    return dict(results)


def _extract_score(summary: dict) -> float | None:
    """Pull the primary score from a benchmark-runner summary."""
    for key in (
        "overall_score", "score", "f1", "accuracy",
        "exact_match", "rouge_l", "execution_accuracy",
    ):
        if key in summary:
            val = summary[key]
            if isinstance(val, (int, float)):
                return round(float(val), 4)
    scores = summary.get("scores", {})
    if scores:
        vals = [v for v in scores.values() if isinstance(v, (int, float))]
        if vals:
            return round(sum(vals) / len(vals), 4)
    return None


def _load_filter_metrics() -> dict[tuple[str, str], dict]:
    """Return ``{(bench, method): metrics}`` from filter_metrics.jsonl."""
    path = ARTIFACTS / "filter_metrics.jsonl"
    if not path.exists():
        return {}
    results = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            key = (entry.get("benchmark", ""), entry.get("method", ""))
            results[key] = entry
    return results


# ── Tables ───────────────────────────────────────────────────────────────


def print_score_table(
    results: dict[str, dict[str, dict]], benchmarks: list[str],
):
    variants = sorted(results.keys())
    if not variants:
        print("  No results found.")
        return

    header = f"{'Method':<35}" + "".join(f"{b:>12}" for b in benchmarks) + f"{'Mean':>10}"
    print(header)
    print("-" * len(header))

    for variant in variants:
        scores = []
        row = f"{variant:<35}"
        for bench in benchmarks:
            summary = results[variant].get(bench)
            if summary is None:
                row += f"{'--':>12}"
            else:
                s = _extract_score(summary)
                if s is not None:
                    scores.append(s)
                    row += f"{s:>12.4f}"
                else:
                    row += f"{'?':>12}"
        mean = sum(scores) / len(scores) if scores else 0
        row += f"{mean:>10.4f}"
        print(row)


def print_acceptance_table(filter_metrics: dict):
    """Print acceptance-rate summary from filter_metrics.jsonl."""
    if not filter_metrics:
        print("  No filter metrics found.")
        return

    by_method: dict[str, list[dict]] = defaultdict(list)
    for (_bench, method), entry in filter_metrics.items():
        by_method[method].append(entry)

    header = f"{'Method':<35}{'Rate':>10}{'Generated':>12}{'Accepted':>10}"
    print(header)
    print("-" * len(header))

    for method in sorted(by_method):
        entries = by_method[method]
        rates = [e.get("acceptance_rate", 0) for e in entries]
        gen = sum(e.get("total_generated", 0) for e in entries)
        acc = sum(e.get("accepted", 0) for e in entries)
        mean_rate = sum(rates) / len(rates) if rates else 0
        print(f"{method:<35}{mean_rate:>10.1%}{gen:>12}{acc:>10}")


def print_latex_table(
    results: dict[str, dict[str, dict]], benchmarks: list[str],
):
    variants = sorted(results.keys())
    col_spec = "l" + "r" * (len(benchmarks) + 1)
    cols = " & ".join(["Method"] + benchmarks + ["Mean"])

    print(f"\\begin{{tabular}}{{{col_spec}}}")
    print("\\toprule")
    print(f"{cols} \\\\")
    print("\\midrule")

    for variant in variants:
        scores = []
        cells = [variant.replace("_", "\\_")]
        for bench in benchmarks:
            summary = results[variant].get(bench)
            s = _extract_score(summary) if summary else None
            if s is not None:
                scores.append(s)
                cells.append(f"{s:.4f}")
            else:
                cells.append("--")
        mean = sum(scores) / len(scores) if scores else 0
        cells.append(f"{mean:.4f}")
        print(" & ".join(cells) + " \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")


# ── CLI ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Data processing results")
    parser.add_argument(
        "--experiment",
        choices=list(EXPERIMENT_DIRS) + ["all"],
        default="all",
    )
    parser.add_argument("--latex", action="store_true")
    args = parser.parse_args()

    experiments = (
        list(EXPERIMENT_DIRS)
        if args.experiment == "all"
        else [args.experiment]
    )

    filter_metrics = _load_filter_metrics()

    for exp in experiments:
        root = EXPERIMENT_DIRS[exp]
        if not root.exists():
            print(f"\n  [{exp}] No artifacts at {root}")
            continue

        print(f"\n{'='*60}")
        print(f"  {exp.upper()} — Score Table")
        print(f"{'='*60}\n")

        results = _find_summaries(root)
        print_score_table(results, BENCHMARK_LIST)

        if args.latex:
            print(f"\n  LaTeX:\n")
            print_latex_table(results, BENCHMARK_LIST)

    print(f"\n{'='*60}")
    print(f"  Acceptance Rate Summary")
    print(f"{'='*60}\n")
    print_acceptance_table(filter_metrics)


if __name__ == "__main__":
    main()
