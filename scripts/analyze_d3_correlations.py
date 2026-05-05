#!/usr/bin/env python3
"""Analyze D3 intrinsic metrics vs downstream performance.

Reads from paper_tables/ (or a specified export dir), computes
per-benchmark Spearman correlations, generates scatter plots for the
strongest predictors, and outputs a heatmap of all metrics x benchmarks.

Re-runnable: automatically picks up new benchmarks as they appear.

Usage:
    python scripts/analyze_d3_correlations.py
    python scripts/analyze_d3_correlations.py --export-dir paper_tables
    python scripts/analyze_d3_correlations.py --no-plots   # correlation table only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

NO_RECIPE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EXPORT = NO_RECIPE_DIR / "paper_tables"
OUTPUT_DIR = NO_RECIPE_DIR / "artifacts" / "analysis"

ENCODER_BENCHMARKS = {"banking77", "clinc150", "conll2003", "mnli", "squad_v2"}
DECODER_BENCHMARKS = {"bfcl", "hellaswag", "xsum", "cuad", "spider", "gsm8k_cot_llama"}

D3_METRICS = [
    ("vendi_score", "diversity", "Vendi"),
    ("mean_min_distance", "diversity", "Mean NN dist"),
    ("max_min_distance", "diversity", "Max NN dist"),
    ("p90_min_distance", "diversity", "P90 NN dist"),
    ("mean_upd", "difficulty", "UPD"),
    ("mean_loss", "difficulty", "Token loss"),
    ("mean_entropy", "difficulty", "Entropy"),
    ("mean_judge_score", "dependability", "Judge"),
]

SUMMARY_METRICS = {
    "Diversity": "vendi_score",
    "Difficulty": "mean_upd",
    "Dependability": "mean_judge_score",
}

BENCH_SHORT = {
    "banking77": "Bank77", "clinc150": "CLINC", "conll2003": "CoNLL",
    "mnli": "MNLI", "squad_v2": "SQuAD", "bfcl": "BFCL",
    "hellaswag": "Hella.", "xsum": "XSum", "cuad": "CUAD",
    "spider": "Spider", "gsm8k_cot_llama": "GSM8K",
}


def load_data(export_dir: Path) -> list[dict]:
    rows = []
    for category in ["conditioning", "data_processing", "baselines"]:
        cat_dir = export_dir / category
        if not cat_dir.is_dir():
            continue
        for method_dir in sorted(cat_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            method = method_dir.name
            for bench_dir in sorted(method_dir.iterdir()):
                if not bench_dir.is_dir():
                    continue
                bench = bench_dir.name
                eval_path = bench_dir / "eval_results.json"
                d3_path = bench_dir / "d3_metrics.json"

                score = None
                if eval_path.exists():
                    e = json.loads(eval_path.read_text())
                    score = e.get("overall_score")

                d3_vals = {}
                if d3_path.exists():
                    d = json.loads(d3_path.read_text())
                    m = d.get("metrics", {})
                    div = m.get("diversity", {})
                    dep = m.get("dependability", {})
                    diff = m.get("difficulty", {})

                    for key, section_name, _ in D3_METRICS:
                        section = {
                            "diversity": div,
                            "difficulty": diff,
                            "dependability": dep,
                        }[section_name]
                        if isinstance(section, dict) and key in section:
                            output_key = key
                            d3_vals[output_key] = section[key]

                if score is not None and d3_vals:
                    row = {"category": category, "method": method, "bench": bench, "score": score}
                    row.update(d3_vals)
                    rows.append(row)
    return rows


def compute_correlations(rows: list[dict]) -> dict[str, dict[str, tuple[float, float, int]]]:
    """Returns {bench: {metric_key: (rho, pval, n)}}."""
    benchmarks = sorted(set(r["bench"] for r in rows))
    results = {}
    for bench in benchmarks:
        br = [r for r in rows if r["bench"] == bench]
        results[bench] = {}
        for key, section_name, _ in D3_METRICS:
            metric_key = key if section_name in {"diversity", "difficulty", "dependability"} else f"{section_name}_{key}"
            pairs = [(r["score"], r[metric_key]) for r in br if metric_key in r and r[metric_key] is not None]
            if len(pairs) < 4:
                continue
            scores = [p[0] for p in pairs]
            metrics = [p[1] for p in pairs]
            rho, pval = spearmanr(scores, metrics)
            results[bench][metric_key] = (float(rho), float(pval), len(pairs))
    return results


def print_correlation_table(corr: dict, rows: list[dict]):
    benchmarks = sorted(corr.keys())
    print(f"\n{'Metric':<16}", end="")
    for b in benchmarks:
        print(f"  {BENCH_SHORT.get(b, b):>8}", end="")
    print()
    print("-" * (16 + 10 * len(benchmarks)))

    for key, section_name, label in D3_METRICS:
        metric_key = key if section_name in {"diversity", "difficulty", "dependability"} else f"{section_name}_{key}"
        print(f"{label:<16}", end="")
        for b in benchmarks:
            entry = corr[b].get(metric_key)
            if entry:
                rho, pval, _ = entry
                sig = "*" if pval < 0.05 else " "
                print(f"  {rho:+.3f}{sig}", end="")
            else:
                print(f"     -   ", end="")
        print()
    print()

    enc_benchmarks = [b for b in benchmarks if b in ENCODER_BENCHMARKS]
    dec_benchmarks = [b for b in benchmarks if b in DECODER_BENCHMARKS]
    print("Summary (mean rho across task type):")
    print(f"{'Metric':<16}  {'Encoder':>8}  {'Decoder':>8}")
    print("-" * 36)
    for summary_label, key in SUMMARY_METRICS.items():
        enc_rhos = [corr[b][key][0] for b in enc_benchmarks if key in corr[b]]
        dec_rhos = [corr[b][key][0] for b in dec_benchmarks if key in corr[b]]
        enc_mean = f"{np.mean(enc_rhos):+.3f}" if enc_rhos else "  -  "
        dec_mean = f"{np.mean(dec_rhos):+.3f}" if dec_rhos else "  -  "
        print(f"{summary_label:<16}  {enc_mean:>8}  {dec_mean:>8}")
    print()


def save_csv(corr: dict, output_path: Path):
    benchmarks = sorted(corr.keys())
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["metric", "metric_label", "d3_axis"]
        for b in benchmarks:
            header.extend([f"{b}_rho", f"{b}_pval", f"{b}_n"])
        writer.writerow(header)

        for key, axis, label in D3_METRICS:
            row = [key, label, axis]
            for b in benchmarks:
                entry = corr[b].get(key)
                if entry:
                    rho, pval, n = entry
                    row.extend([f"{rho:.4f}", f"{pval:.4f}", str(n)])
                else:
                    row.extend(["", "", ""])
            writer.writerow(row)


def make_scatter(rows: list[dict], bench: str, metric_key: str, metric_label: str,
                 rho: float, pval: float, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    br = [r for r in rows if r["bench"] == bench and metric_key in r and r[metric_key] is not None and r["score"] is not None]
    if len(br) < 4:
        return

    fig, ax = plt.subplots(figsize=(5.5, 4.5))

    synth = [r for r in br if r["category"] != "baselines"]
    real = [r for r in br if r["category"] == "baselines"]

    ax.scatter(
        [r[metric_key] for r in synth],
        [r["score"] for r in synth],
        c="#4878CF", edgecolors="white", linewidth=0.5, s=50, zorder=3,
    )
    for r in synth:
        label = r["method"].replace("examples_", "").replace("manual_", "").replace("_k8", "")
        ax.annotate(label, (r[metric_key], r["score"]),
                    fontsize=5.5, ha="center", va="bottom", xytext=(0, 4),
                    textcoords="offset points", color="#555555")

    if real:
        ax.scatter(
            [r[metric_key] for r in real],
            [r["score"] for r in real],
            c="#E24A33", marker="D", edgecolors="white", linewidth=0.5, s=70, zorder=4,
            label="Real data",
        )
        for r in real:
            ax.annotate("real", (r[metric_key], r["score"]),
                        fontsize=6, ha="center", va="bottom", xytext=(0, 5),
                        textcoords="offset points", color="#E24A33", fontweight="bold")

    ax.set_xlabel(metric_label, fontsize=10)
    ax.set_ylabel("Downstream accuracy", fontsize=10)
    ax.set_title(f"{BENCH_SHORT.get(bench, bench)}: {metric_label} vs accuracy\n"
                 f"Spearman ρ = {rho:+.3f} (p = {pval:.3f})",
                 fontsize=10)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.3, linewidth=0.5)

    fig.tight_layout()
    fname = f"scatter_{bench}_{metric_key}.pdf"
    fig.savefig(output_dir / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


def make_heatmap(corr: dict, output_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    benchmarks = sorted(corr.keys())
    metric_keys = [key for key, _, _ in D3_METRICS]
    metric_labels = [label for _, _, label in D3_METRICS]

    matrix = np.full((len(metric_keys), len(benchmarks)), np.nan)
    sig_mask = np.zeros_like(matrix, dtype=bool)

    for j, b in enumerate(benchmarks):
        for i, key in enumerate(metric_keys):
            entry = corr[b].get(key)
            if entry:
                rho, pval, _ = entry
                matrix[i, j] = rho
                sig_mask[i, j] = pval < 0.05

    fig, ax = plt.subplots(figsize=(max(4, len(benchmarks) * 1.1 + 1.5), 4))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    for i in range(len(metric_keys)):
        for j in range(len(benchmarks)):
            val = matrix[i, j]
            if np.isnan(val):
                continue
            sig = "*" if sig_mask[i, j] else ""
            color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:+.2f}{sig}", ha="center", va="center",
                    fontsize=7, color=color, fontweight="bold" if sig else "normal")

    ax.set_xticks(range(len(benchmarks)))
    ax.set_xticklabels([BENCH_SHORT.get(b, b) for b in benchmarks], fontsize=8)
    ax.set_yticks(range(len(metric_keys)))
    ax.set_yticklabels(metric_labels, fontsize=8)
    ax.set_title("Spearman ρ: D3 intrinsic metrics vs downstream accuracy\n(* = p < 0.05)", fontsize=10)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Spearman ρ", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(output_dir / "heatmap_d3_correlations.pdf", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved heatmap_d3_correlations.pdf")


def find_strongest_per_benchmark(corr: dict) -> list[tuple[str, str, str, float, float]]:
    """Returns [(bench, metric_key, metric_label, rho, pval)] for strongest significant correlation per benchmark."""
    results = []
    for bench, metrics in corr.items():
        best_key, best_label, best_rho, best_pval = None, None, 0.0, 1.0
        for key, _, label in D3_METRICS:
            entry = metrics.get(key)
            if entry and entry[1] < 0.05 and abs(entry[0]) > abs(best_rho):
                best_key, best_label, best_rho, best_pval = key, label, entry[0], entry[1]
        if best_key:
            results.append((bench, best_key, best_label, best_rho, best_pval))
    return results


def main():
    parser = argparse.ArgumentParser(description="D3 intrinsic-extrinsic correlation analysis")
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    rows = load_data(args.export_dir)
    benchmarks = sorted(set(r["bench"] for r in rows))
    methods = sorted(set(r["method"] for r in rows))
    print(f"  {len(rows)} data points across {len(benchmarks)} benchmarks and {len(methods)} methods\n")

    print("Computing correlations...")
    corr = compute_correlations(rows)
    print_correlation_table(corr, rows)

    csv_path = args.output_dir / "d3_correlations.csv"
    save_csv(corr, csv_path)
    print(f"Saved correlation table to {csv_path}\n")

    if not args.no_plots:
        print("Generating scatter plots for significant correlations...")
        strongest = find_strongest_per_benchmark(corr)
        for bench, key, label, rho, pval in strongest:
            make_scatter(rows, bench, key, label, rho, pval, args.output_dir)

        also_plot = [
            ("banking77", "mean_loss", "Token loss"),
            ("banking77", "mean_entropy", "Entropy"),
            ("clinc150", "max_min_distance", "Max NN dist"),
        ]
        for bench, key, label in also_plot:
            entry = corr.get(bench, {}).get(key)
            if entry and (bench, key) not in [(s[0], s[1]) for s in strongest]:
                make_scatter(rows, bench, key, label, entry[0], entry[1], args.output_dir)

        print("\nGenerating heatmap...")
        make_heatmap(corr, args.output_dir)

    summary = corr_to_paper_values(corr)
    print("\nValues for paper Table (intrinsic-extrinsic-corr):")
    for row_label, values in summary.items():
        print(f"  {row_label}:", {BENCH_SHORT.get(b, b): f"{v:+.2f}" for b, v in values.items()})

    print("\nDone.")


def corr_to_paper_values(corr: dict) -> dict[str, dict[str, float]]:
    """Extract the rho values needed for the paper's 3-row summary table."""
    result = {}
    for summary_label, key in SUMMARY_METRICS.items():
        result[summary_label] = {}
        for bench in sorted(corr.keys()):
            entry = corr[bench].get(key)
            if entry:
                result[summary_label][bench] = entry[0]
    return result


if __name__ == "__main__":
    main()
