#!/usr/bin/env python3
"""Comprehensive error analysis across generation methods, benchmarks, and task types.

Answers:
  1. Which methods → best performance, calibration, distribution fidelity?
  2. Which distributional properties correlate with which error patterns?
  3. Do trends vary by task type, and are there systematic method×task interactions?

Outputs: artifacts/analysis/error_analysis/
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

warnings.filterwarnings("ignore")

NO_RECIPE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = NO_RECIPE_DIR / "artifacts" / "analysis" / "quality_prediction" / "unified_data.csv"
OUT_DIR = NO_RECIPE_DIR / "artifacts" / "analysis" / "error_analysis"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df["method_family"] = df["category"].map({
        "example_selection": "few-shot",
        "manual_conditioning": "manual",
        "filtering": "filtering",
    })
    df["pgr"] = pd.to_numeric(df["pgr"], errors="coerce")
    df["gap_to_real"] = pd.to_numeric(df["gap_to_real"], errors="coerce")
    return df


# ── 1. Performance profile per method ────────────────────────────────────

def performance_profile(df: pd.DataFrame) -> dict:
    """For each method: mean score, mean PGR, rank across benchmarks."""
    results = {}

    # Per-method summary across benchmarks
    method_summary = (
        df.groupby(["category", "method"])
        .agg(
            mean_score=("score", "mean"),
            std_score=("score", "std"),
            mean_pgr=("pgr", "mean"),
            mean_gap=("gap_to_real", "mean"),
            n_benchmarks=("benchmark", "nunique"),
            benchmarks=("benchmark", lambda x: sorted(x.unique().tolist())),
        )
        .sort_values("mean_score", ascending=False)
    )

    # Per-benchmark rank of each method
    rank_df = df.copy()
    rank_df["rank"] = rank_df.groupby("benchmark")["score"].rank(
        ascending=False, method="min"
    )
    rank_summary = (
        rank_df.groupby(["category", "method"])["rank"]
        .agg(["mean", "std", "min", "max"])
        .rename(columns={"mean": "mean_rank", "std": "std_rank", "min": "best_rank", "max": "worst_rank"})
    )

    results["method_summary"] = method_summary.reset_index().to_dict(orient="records")
    results["rank_summary"] = rank_summary.reset_index().to_dict(orient="records")
    return results


# ── 2. Distribution fidelity metrics ─────────────────────────────────────

def distribution_fidelity(df: pd.DataFrame) -> dict:
    """How well does each method preserve real-data distributional properties?"""
    dist_metrics = [
        "mean_nn_dist", "length_ratio", "length_std_ratio", "ttr_ratio",
        "vocab_overlap", "length_wasserstein", "self_bleu", "vendi_score",
    ]
    available = [m for m in dist_metrics if m in df.columns]

    # Per method-family: mean distributional metrics
    family_dist = (
        df.groupby(["method_family", "method"])[available]
        .mean()
        .round(4)
    )

    # Composite "distribution fidelity" score: lower distance, higher overlap
    df_copy = df.copy()
    # Normalize each metric within benchmark (0=worst, 1=best)
    fidelity_cols = []
    for m in available:
        col = f"{m}_norm"
        if m in ["vocab_overlap", "vendi_score", "ttr_ratio"]:
            # higher is better
            df_copy[col] = df_copy.groupby("benchmark")[m].transform(
                lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9)
            )
        else:
            # lower is better (distances, ratios away from 1)
            df_copy[col] = df_copy.groupby("benchmark")[m].transform(
                lambda x: 1 - (x - x.min()) / (x.max() - x.min() + 1e-9)
            )
        fidelity_cols.append(col)

    df_copy["dist_fidelity"] = df_copy[fidelity_cols].mean(axis=1)

    fidelity_by_method = (
        df_copy.groupby(["category", "method"])["dist_fidelity"]
        .agg(["mean", "std"])
        .round(4)
        .sort_values("mean", ascending=False)
    )

    # Correlation: dist_fidelity vs score (within benchmark)
    corr_by_bench = {}
    for bench, sub in df_copy.groupby("benchmark"):
        if len(sub) < 5:
            continue
        rho, pval = spearmanr(sub["dist_fidelity"], sub["score"])
        corr_by_bench[bench] = {"rho": round(rho, 4), "p": round(pval, 4), "n": len(sub)}

    return {
        "family_distributional_means": family_dist.reset_index().to_dict(orient="records"),
        "fidelity_by_method": fidelity_by_method.reset_index().to_dict(orient="records"),
        "fidelity_vs_score_by_benchmark": corr_by_bench,
    }


# ── 3. Error type analysis ───────────────────────────────────────────────

def error_type_analysis(df: pd.DataFrame) -> dict:
    """Characterize error profiles: gap decomposition, worst benchmarks."""
    results = {}

    # For each method: which benchmarks are worst?
    worst_cases = []
    for (cat, method), sub in df.groupby(["category", "method"]):
        if len(sub) < 3:
            continue
        sorted_sub = sub.sort_values("score")
        worst = sorted_sub.head(2)
        best = sorted_sub.tail(2)
        for _, row in worst.iterrows():
            worst_cases.append({
                "category": cat,
                "method": method,
                "benchmark": row["benchmark"],
                "task_type": row["task_type"],
                "score": round(row["score"], 4),
                "real_score": round(row["real_score"], 4) if pd.notna(row["real_score"]) else None,
                "gap": round(row["gap_to_real"], 4) if pd.notna(row["gap_to_real"]) else None,
                "pgr": round(row["pgr"], 4) if pd.notna(row["pgr"]) else None,
                "status": "worst",
            })
        for _, row in best.iterrows():
            worst_cases.append({
                "category": cat,
                "method": method,
                "benchmark": row["benchmark"],
                "task_type": row["task_type"],
                "score": round(row["score"], 4),
                "real_score": round(row["real_score"], 4) if pd.notna(row["real_score"]) else None,
                "gap": round(row["gap_to_real"], 4) if pd.notna(row["gap_to_real"]) else None,
                "pgr": round(row["pgr"], 4) if pd.notna(row["pgr"]) else None,
                "status": "best",
            })
    results["best_worst_per_method"] = worst_cases

    # Gap-to-real decomposition: by task type × method family
    gap_decomp = (
        df.groupby(["task_type", "method_family"])
        .agg(
            mean_score=("score", "mean"),
            mean_gap=("gap_to_real", "mean"),
            mean_pgr=("pgr", "mean"),
            std_pgr=("pgr", "std"),
            n=("score", "count"),
        )
        .round(4)
    )
    results["gap_by_tasktype_family"] = gap_decomp.reset_index().to_dict(orient="records")

    # Which methods close the most gap to real (PGR)?
    pgr_ranking = (
        df.groupby(["category", "method"])["pgr"]
        .agg(["mean", "std", "count"])
        .sort_values("mean", ascending=False)
        .round(4)
    )
    results["pgr_ranking"] = pgr_ranking.reset_index().to_dict(orient="records")

    return results


# ── 4. Distributional diagnostics as mismatch proxies ────────────────────

def mismatch_diagnostics(df: pd.DataFrame) -> dict:
    """Map distributional metrics to coverage / fidelity / ambiguity proxies."""

    coverage_proxies = ["vendi_score", "intra_vendi"]
    fidelity_proxies = ["mean_nn_dist", "length_wasserstein", "vocab_overlap", "ttr_ratio"]
    ambiguity_proxies = ["self_bleu", "loss_std", "loss_skew", "mean_entropy"]

    regime_corrs = {}
    for regime_name, proxies in [
        ("coverage", coverage_proxies),
        ("fidelity", fidelity_proxies),
        ("ambiguity", ambiguity_proxies),
    ]:
        avail = [p for p in proxies if p in df.columns]
        per_bench = {}
        for bench, sub in df.groupby("benchmark"):
            if len(sub) < 5:
                continue
            bench_corrs = {}
            for metric in avail:
                vals = sub[metric].dropna()
                scores = sub.loc[vals.index, "score"]
                if len(vals) < 5:
                    continue
                rho, pval = spearmanr(vals, scores)
                bench_corrs[metric] = {"rho": round(rho, 4), "p": round(pval, 4)}
            per_bench[bench] = bench_corrs
        regime_corrs[regime_name] = per_bench

    return regime_corrs


# ── 5. Method × task interaction analysis ────────────────────────────────

def method_task_interactions(df: pd.DataFrame) -> dict:
    """Do method rankings change across task types / benchmarks?"""

    # Rank each method within each benchmark
    rank_matrix = df.pivot_table(
        index="method", columns="benchmark", values="score", aggfunc="first"
    )
    rank_matrix_ranks = rank_matrix.rank(ascending=False, method="min")

    # Kendall's W (concordance) across benchmarks
    # If methods rank similarly across benchmarks → high W
    n_methods = rank_matrix_ranks.shape[0]
    n_benchmarks = rank_matrix_ranks.dropna(axis=1, how="any").shape[1]

    ranks_clean = rank_matrix_ranks.dropna(axis=1, how="any")
    if n_benchmarks >= 3 and n_methods >= 3:
        R = ranks_clean.values
        mean_ranks = R.mean(axis=1)
        S = n_benchmarks * np.sum((mean_ranks - mean_ranks.mean()) ** 2)
        W = 12 * S / (n_benchmarks ** 2 * (n_methods ** 3 - n_methods))
    else:
        W = np.nan

    # Pairwise rank correlation between benchmarks
    bench_rank_corrs = {}
    bench_cols = ranks_clean.columns.tolist()
    for i in range(len(bench_cols)):
        for j in range(i + 1, len(bench_cols)):
            b1, b2 = bench_cols[i], bench_cols[j]
            rho, _ = spearmanr(ranks_clean[b1], ranks_clean[b2])
            bench_rank_corrs[f"{b1}_vs_{b2}"] = round(rho, 4)

    # Best method per benchmark
    best_per_bench = {}
    for bench in rank_matrix.columns:
        col = rank_matrix[bench].dropna()
        if len(col) == 0:
            continue
        best = col.idxmax()
        best_per_bench[bench] = {
            "best_method": best,
            "score": round(col[best], 4),
            "runner_up": col.drop(best).idxmax() if len(col) > 1 else None,
            "runner_up_score": round(col.drop(best).max(), 4) if len(col) > 1 else None,
        }

    # Method family × task type: does family rank differ?
    family_task = (
        df.groupby(["task_type", "method_family"])
        .agg(mean_score=("score", "mean"), mean_pgr=("pgr", "mean"), n=("score", "count"))
        .round(4)
    )

    return {
        "kendalls_W": round(float(W), 4) if not np.isnan(W) else None,
        "n_methods_in_concordance": int(n_methods),
        "n_benchmarks_in_concordance": int(n_benchmarks),
        "interpretation": (
            "W near 1 = methods rank similarly across benchmarks (universal ranking); "
            "W near 0 = rankings are task-dependent"
        ),
        "pairwise_benchmark_rank_correlations": bench_rank_corrs,
        "best_method_per_benchmark": best_per_bench,
        "family_x_task_type": family_task.reset_index().to_dict(orient="records"),
    }


# ── 6. Within-method variance: which methods are most/least stable? ──────

def method_stability(df: pd.DataFrame) -> dict:
    """Coefficient of variation of score across benchmarks per method."""
    stability = (
        df.groupby(["category", "method"])
        .agg(
            mean_score=("score", "mean"),
            std_score=("score", "std"),
            cv=("score", lambda x: x.std() / x.mean() if x.mean() > 0 else np.nan),
            min_score=("score", "min"),
            max_score=("score", "max"),
            range_score=("score", lambda x: x.max() - x.min()),
            n_benchmarks=("benchmark", "nunique"),
        )
        .round(4)
        .sort_values("cv")
    )
    return {"stability": stability.reset_index().to_dict(orient="records")}


# ── 7. Key metric correlations with performance, by task type ────────────

def metric_performance_correlations(df: pd.DataFrame) -> dict:
    """Within-benchmark Spearman of each metric vs score, split by task type."""
    key_metrics = [
        "vendi_score", "mean_nn_dist", "self_bleu", "mean_loss",
        "judge_score", "mean_entropy", "loss_std", "loss_skew",
        "length_ratio", "ttr_ratio", "vocab_overlap", "length_wasserstein",
    ]
    available = [m for m in key_metrics if m in df.columns]

    by_task_type = {}
    for tt in df["task_type"].unique():
        sub_tt = df[df["task_type"] == tt]
        corrs = {}
        for metric in available:
            pooled_rhos = []
            for bench, sub in sub_tt.groupby("benchmark"):
                vals = sub[metric].dropna()
                scores = sub.loc[vals.index, "score"]
                if len(vals) < 5:
                    continue
                rho, _ = spearmanr(vals, scores)
                pooled_rhos.append(rho)
            if pooled_rhos:
                corrs[metric] = {
                    "mean_rho": round(np.mean(pooled_rhos), 4),
                    "std_rho": round(np.std(pooled_rhos), 4),
                    "n_benchmarks": len(pooled_rhos),
                }
        by_task_type[tt] = corrs

    return by_task_type


# ── 8. "Beats real data" and "beats teacher" cases ───────────────────────

def exceptional_cases(df: pd.DataFrame) -> dict:
    """Where does synthetic training beat real-data training or teacher?"""
    beats_real = df[df["gap_to_real"] < 0].copy()
    if len(beats_real) > 0:
        beats_real_list = (
            beats_real[["category", "method", "benchmark", "score", "real_score", "gap_to_real"]]
            .sort_values("gap_to_real")
            .round(4)
            .to_dict(orient="records")
        )
    else:
        beats_real_list = []

    return {
        "synthetic_beats_real": beats_real_list,
        "n_cases": len(beats_real_list),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()

    results = {}

    print("=" * 70)
    print("ERROR ANALYSIS: Synthetic Distillation Results")
    print("=" * 70)

    # 1. Performance profile
    print("\n── 1. Performance Profile ──")
    perf = performance_profile(df)
    results["performance"] = perf
    top5 = sorted(perf["method_summary"], key=lambda x: -x["mean_score"])[:5]
    bot5 = sorted(perf["method_summary"], key=lambda x: x["mean_score"])[:5]
    print("Top 5 methods by mean score:")
    for m in top5:
        print(f"  {m['method']:30s}  score={m['mean_score']:.4f}  pgr={m['mean_pgr']:.4f}  n_bench={m['n_benchmarks']}")
    print("Bottom 5:")
    for m in bot5:
        print(f"  {m['method']:30s}  score={m['mean_score']:.4f}  pgr={m['mean_pgr']:.4f}  n_bench={m['n_benchmarks']}")

    # 2. Distribution fidelity
    print("\n── 2. Distribution Fidelity ──")
    dist = distribution_fidelity(df)
    results["distribution_fidelity"] = dist
    print("Fidelity vs score correlation (within benchmark):")
    for bench, corr in sorted(dist["fidelity_vs_score_by_benchmark"].items()):
        sig = "*" if corr["p"] < 0.05 else ""
        print(f"  {bench:20s}  rho={corr['rho']:+.3f}  p={corr['p']:.3f} {sig}")

    # 3. Error type analysis
    print("\n── 3. Error Type / Gap Analysis ──")
    err = error_type_analysis(df)
    results["error_types"] = err
    print("Gap by task_type × method_family:")
    for row in err["gap_by_tasktype_family"]:
        print(f"  {row['task_type']:8s} × {row['method_family']:10s}  "
              f"score={row['mean_score']:.3f}  gap={row['mean_gap']:+.3f}  "
              f"pgr={row['mean_pgr']:.3f}  n={row['n']}")

    # 4. Mismatch diagnostics
    print("\n── 4. Mismatch Regime Diagnostics ──")
    mismatch = mismatch_diagnostics(df)
    results["mismatch_diagnostics"] = mismatch
    for regime, benchmarks in mismatch.items():
        print(f"\n  {regime.upper()}:")
        for bench, metrics in benchmarks.items():
            top_metric = max(metrics.items(), key=lambda x: abs(x[1]["rho"])) if metrics else (None, None)
            if top_metric[0]:
                sig = "*" if top_metric[1]["p"] < 0.05 else ""
                print(f"    {bench:20s}  strongest={top_metric[0]:20s}  rho={top_metric[1]['rho']:+.3f} {sig}")

    # 5. Method × task interactions
    print("\n── 5. Method × Task Interactions ──")
    inter = method_task_interactions(df)
    results["interactions"] = inter
    print(f"  Kendall's W = {inter['kendalls_W']}  ({inter['n_methods_in_concordance']} methods × {inter['n_benchmarks_in_concordance']} benchmarks)")
    print(f"  {inter['interpretation']}")
    print("\n  Best method per benchmark:")
    for bench, info in sorted(inter["best_method_per_benchmark"].items()):
        print(f"    {bench:20s}  {info['best_method']:25s} ({info['score']:.3f})  "
              f"runner-up: {info.get('runner_up', '?')} ({info.get('runner_up_score', 0):.3f})")

    # 6. Method stability
    print("\n── 6. Method Stability (CV across benchmarks) ──")
    stab = method_stability(df)
    results["stability"] = stab
    print("Most stable (lowest CV):")
    for s in stab["stability"][:5]:
        print(f"  {s['method']:30s}  CV={s['cv']:.4f}  range=[{s['min_score']:.3f}, {s['max_score']:.3f}]")
    print("Least stable (highest CV):")
    for s in stab["stability"][-5:]:
        print(f"  {s['method']:30s}  CV={s['cv']:.4f}  range=[{s['min_score']:.3f}, {s['max_score']:.3f}]")

    # 7. Metric correlations by task type
    print("\n── 7. Metric × Performance Correlations by Task Type ──")
    met_corr = metric_performance_correlations(df)
    results["metric_correlations_by_task_type"] = met_corr
    for tt, corrs in met_corr.items():
        print(f"\n  Task type: {tt}")
        sorted_corrs = sorted(corrs.items(), key=lambda x: -abs(x[1]["mean_rho"]))
        for metric, vals in sorted_corrs[:5]:
            print(f"    {metric:25s}  mean_rho={vals['mean_rho']:+.3f}  (±{vals['std_rho']:.3f}, n={vals['n_benchmarks']})")

    # 8. Exceptional cases
    print("\n── 8. Exceptional Cases (synthetic > real) ──")
    exc = exceptional_cases(df)
    results["exceptional"] = exc
    print(f"  {exc['n_cases']} cases where synthetic beats real data:")
    for case in exc["synthetic_beats_real"][:10]:
        print(f"    {case['method']:25s} on {case['benchmark']:15s}  "
              f"synth={case['score']:.3f} > real={case['real_score']:.3f}  delta={case['gap_to_real']:+.3f}")

    # Save
    with open(OUT_DIR / "error_analysis.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n\nFull results: {OUT_DIR / 'error_analysis.json'}")


if __name__ == "__main__":
    main()
