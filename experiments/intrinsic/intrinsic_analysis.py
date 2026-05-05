#!/usr/bin/env python3
"""Intrinsic analysis of generated datasets -- no training required.

Computes distributional metrics (Vendi score, mean NN distance, word count,
self-similarity, label divergence) for all generated JSONL files against
real training data.

Usage:
    python experiments/intrinsic/intrinsic_analysis.py
    python experiments/intrinsic/intrinsic_analysis.py --benchmarks banking77 clinc150
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark_runner.eval.distribution import (
    _extract_texts,
    _get_embeddings,
    _js_divergence,
    _nearest_neighbor_distance_stats,
    _tokenize,
    _vendi_score,
    _word_count_stats,
)

NO_RECIPE_DIR = Path(__file__).resolve().parent.parent.parent
GEN_DIR = NO_RECIPE_DIR / "data" / "generated"
CACHE = Path.home() / ".cache/benchmark-runner/presets"
OUT_DIR = NO_RECIPE_DIR / "artifacts" / "intrinsic_analysis"

BENCHMARKS = {
    "banking77":        "classification",
    "clinc150":         "classification",
    "conll2003":        "ner",
    "mnli":             "classification",
    "squad_v2":         "extraction",
    "bfcl":             "function_calling",
    "hellaswag":        "instruction",
    "xsum":             "instruction",
    "cuad":             "extraction",
    "spider":           "instruction",
    "gsm8k_cot_llama":  "instruction",
}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def self_similarity_jaccard(rows, task_type):
    """Mean pairwise Jaccard similarity on token sets (sampled for speed)."""
    import random
    texts = _extract_texts(rows, task_type)
    if len(texts) < 2:
        return 0.0

    token_sets = [set(_tokenize(t)) for t in texts]
    rng = random.Random(42)
    n_pairs = min(5000, len(token_sets) * (len(token_sets) - 1) // 2)
    indices = list(range(len(token_sets)))

    total = 0.0
    for _ in range(n_pairs):
        i, j = rng.sample(indices, 2)
        a, b = token_sets[i], token_sets[j]
        union = a | b
        if union:
            total += len(a & b) / len(union)

    return round(total / n_pairs, 4)


def label_kl(real_rows, syn_rows):
    """KL divergence of synthetic label distribution from real."""
    import math
    real_counts = Counter(r.get("label", "") for r in real_rows)
    syn_counts = Counter(r.get("label", "") for r in syn_rows)
    all_labels = set(real_counts) | set(syn_counts)
    real_total = sum(real_counts.values()) or 1
    syn_total = sum(syn_counts.values()) or 1

    kl = 0.0
    for label in all_labels:
        p = real_counts.get(label, 0) / real_total
        q = syn_counts.get(label, 0) / syn_total
        if p > 0 and q > 0:
            kl += p * math.log(p / q)
        elif p > 0:
            kl += p * math.log(p / (1e-10))
    return round(kl, 4)


def analyze_one(bench, task_type, real_rows, syn_rows, syn_name, embedding_model="text-embedding-3-small"):
    """Compute all intrinsic metrics for one synthetic dataset."""
    real_texts = _extract_texts(real_rows, task_type)
    syn_texts = _extract_texts(syn_rows, task_type)

    print(f"    Embedding {syn_name}...", flush=True)
    real_emb = _get_embeddings(real_texts[:500], model=embedding_model)
    syn_emb = _get_embeddings(syn_texts[:500], model=embedding_model)

    nn_stats = _nearest_neighbor_distance_stats(real_emb, syn_emb)
    vendi = _vendi_score(syn_emb)
    wc = _word_count_stats(syn_texts)
    self_sim = self_similarity_jaccard(syn_rows, task_type)

    result = {
        "benchmark": bench,
        "dataset": syn_name,
        "count": len(syn_rows),
        "vendi_score": vendi,
        "mean_nn_distance": nn_stats["mean_min_distance"],
        "self_similarity": self_sim,
        "word_count_mean": wc["mean"],
    }

    if task_type == "classification":
        result["label_kl"] = label_kl(real_rows, syn_rows)

    return result


def main():
    from dotenv import load_dotenv
    load_dotenv(NO_RECIPE_DIR / ".env", override=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=None)
    args = parser.parse_args()

    bench_list = args.benchmarks or list(BENCHMARKS.keys())

    all_results = []

    for bench in bench_list:
        task_type = BENCHMARKS[bench]
        real_path = CACHE / bench / "train.jsonl"
        if not real_path.exists():
            print(f"  SKIP {bench}: no real data at {real_path}")
            continue

        real_rows = load_jsonl(real_path)[:1000]

        real_texts = _extract_texts(real_rows, task_type)
        real_wc = _word_count_stats(real_texts)
        real_self_sim = self_similarity_jaccard(real_rows, task_type)

        print(f"\n=== {bench} (real: {len(real_rows)} rows, {real_wc['mean']} avg words, self-sim={real_self_sim}) ===")

        gen_files = sorted([
            f for f in os.listdir(GEN_DIR)
            if f.startswith(bench + "_") and f.endswith(".jsonl")
        ])

        if not gen_files:
            print(f"  No generated files for {bench}")
            continue

        for fname in gen_files:
            syn_name = fname.replace(f"{bench}_", "").replace("_llama70b_n1000.jsonl", "")
            syn_rows = load_jsonl(GEN_DIR / fname)

            try:
                result = analyze_one(bench, task_type, real_rows, syn_rows, syn_name)
                all_results.append(result)

                kl_str = f"  kl={result['label_kl']}" if "label_kl" in result else ""
                print(
                    f"    {syn_name:40s}  vendi={result['vendi_score']:6.1f}  "
                    f"nn={result['mean_nn_distance']:.3f}  "
                    f"sim={result['self_similarity']:.2f}  "
                    f"len={result['word_count_mean']:5.1f}{kl_str}"
                )
            except Exception as e:
                print(f"    {syn_name}: ERROR - {e}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "all_metrics.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    print("\n=== SUMMARY TABLE (manual conditioning methods) ===")
    manual_methods = ["static", "specification_driven", "persona_based", "taxonomy_driven"]
    print(f"{'Benchmark':22s}  {'Method':25s}  {'Vendi':>6s}  {'MeanNN':>6s}  {'SelfSim':>7s}  {'Length':>6s}  {'KL':>6s}")
    print("-" * 85)
    for bench in bench_list:
        for method in manual_methods:
            matches = [r for r in all_results if r["benchmark"] == bench and r["dataset"] == method]
            if matches:
                r = matches[0]
                kl = f"{r['label_kl']:6.2f}" if "label_kl" in r else "   ---"
                print(
                    f"{bench:22s}  {method:25s}  {r['vendi_score']:6.1f}  "
                    f"{r['mean_nn_distance']:6.3f}  {r['self_similarity']:7.2f}  "
                    f"{r['word_count_mean']:6.1f}  {kl}"
                )


if __name__ == "__main__":
    main()
