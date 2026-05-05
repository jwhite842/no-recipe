#!/usr/bin/env python3
"""Compute the diagnostic signature metrics for the survey paper.

Computes two metrics from real training data (no synthetic data needed):
  1. Real Vendi score: embedding-space diversity of the real training set.
  2. |D|/n (boundary-pair density): fraction of k-NN pairs in real data
     that are input-near but output-distinct (Equation 9 in the paper).
     - Classification: output-distinct = different label
     - Generation: output-distinct = output cosine ≤ τ_out

Usage:
    python scripts/compute_diagnostic_signature.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark_runner.eval.distribution import (
    _extract_texts,
    _get_embeddings,
    _vendi_score,
)

NO_RECIPE_DIR = Path(__file__).resolve().parent.parent
CACHE = Path.home() / ".cache/benchmark-runner/presets"
EMBEDDING_MODEL = "text-embedding-3-small"
SAMPLE_N = 500

BENCHMARKS = {
    "banking77":       {"task_type": "classification", "label_field": "label",     "boundary_mode": "label"},
    "clinc150":        {"task_type": "classification", "label_field": "label",     "boundary_mode": "label"},
    "conll2003":       {"task_type": "ner",            "label_field": None,        "boundary_mode": "none"},
    "mnli":            {"task_type": "classification", "label_field": "label",     "boundary_mode": "label"},
    "squad_v2":        {"task_type": "instruction",    "label_field": None,        "boundary_mode": "output_sim"},
    "bfcl":            {"task_type": "instruction",    "label_field": None,        "boundary_mode": "output_sim"},
    "hellaswag":       {"task_type": "instruction",    "label_field": None,        "boundary_mode": "msg_label"},
    "xsum":            {"task_type": "instruction",    "label_field": None,        "boundary_mode": "output_sim"},
    "cuad":            {"task_type": "instruction",    "label_field": None,        "boundary_mode": "output_sim"},
    "spider":          {"task_type": "instruction",    "label_field": None,        "boundary_mode": "output_sim"},
    "gsm8k_cot_llama": {"task_type": "instruction",    "label_field": None,        "boundary_mode": "output_sim"},
}

DISPLAY_NAMES = {
    "banking77": "Banking77",
    "clinc150": "CLINC150",
    "conll2003": "CoNLL",
    "mnli": "MNLI",
    "squad_v2": "SQuAD",
    "bfcl": "BFCL",
    "hellaswag": "HellaSwag",
    "xsum": "XSum",
    "cuad": "CUAD",
    "spider": "Spider",
    "gsm8k_cot_llama": "GSM8K",
}


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def _extract_inputs_outputs(rows: list[dict]) -> tuple[list[str], list[str]]:
    """Extract user (input) and assistant (output) texts from messages format."""
    inputs, outputs = [], []
    for r in rows:
        msgs = r.get("messages", [])
        user_parts = [m["content"] for m in msgs if m["role"] == "user"]
        asst_parts = [m["content"] for m in msgs if m["role"] == "assistant"]
        if user_parts and asst_parts:
            inputs.append(user_parts[0][:30000])
            outputs.append(asst_parts[0][:30000])
    return inputs, outputs


def _extract_msg_labels(rows: list[dict]) -> list[str]:
    """Extract assistant content as a label (for HellaSwag-style MC tasks)."""
    labels = []
    for r in rows:
        msgs = r.get("messages", [])
        asst = [m["content"] for m in msgs if m["role"] == "assistant"]
        labels.append(asst[0].strip() if asst else "")
    return labels


def boundary_pair_density_label(
    embeddings: np.ndarray,
    labels: list[str],
    k: int = 10,
    q_in: float = 0.10,
) -> dict:
    """Compute |D|/n for classification: input-near, different-label pairs."""
    n = len(embeddings)
    if n < 2:
        return {"d_over_n": 0.0, "d_count": 0, "n": n, "k": k, "mode": "label"}

    norms = np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12, None)
    normed = embeddings / norms
    sim = normed @ normed.T

    triu_indices = np.triu_indices(n, k=1)
    all_pairwise_sims = sim[triu_indices]
    tau_in = float(np.percentile(all_pairwise_sims, 100 * (1 - q_in)))

    np.fill_diagonal(sim, -1.0)
    knn_indices = np.argsort(-sim, axis=1)[:, :k]

    d_count = 0
    total_near_pairs = 0

    for i in range(n):
        for j_idx in range(k):
            j = knn_indices[i, j_idx]
            if sim[i, j] >= tau_in:
                total_near_pairs += 1
                if labels[i] != labels[j]:
                    d_count += 1

    return {
        "d_over_n": round(d_count / n, 4) if n > 0 else 0.0,
        "d_count": d_count,
        "total_near_pairs": total_near_pairs,
        "confusion_rate": round(d_count / total_near_pairs, 4) if total_near_pairs > 0 else 0.0,
        "tau_in": round(tau_in, 4),
        "n": n,
        "k": k,
        "mode": "label",
    }


def boundary_pair_density_output_sim(
    input_embeddings: np.ndarray,
    output_embeddings: np.ndarray,
    k: int = 10,
    q_in: float = 0.10,
    q_out: float = 0.20,
) -> dict:
    """Compute |D|/n for generation: input-near, output-dissimilar pairs (Eq. 9)."""
    n = len(input_embeddings)
    if n < 2:
        return {"d_over_n": 0.0, "d_count": 0, "n": n, "k": k, "mode": "output_sim"}

    in_norms = np.clip(np.linalg.norm(input_embeddings, axis=1, keepdims=True), 1e-12, None)
    in_normed = input_embeddings / in_norms
    in_sim = in_normed @ in_normed.T

    out_norms = np.clip(np.linalg.norm(output_embeddings, axis=1, keepdims=True), 1e-12, None)
    out_normed = output_embeddings / out_norms
    out_sim = out_normed @ out_normed.T

    triu = np.triu_indices(n, k=1)
    tau_in = float(np.percentile(in_sim[triu], 100 * (1 - q_in)))
    tau_out = float(np.percentile(out_sim[triu], 100 * q_out))

    np.fill_diagonal(in_sim, -1.0)
    knn_indices = np.argsort(-in_sim, axis=1)[:, :k]

    d_count = 0
    total_near_pairs = 0

    for i in range(n):
        for j_idx in range(k):
            j = knn_indices[i, j_idx]
            if in_sim[i, j] >= tau_in:
                total_near_pairs += 1
                if out_sim[i, j] <= tau_out:
                    d_count += 1

    return {
        "d_over_n": round(d_count / n, 4) if n > 0 else 0.0,
        "d_count": d_count,
        "total_near_pairs": total_near_pairs,
        "confusion_rate": round(d_count / total_near_pairs, 4) if total_near_pairs > 0 else 0.0,
        "tau_in": round(tau_in, 4),
        "tau_out": round(tau_out, 4),
        "n": n,
        "k": k,
        "mode": "output_sim",
    }


def main():
    from dotenv import load_dotenv
    load_dotenv(NO_RECIPE_DIR / ".env", override=True)

    import random
    rng = random.Random(42)

    results = []

    for bench, cfg in BENCHMARKS.items():
        real_path = CACHE / bench / "train.jsonl"
        if not real_path.exists():
            print(f"SKIP {bench}: no data at {real_path}")
            continue

        rows = load_jsonl(real_path)
        if len(rows) > SAMPLE_N:
            rows = rng.sample(rows, SAMPLE_N)

        print(f"\n{'='*60}")
        print(f"{DISPLAY_NAMES[bench]} ({bench}): {len(rows)} rows sampled")
        print(f"{'='*60}")

        texts = _extract_texts(rows, cfg["task_type"])
        if not texts:
            print(f"  No texts extracted, skipping")
            continue

        print(f"  Computing input embeddings ({EMBEDDING_MODEL})...", flush=True)
        input_emb = _get_embeddings(texts, model=EMBEDDING_MODEL)

        vendi = _vendi_score(input_emb)
        print(f"  Real Vendi score: {vendi:.1f}")

        entry = {
            "benchmark": bench,
            "display_name": DISPLAY_NAMES[bench],
            "n_samples": len(rows),
            "real_vendi": vendi,
        }

        bmode = cfg["boundary_mode"]

        if bmode == "label":
            labels = [r.get(cfg["label_field"], "") for r in rows]
            unique_labels = len(set(labels))
            print(f"  Computing |D|/n [label mode] across {unique_labels} classes...", flush=True)
            bp = boundary_pair_density_label(input_emb, labels)
            entry.update(bp)
            print(f"  |D|/n = {bp['d_over_n']:.4f}  (tau_in={bp['tau_in']:.4f}, "
                  f"confusion_rate={bp['confusion_rate']:.4f})")

        elif bmode == "msg_label":
            labels = _extract_msg_labels(rows)
            unique_labels = len(set(labels))
            print(f"  Computing |D|/n [msg_label mode] across {unique_labels} choices...", flush=True)
            bp = boundary_pair_density_label(input_emb, labels)
            entry.update(bp)
            print(f"  |D|/n = {bp['d_over_n']:.4f}  (tau_in={bp['tau_in']:.4f}, "
                  f"confusion_rate={bp['confusion_rate']:.4f})")

        elif bmode == "output_sim":
            inputs, outputs = _extract_inputs_outputs(rows)
            if not outputs:
                print(f"  No outputs extracted, skipping boundary computation")
                entry["d_over_n"] = "N/A"
            else:
                print(f"  Computing output embeddings...", flush=True)
                output_emb = _get_embeddings(outputs, model=EMBEDDING_MODEL)
                print(f"  Computing |D|/n [output_sim mode]...", flush=True)
                bp = boundary_pair_density_output_sim(input_emb, output_emb)
                entry.update(bp)
                print(f"  |D|/n = {bp['d_over_n']:.4f}  (tau_in={bp['tau_in']:.4f}, "
                      f"tau_out={bp['tau_out']:.4f}, confusion_rate={bp['confusion_rate']:.4f})")

        elif bmode == "none":
            entry["d_over_n"] = "N/A"
            entry["mode"] = "none"
            print(f"  |D|/n: N/A (span-level annotation; requires entity-level analysis)")

        results.append(entry)

    print(f"\n\n{'='*70}")
    print("DIAGNOSTIC SIGNATURE TABLE")
    print(f"{'='*70}")
    print(f"{'Benchmark':12s}  {'Real Vendi':>12s}  {'|D|/n':>10s}  {'Conf.Rate':>10s}  {'Mode':>12s}")
    print("-" * 65)
    for r in results:
        d_str = f"{r['d_over_n']:.4f}" if isinstance(r["d_over_n"], float) else r["d_over_n"]
        cr_str = f"{r.get('confusion_rate', 0):.2%}" if isinstance(r.get("d_over_n"), float) else "---"
        mode = r.get("mode", "---")
        print(f"{r['display_name']:12s}  {r['real_vendi']:12.1f}  {d_str:>10s}  {cr_str:>10s}  {mode:>12s}")

    out_dir = NO_RECIPE_DIR / "artifacts" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diagnostic_signature.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
