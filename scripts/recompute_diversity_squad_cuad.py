#!/usr/bin/env python3
"""Recompute embedding-diversity metrics for squad_v2 and cuad.

The original pipeline runs produced all-zero diversity for these two
benchmarks (text extraction returned 0 texts, likely due to a transient
API or config issue).  This script:

1. Loads reference data from presets (sampled to 2000 rows).
2. Loads each generated training file from data/generated/.
3. Calls embedding_coverage_metrics (OpenAI text-embedding-3-small).
4. Patches every d3_metrics.json that contains that dataset.

Usage:
    python scripts/recompute_diversity_squad_cuad.py
"""

from __future__ import annotations

import glob
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

from rich.console import Console

from benchmark_runner.eval.distribution import embedding_coverage_metrics
from benchmark_runner.io.loaders import load_jsonl
from benchmark_runner.presets.loader import ensure_preset

console = Console()

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
GENERATED = Path(__file__).resolve().parent.parent / "data" / "generated"

BENCHMARKS = ["squad_v2", "cuad", "hellaswag", "conll2003"]
SEED = 42
REF_MAX = 2000
CAND_MAX = 2000


def _sample(rows: list[dict], max_n: int, seed: int) -> list[dict]:
    if len(rows) <= max_n:
        return rows
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), max_n))
    return [rows[i] for i in indices]


def _find_d3_files(benchmark: str) -> list[Path]:
    pattern = str(ARTIFACTS / "**" / benchmark / "**" / "d3_metrics.json")
    # Also catch patterns like */benchmark/d3_metrics.json (RAG dirs)
    pattern2 = str(ARTIFACTS / "**" / benchmark / "d3_metrics.json")
    found = set(glob.glob(pattern, recursive=True)) | set(glob.glob(pattern2, recursive=True))
    return sorted(Path(p) for p in found)


def main() -> None:
    results: dict[str, dict[str, dict]] = {}  # benchmark -> dataset_key -> diversity

    for benchmark in BENCHMARKS:
        console.print(f"\n[bold blue]{'='*60}[/bold blue]")
        console.print(f"[bold blue]  {benchmark}[/bold blue]")
        console.print(f"[bold blue]{'='*60}[/bold blue]")

        train_path, _ = ensure_preset(benchmark, seed=SEED)
        ref_rows = load_jsonl(train_path)
        ref_sampled = _sample(ref_rows, REF_MAX, SEED)
        console.print(f"  Reference: {len(ref_rows)} rows, sampled to {len(ref_sampled)}")

        gen_files = sorted(GENERATED.glob(f"{benchmark}_*_llama70b_n1000.jsonl"))
        console.print(f"  Generated files: {len(gen_files)}")

        # Also include RAG generated samples
        rag_files: list[tuple[str, Path]] = []
        for rag_method, key_prefix in [("Random", "static_random_wiki"),
                                        ("Semantic Wiki", "static_semantic_wiki"),
                                        ("Semantic HF", "static_hf_rag")]:
            p = ARTIFACTS / "additional" / "rag" / rag_method / benchmark / "generated_samples"
            if p.exists():
                for f in p.glob("*.jsonl"):
                    rag_files.append((f.stem, f))

        bench_results: dict[str, dict] = {}

        # Compute diversity for each generated file
        for offset, gen_file in enumerate(gen_files, start=1):
            method = gen_file.stem.replace(f"{benchmark}_", "")
            dataset_key = method  # e.g. "random_k8_llama70b_n1000" after stripping benchmark prefix
            # The dataset key in d3_metrics.json includes _llama70b_n1000
            dataset_key_full = f"{method}_llama70b_n1000" if not method.endswith("_llama70b_n1000") else method
            # But the file stem already has the method without benchmark prefix
            # File: squad_v2_random_k8_llama70b_n1000.jsonl -> stem: squad_v2_random_k8_llama70b_n1000
            # Method after strip: random_k8_llama70b_n1000
            # Dataset key in d3: random_k8_llama70b_n1000
            dataset_key_full = method

            console.print(f"\n  [{offset}/{len(gen_files)}] {dataset_key_full}")

            cand_rows = load_jsonl(gen_file)
            cand_sampled = _sample(cand_rows, CAND_MAX, SEED + offset)
            console.print(f"    Loaded {len(cand_rows)} rows, sampled to {len(cand_sampled)}")

            try:
                diversity = embedding_coverage_metrics(
                    dataset_a=ref_sampled,
                    dataset_b=cand_sampled,
                    task_type="generic",
                    label_a=f"{benchmark}:train",
                    label_b=dataset_key_full,
                    embedding_model="text-embedding-3-small",
                )
                console.print(
                    f"    [green]✓[/green] vendi={diversity['vendi_score']:.2f}, "
                    f"mean_nn={diversity['mean_min_distance']:.4f}"
                )
                bench_results[dataset_key_full] = diversity
            except Exception as exc:
                console.print(f"    [red]ERROR:[/red] {exc}")

        # Process RAG files
        for offset, (rag_stem, rag_file) in enumerate(rag_files, start=len(gen_files) + 1):
            dataset_key_full = rag_stem
            console.print(f"\n  [RAG] {dataset_key_full}")

            cand_rows = load_jsonl(rag_file)
            cand_sampled = _sample(cand_rows, CAND_MAX, SEED + offset)
            console.print(f"    Loaded {len(cand_rows)} rows, sampled to {len(cand_sampled)}")

            try:
                diversity = embedding_coverage_metrics(
                    dataset_a=ref_sampled,
                    dataset_b=cand_sampled,
                    task_type="generic",
                    label_a=f"{benchmark}:train",
                    label_b=dataset_key_full,
                    embedding_model="text-embedding-3-small",
                )
                console.print(
                    f"    [green]✓[/green] vendi={diversity['vendi_score']:.2f}, "
                    f"mean_nn={diversity['mean_min_distance']:.4f}"
                )
                bench_results[dataset_key_full] = diversity
            except Exception as exc:
                console.print(f"    [red]ERROR:[/red] {exc}")

        results[benchmark] = bench_results

        # Also compute reference diversity (real vs itself for consistency check)
        console.print(f"\n  [Reference self-diversity]")
        try:
            ref_div = embedding_coverage_metrics(
                dataset_a=ref_sampled,
                dataset_b=_sample(ref_rows, 1000, SEED),
                task_type="generic",
                label_a=f"{benchmark}:train",
                label_b="real_n1000",
                embedding_model="text-embedding-3-small",
            )
            console.print(
                f"    [green]✓[/green] real vendi={ref_div['vendi_score']:.2f}, "
                f"mean_nn={ref_div['mean_min_distance']:.4f}"
            )
            bench_results["real_n1000"] = ref_div
        except Exception as exc:
            console.print(f"    [red]ERROR:[/red] {exc}")

    # Save standalone results
    out_path = ARTIFACTS / "diversity_supplement.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\n[green]✓[/green] Saved results to {out_path}")

    # Patch d3_metrics.json files
    patched_count = 0
    for benchmark in BENCHMARKS:
        bench_results = results.get(benchmark, {})
        if not bench_results:
            continue

        d3_files = _find_d3_files(benchmark)
        console.print(f"\n  Patching {len(d3_files)} d3_metrics.json files for {benchmark}...")

        for d3_path in d3_files:
            with open(d3_path) as f:
                d3_data = json.load(f)

            changed = False
            for ds_key, ds_val in d3_data.get("datasets", {}).items():
                if ds_key in bench_results:
                    old_div = ds_val.get("diversity", {})
                    old_vendi = old_div.get("vendi_score", 0)
                    if old_vendi == 0 or old_vendi == 0.0:
                        ds_val["diversity"] = bench_results[ds_key]
                        changed = True

            if changed:
                with open(d3_path, "w") as f:
                    json.dump(d3_data, f, indent=2)
                patched_count += 1

    console.print(f"\n[green]✓[/green] Patched {patched_count} d3_metrics.json files")

    # Summary
    console.print(f"\n{'='*60}")
    for benchmark in BENCHMARKS:
        bench_results = results.get(benchmark, {})
        console.print(f"\n  {benchmark}: {len(bench_results)} datasets computed")
        for ds_key, div in sorted(bench_results.items()):
            vendi = div.get("vendi_score", 0)
            mean_nn = div.get("mean_min_distance", 0)
            console.print(f"    {ds_key:40s}  vendi={vendi:>8.2f}  mean_nn={mean_nn:.4f}")


if __name__ == "__main__":
    main()
