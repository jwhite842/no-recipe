#!/usr/bin/env python3
"""Experiment 1: Individual data-processing method comparison.

Runs each filter method in isolation against the unfiltered baseline
across all benchmarks.  Uses few-shot random k=8 as the generation
strategy with inline filtering until target n samples are accepted.

Usage:
    python experiments/data_processing/run_individual.py --size 1000
    python experiments/data_processing/run_individual.py --size 1000 --model llama70b
    python experiments/data_processing/run_individual.py --size 1000 --methods exact_dedup minhash
    python experiments/data_processing/run_individual.py --size 1000 --skip-train
"""

import argparse
import asyncio
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark_runner.data.shuffle import load_real_training
from filters import create_filter
from generate import (
    BENCHMARKS,
    BENCHMARK_LIST,
    NO_RECIPE_DIR,
    GEN_DIR,
    GenConfig,
    load_example_pool,
    load_labels,
    make_client,
    resolve_model,
)
from pipeline import generate_filtered_dataset, make_fewshot_prompt_fn

OUT_DIR = NO_RECIPE_DIR / "artifacts" / "data_processing" / "individual"
MAX_PARALLEL = 5
K = 8
SEED = 42
GEN_CONFIG = GenConfig(temperature=1.0)

CHEAP_METHODS = ["no_filter", "exact_dedup", "minhash", "semdedup", "normalize"]
API_METHODS = [
    "llm_judge",
    "self_consistency",
    "cqf",
    "reward_model",
    "ifd_filter",
    "perplexity",
]
ALL_METHODS = CHEAP_METHODS + API_METHODS

_EMBED_FILTERS = {"semdedup", "self_consistency"}

_NOT_IMPLEMENTED = {"moore_lewis"}

# Methods that require a real pool (for training the classifier)
_POOL_FILTERS = {"cqf"}


def _make_filter(
    method: str,
    gen_client: AsyncOpenAI,
    gen_model: str,
    openai_client: AsyncOpenAI,
    real_pool: list[dict] | None = None,
    inference_client: AsyncOpenAI | None = None,
):
    """Build a filter using the generation model for scoring and OpenAI for embeddings."""
    kw: dict = {}
    if method == "perplexity":
        if inference_client is not None:
            kw["client"] = inference_client
        kw["model"] = gen_model
    elif method == "semdedup":
        kw["client"] = openai_client
    elif method in API_METHODS:
        kw["client"] = gen_client
        kw["model"] = gen_model
    if method == "self_consistency":
        kw["embed_client"] = openai_client
    if method == "cqf":
        if real_pool is None:
            raise RuntimeError("CQFFilter requires real_pool from load_example_pool()")
        kw["real_pool"] = real_pool
    return create_filter(method, **kw)


# ── Phase 1: generation ─────────────────────────────────────────────────


async def generate_all(model_short: str, size: int, methods: list[str]):
    mc = resolve_model(model_short)
    gen_client = make_client(mc)
    openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
    inference_client = AsyncOpenAI(
        api_key=os.getenv("FIREWORKS_API_KEY", ""),
        base_url="https://api.fireworks.ai/inference/v1",
    ) if "perplexity" in methods else None

    random.seed(SEED)
    np.random.seed(SEED)

    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        pool = load_example_pool(bench)
        labels = load_labels(bench) if spec["type"] == "classification" else None

        for method in methods:
            tag = f"dp_{method}"
            real_pool = pool if method in _POOL_FILTERS else None
            filt = _make_filter(
                method, gen_client, mc.model, openai_client,
                real_pool=real_pool, inference_client=inference_client,
            )
            prompt_fn = make_fewshot_prompt_fn(
                bench, spec, pool, labels=labels, k=K,
            )
            await generate_filtered_dataset(
                bench=bench,
                method_tag=tag,
                mc=mc,
                target_size=size,
                filters=[filt],
                config=GEN_CONFIG,
                prompt_fn=prompt_fn,
            )


# ── Phase 2: benchmark evaluation ───────────────────────────────────────


def _run_one_benchmark(
    bench: str, model: str, size: int, out: Path, method_tags: list[str],
) -> tuple[str, bool]:
    real_train = load_real_training(bench, size)
    train_args = ["--train", f"real_n{size}={real_train}"]

    any_found = False
    for tag in method_tags:
        gen_file = GEN_DIR / f"{bench}_{tag}_{model}_n{size}.jsonl"
        if gen_file.exists():
            train_args += ["--train", f"{tag}_{model}_n{size}={gen_file}"]
            any_found = True
        else:
            print(f"  {bench}: WARN — {gen_file.name} missing, skip {tag}")

    if not any_found:
        return bench, False

    cmd = [
        "benchmark-runner", "run",
        "--benchmark", bench,
        *train_args,
        "--out", str(out / bench),
            "--backend", backend,
    ]
    result = subprocess.run(cmd, cwd=str(NO_RECIPE_DIR))
    ok = result.returncode == 0
    print(f"  {bench} {'OK' if ok else f'FAILED ({result.returncode})'}")
    return bench, ok


def run_benchmarks(model: str, size: int, methods: list[str], backend: str = "local"):
    out = OUT_DIR / f"{model}_n{size}"
    out.mkdir(parents=True, exist_ok=True)
    tags = [f"dp_{m}" for m in methods]

    print(f"\n  Running {len(BENCHMARK_LIST)} benchmarks (workers={MAX_PARALLEL})...")
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        futures = {
            pool.submit(_run_one_benchmark, b, model, size, out, tags): b
            for b in BENCHMARK_LIST
        }
        for f in as_completed(futures):
            b, ok = f.result()
            if not ok:
                print(f"  {b} — incomplete")


# ── CLI ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Data processing: individual method comparison",
    )
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--model", type=str, default="llama70b")
    parser.add_argument(
        "--methods", nargs="+", default=None,
        help=f"Methods to run (default: all). Choices: {ALL_METHODS}",
    )
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument(
        "--benchmarks", nargs="+", default=None, metavar="BENCH",
        help="Run only these benchmarks (default: all)",
    )
    parser.add_argument(
        "--backend", type=str, default="local",
        choices=["local", "tinker", "private_http"],
        help="Training backend",
    )
    args = parser.parse_args()

    if args.benchmarks:
        unknown = set(args.benchmarks) - set(BENCHMARK_LIST)
        if unknown:
            parser.error(f"Unknown benchmarks: {unknown}. Choose from: {BENCHMARK_LIST}")
        BENCHMARK_LIST[:] = args.benchmarks

    methods = args.methods or list(ALL_METHODS)
    not_impl = set(methods) & _NOT_IMPLEMENTED
    if not_impl:
        parser.error(
            f"Methods not yet implemented (require local model access): "
            f"{sorted(not_impl)}"
        )
    unknown = set(methods) - set(ALL_METHODS)
    if unknown:
        parser.error(
            f"Unknown methods: {unknown}. "
            f"Valid choices: {ALL_METHODS}"
        )

    print(f"\n{'='*60}")
    print(f"  Data Processing: Individual Method Comparison")
    print(f"  Size: {args.size} | Model: {args.model}")
    print(f"  Methods: {', '.join(methods)}")
    print(f"  Variants: {len(methods)} x {len(BENCHMARK_LIST)} benchmarks")
    print(f"{'='*60}")

    print(f"\n--- Phase 1: Generate filtered data ---")
    asyncio.run(generate_all(args.model, args.size, methods))

    if not args.skip_train:
        print(f"\n--- Phase 2: Train & evaluate ---")
        run_benchmarks(args.model, args.size, methods, backend=args.backend)
    else:
        print(f"\n--- Phase 2: SKIPPED (--skip-train) ---")

    print(f"\n{'='*60}")
    print(f"  Complete. Artifacts: {OUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
