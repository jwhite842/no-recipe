#!/usr/bin/env python3
"""Example-based conditioning experiment — compare few-shot example selection
strategies at k=4 and k=8.

All methods draw from a shared pool of 100 training examples (deterministic
seed) so that results are comparable across strategies.  Examples are
re-sampled on every generation call so that the selection strategy itself
contributes to output diversity (alongside decoding temperature).

Methods:
  1. random                – uniform random sampling (baseline anchor)
  2. taxonomical           – label-proportional stratified sampling (classification only)
  3. embedding             – farthest-point sampling in Euclidean embedding space
  4. difficulty_hard       – weighted sampling biased toward high model surprisal (hard-example mining)
  5. difficulty_easy       – weighted sampling biased toward low model surprisal (curriculum-style)
  6. difficulty_stratified – equal sampling across difficulty terciles (balanced coverage)
  7. uncertainty           – score-weighted sampling favoring uncertain examples (NOT IMPLEMENTED)
  8. adversarial           – score-weighted sampling favoring model failures (NOT IMPLEMENTED)

Usage:
  python experiments/conditioning/few_shot.py --size 1000
  python experiments/conditioning/few_shot.py --size 1000 --model gpt41mini
  python experiments/conditioning/few_shot.py --size 1000 --run-uncertainty --run-adversarial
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

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmark_runner.data.shuffle import load_real_training

from generate import (
    BENCHMARKS,
    BENCHMARK_LIST,
    NO_RECIPE_DIR,
    GEN_DIR,
    GenConfig,
    PROVIDER_BASE_URLS,
    build_user_prompt,
    format_demo,
    generate_dataset,
    load_example_pool,
    load_labels,
    resolve_model,
)
from samplers import (
    SAMPLERS,
    compute_adversarial_scores,
    compute_difficulty_scores,
    compute_embeddings,
    compute_ifd_scores,
    compute_uncertainty_scores,
)

OUT_DIR = NO_RECIPE_DIR / "artifacts" / "conditioning_examples"
MAX_PARALLEL = 5
K_VALUES = [8]
SELECTION_SEED = 42
GEN_CONFIG = GenConfig(temperature=1.0)

MAX_CONTEXT_TOKENS = 131_071
CHARS_PER_TOKEN_EST = 4
RESPONSE_BUDGET_TOKENS = 4_096
PROMPT_OVERHEAD_TOKENS = 2_000

CHEAP_METHODS = ["random", "taxonomical", "embedding", "difficulty_hard", "difficulty_easy", "difficulty_stratified", "ifd"]
EXPENSIVE_METHODS = ["uncertainty", "adversarial"]
HEAVY_BENCHMARKS = {"cuad", "bfcl"}


# ── Pre-computation ──────────────────────────────────────────────────────

async def precompute(
    model_short: str,
    skip_uncertainty: bool,
    skip_adversarial: bool,
    skip_ifd: bool = True,
):
    """Pre-compute embeddings and model-based scores for all benchmarks."""
    print("\n--- Pre-computing cached artifacts ---")

    mc = resolve_model(model_short)

    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        pool = load_example_pool(bench)

        print(f"\n  [{bench}] Pool: {len(pool)} examples")
        print(f"  [{bench}] Embeddings...")
        await compute_embeddings(pool, spec, bench)

        print(f"  [{bench}] Difficulty scores...")
        await compute_difficulty_scores(
            pool, bench, spec,
            model=mc.model,
            api_key=mc.api_key,
            base_url=PROVIDER_BASE_URLS.get(mc.provider),
        )

        if not skip_ifd:
            print(f"  [{bench}] IFD scores...")
            await compute_ifd_scores(
                pool, bench, spec,
                model=mc.model,
                api_key=mc.api_key,
                base_url=PROVIDER_BASE_URLS.get(mc.provider),
            )

        if not skip_uncertainty:
            print(f"  [{bench}] Uncertainty scores...")
            await compute_uncertainty_scores(
                pool, bench, spec,
                model=mc.model,
                api_key=mc.api_key,
                base_url=PROVIDER_BASE_URLS.get(mc.provider),
            )

        if not skip_adversarial:
            print(f"  [{bench}] Adversarial scores...")
            await compute_adversarial_scores(
                pool, bench, spec,
                model=mc.model,
                api_key=mc.api_key,
                base_url=PROVIDER_BASE_URLS.get(mc.provider),
            )


# ── Generation ───────────────────────────────────────────────────────────

async def generate_all(
    model_short: str,
    size: int,
    methods_to_run: list[str],
    skip_benchmarks: set[str] | None = None,
):
    """Generate data for every (method, k) combination.

    Examples are re-sampled from the pool on every generation call via
    the strategy's sampler, so both the selection logic and decoding
    temperature contribute to output diversity.
    """
    mc = resolve_model(model_short)

    random.seed(SELECTION_SEED)
    np.random.seed(SELECTION_SEED)

    for bench in BENCHMARK_LIST:
        if skip_benchmarks and bench in skip_benchmarks:
            print(f"\n  [{bench}] SKIPPED (--skip-benchmarks)")
            continue
        spec = BENCHMARKS[bench]
        pool = load_example_pool(bench)
        labels = load_labels(bench) if spec["type"] == "classification" else None

        for method in methods_to_run:
            if method == "taxonomical" and spec["type"] != "classification":
                print(f"\n  [{bench}] Skipping taxonomical (not a classification benchmark)")
                continue

            sampler_fn = SAMPLERS[method]

            for k in K_VALUES:
                tag = f"{method}_k{k}"
                print(f"\n  [{bench}:{tag}] Sampling {k} from pool of {len(pool)} per call...")

                def prompt_fn(
                    _idx,
                    _bench=bench,
                    _spec=spec,
                    _labels=labels,
                    _pool=pool,
                    _sampler_fn=sampler_fn,
                    _k=k,
                ):
                    examples = _sampler_fn(
                        _pool, _k, bench=_bench, spec=_spec,
                    )
                    demos = [format_demo(_bench, _spec, ex) for ex in examples]

                    available_tokens = (
                        MAX_CONTEXT_TOKENS - RESPONSE_BUDGET_TOKENS - PROMPT_OVERHEAD_TOKENS
                    )
                    max_demo_chars = (available_tokens * CHARS_PER_TOKEN_EST) // len(demos)
                    demos = [
                        d[:max_demo_chars] + "..." if len(d) > max_demo_chars else d
                        for d in demos
                    ]

                    ex_block = "\n\nBelow are example outputs for reference.\n<examples>\n"
                    for di, d in enumerate(demos, 1):
                        ex_block += f"<example{di}>{d}</example{di}>\n"
                    ex_block += "</examples>"
                    target = random.choice(_labels) if _labels else None
                    usr_p = build_user_prompt(
                        _bench, _spec, target_label=target, examples_block=ex_block,
                    )
                    return _spec["role"], usr_p

                heavy = bench in HEAVY_BENCHMARKS
                await generate_dataset(
                    bench=bench,
                    method_tag=tag,
                    mc=mc,
                    size=size,
                    config=GEN_CONFIG,
                    prompt_fn=prompt_fn,
                    max_concurrency=5 if heavy else None,
                    request_delay=1.0 if heavy else 0.0,
                )


# ── Benchmark evaluation ────────────────────────────────────────────────

def _build_method_tags(methods: list[str]) -> list[str]:
    return [f"{m}_k{k}" for m in methods for k in K_VALUES]


def _run_one_benchmark(
    bench: str,
    model: str,
    size: int,
    out: Path,
    method_tags: list[str],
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
            print(f"  {bench}: WARN — {gen_file.name} not found, skipping {tag}")

    if not any_found:
        print(f"  SKIP — no generated data found for {bench}")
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
    print(f"  {bench} {'OK' if ok else f'FAILED (exit code {result.returncode})'}")
    return bench, ok


def run_benchmarks(
    model: str,
    size: int,
    methods: list[str],
    backend: str = "local",
):
    out = OUT_DIR / f"{model}_n{size}"
    out.mkdir(parents=True, exist_ok=True)
    method_tags = _build_method_tags(methods)

    print(f"\n  Running {len(BENCHMARK_LIST)} benchmarks (max_workers={MAX_PARALLEL})...")
    print(f"  Method variants: {len(method_tags)}")
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        futures = {
            pool.submit(
                _run_one_benchmark, bench, model, size, out, method_tags,
            ): bench
            for bench in BENCHMARK_LIST
        }
        for future in as_completed(futures):
            bench, ok = future.result()
            if not ok:
                print(f"  {bench} — did not complete successfully")


# ── CLI ──────────────────────────────────────────────────────────────────

def main():
    all_methods = list(CHEAP_METHODS) + EXPENSIVE_METHODS
    parser = argparse.ArgumentParser(
        description="Example-based conditioning experiment",
    )
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--model", type=str, default="llama70b")
    parser.add_argument(
        "--methods", nargs="+", default=None, metavar="METHOD",
        help=f"Methods to run (default: all cheap). Choices: {', '.join(all_methods)}",
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Skip Phase 3 (benchmark training/evaluation)",
    )
    parser.add_argument(
        "--skip-benchmarks", nargs="+", default=None, metavar="BENCH",
        help="Benchmarks to skip during generation (e.g. cuad bfcl)",
    )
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
        from generate import BENCHMARK_LIST as _all
        unknown = set(args.benchmarks) - set(_all)
        if unknown:
            parser.error(f"Unknown benchmarks: {unknown}. Choose from: {_all}")
        BENCHMARK_LIST[:] = args.benchmarks

    if args.methods:
        unknown = set(args.methods) - set(all_methods)
        if unknown:
            parser.error(f"Unknown methods: {unknown}. Choose from: {all_methods}")
        methods_to_run = args.methods
    else:
        methods_to_run = list(CHEAP_METHODS)

    needs_embeddings = any(m in methods_to_run for m in ["embedding"])
    needs_difficulty = any(m.startswith("difficulty") for m in methods_to_run)
    needs_uncertainty = "uncertainty" in methods_to_run
    needs_adversarial = "adversarial" in methods_to_run
    needs_ifd = "ifd" in methods_to_run

    tags = [f"{m}_k{k}" for m in methods_to_run for k in K_VALUES]

    print(f"\n{'='*60}")
    print(f"  Example-Based Conditioning Experiment")
    print(f"  Size: {args.size} | Model: {args.model}")
    print(f"  K values: {K_VALUES}")
    print(f"  Methods: {', '.join(methods_to_run)}")
    print(f"  Total variants: {len(tags)}")
    print(f"{'='*60}")

    print(f"\n--- Phase 1: Pre-compute embeddings and scores ---")
    asyncio.run(precompute(
        args.model,
        skip_uncertainty=not needs_uncertainty,
        skip_adversarial=not needs_adversarial,
        skip_ifd=not needs_ifd,
    ))

    print(f"\n--- Phase 2: Generate conditioned data ---")
    skip_set = set(args.skip_benchmarks) if args.skip_benchmarks else None
    asyncio.run(generate_all(args.model, args.size, methods_to_run, skip_benchmarks=skip_set))

    if not args.skip_train:
        print(f"\n--- Phase 3: Evaluate all variants ---")
        run_benchmarks(args.model, args.size, methods_to_run, backend=args.backend)
    else:
        print(f"\n--- Phase 3: SKIPPED (--skip-train) ---")

    print(f"\n{'='*60}")
    print(f"  Example-based conditioning complete. Results in: {OUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
