#!/usr/bin/env python3
"""Retrieval-augmented conditioning experiment (paper App. F, ``tab:full-conditioning``).

Three variants augment the random few-shot default with retrieved context:

  1. ``random_wikipedia``   – random Wikipedia paragraphs as context
  2. ``semantic_wikipedia`` – Cohere-embedded semantic Wikipedia retrieval
  3. ``semantic_hf``        – uniform sampling from a per-benchmark related
                              HuggingFace dataset

Each variant uses ``random_k8`` few-shot conditioning and prepends a
"Background context" block to the user prompt before the standard
conditioning instructions.

Usage:
  python experiments/conditioning/retrieval.py --size 1000
  python experiments/conditioning/retrieval.py --size 1000 --methods random_wikipedia
  python experiments/conditioning/retrieval.py --size 1000 --benchmarks gsm8k spider
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmark_runner.data.shuffle import load_real_training

from generate import (
    BENCHMARKS,
    BENCHMARK_LIST,
    NO_RECIPE_DIR,
    GEN_DIR,
    GenConfig,
    build_user_prompt,
    generate_dataset,
    load_labels,
    resolve_model,
)

from _wikipedia_context import build_wikipedia_contexts
from _cohere_context import build_semantic_wikipedia_contexts


OUT_DIR = NO_RECIPE_DIR / "artifacts" / "conditioning_retrieval"
MAX_PARALLEL = 5
RETRIEVAL_CONFIG = GenConfig(temperature=1.0)

ALL_METHOD_TAGS = ["random_wikipedia", "semantic_wikipedia", "semantic_hf"]


# Per-benchmark related HF datasets for the ``semantic_hf`` variant.
# We pick one dataset per benchmark in roughly the same domain.
_HF_RELATED_DATASETS: dict[str, str] = {
    "banking77":   "PolyAI/banking77",
    "clinc150":    "clinc/clinc_oos",
    "conll2003":   "wnut_17",
    "mnli":        "snli",
    "squad_v2":    "squad",
    "cuad":        "lex_glue",
    "gsm8k":       "openai/gsm8k",
    "spider":      "wikisql",
    "samsum":      "knkarthick/dialogsum",
    "bfcl":        "Salesforce/xlam-function-calling-60k",
    "hellaswag":   "ai2_arc",
}


def _build_hf_contexts(
    benchmark_name: str, count: int, seed: int, max_chars: int = 900,
) -> list[str]:
    """Sample ``count`` context strings uniformly from the related HF dataset."""
    if count <= 0:
        return []
    dataset_id = _HF_RELATED_DATASETS.get(benchmark_name)
    if dataset_id is None:
        return [""] * count

    from datasets import load_dataset
    ds = load_dataset(dataset_id, split="train", streaming=True)
    pool: list[str] = []
    for row in ds.take(2000):
        for key in ("text", "input", "question", "premise", "context", "instruction"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                pool.append(value.strip()[:max_chars])
                break
    if not pool:
        return [""] * count

    rng = random.Random(seed)
    return [
        "Background context from a related HuggingFace dataset. "
        "Make your example related to:\n"
        f"{pool[rng.randrange(len(pool))]}"
        for _ in range(count)
    ]


# ── Generation ───────────────────────────────────────────────────────────


async def _generate_with_retrieval(
    *,
    model_short: str,
    size: int,
    method_tag: str,
    contexts_for_bench,
):
    """Shared generation loop. ``contexts_for_bench(bench, size, seed)`` returns
    a list of context strings (one per sample)."""
    mc = resolve_model(model_short)
    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        labels = load_labels(bench) if spec["type"] == "classification" else None

        contexts = contexts_for_bench(bench, size)
        if len(contexts) < size:
            contexts = contexts + [""] * (size - len(contexts))

        def prompt_fn(
            idx,
            _bench=bench,
            _spec=spec,
            _labels=labels,
            _contexts=contexts,
        ):
            target = random.choice(_labels) if _labels else None
            usr_p = build_user_prompt(_bench, _spec, target_label=target)
            context = _contexts[idx % len(_contexts)] if _contexts else ""
            if context:
                usr_p = f"{context}\n\n{usr_p}"
            return _spec["role"], usr_p

        await generate_dataset(
            bench=bench,
            method_tag=method_tag,
            mc=mc,
            size=size,
            config=RETRIEVAL_CONFIG,
            prompt_fn=prompt_fn,
        )


async def generate_random_wikipedia(model_short: str, size: int):
    """Random Wikipedia paragraphs as context (paper row: Random (Wikipedia))."""
    await _generate_with_retrieval(
        model_short=model_short,
        size=size,
        method_tag="random_wikipedia",
        contexts_for_bench=lambda _bench, n: build_wikipedia_contexts(count=n, seed=42),
    )


async def generate_semantic_wikipedia(model_short: str, size: int):
    """Cohere-embedded semantic Wikipedia retrieval (paper row: Semantic (Wikipedia))."""
    if not os.environ.get("COHERE_API_KEY"):
        raise RuntimeError(
            "semantic_wikipedia requires COHERE_API_KEY for embedding-based retrieval. "
            "Install with `pip install -e .[retrieval]` and export your Cohere key."
        )

    def contexts_for(bench: str, n: int) -> list[str]:
        spec = BENCHMARKS[bench]
        description = spec.get("description") or spec.get("role") or bench
        return build_semantic_wikipedia_contexts(description=description, count=n)

    await _generate_with_retrieval(
        model_short=model_short,
        size=size,
        method_tag="semantic_wikipedia",
        contexts_for_bench=contexts_for,
    )


async def generate_semantic_hf(model_short: str, size: int):
    """Sample context from a related HuggingFace dataset (paper row: Semantic (Hugging Face))."""
    await _generate_with_retrieval(
        model_short=model_short,
        size=size,
        method_tag="semantic_hf",
        contexts_for_bench=lambda bench, n: _build_hf_contexts(bench, count=n, seed=42),
    )


_GENERATORS = {
    "random_wikipedia":   generate_random_wikipedia,
    "semantic_wikipedia": generate_semantic_wikipedia,
    "semantic_hf":        generate_semantic_hf,
}


# ── Train + eval orchestration (mirror step1/step2 pattern) ───────────────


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


def run_benchmarks(model: str, size: int, method_tags: list[str], backend: str = "local"):
    out = OUT_DIR / f"{model}_n{size}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n  Running {len(BENCHMARK_LIST)} benchmarks (max_workers={MAX_PARALLEL})...")
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        futures = {
            pool.submit(_run_one_benchmark, bench, model, size, out, method_tags, backend): bench
            for bench in BENCHMARK_LIST
        }
        for fut in as_completed(futures):
            fut.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--model", default="llama70b")
    parser.add_argument(
        "--methods", nargs="+", default=None, metavar="METHOD",
        choices=list(_GENERATORS),
        help="Which retrieval variants to run (default: all).",
    )
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument(
        "--backend", type=str, default="local",
        choices=["local", "tinker", "private_http"],
        help="Training backend",
    )
    args = parser.parse_args()

    methods = args.methods or list(_GENERATORS)
    print(f"Methods: {', '.join(methods)} | Model: {args.model} | Size: {args.size}")
    for tag in methods:
        print(f"\n=== Generating {tag} ===")
        asyncio.run(_GENERATORS[tag](args.model, args.size))

    if not args.skip_train:
        print(f"\n=== Train + eval ===")
        run_benchmarks(args.model, args.size, methods, backend=args.backend)


if __name__ == "__main__":
    main()
