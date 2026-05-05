#!/usr/bin/env python3
"""Teacher model baseline: evaluate Llama 3.3-70B-Instruct directly
on all benchmarks without fine-tuning.

Provides an upper-bound reference for knowledge distillation experiments:
if the student trained on teacher-generated data can approach the teacher's
own performance, distillation is effective.

Usage:
    python experiments/baselines/teacher.py
    python experiments/baselines/teacher.py --benchmarks conll2003 gsm8k
    python experiments/baselines/teacher.py --model meta-llama/Llama-3.3-70B-Instruct
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from dotenv import load_dotenv

NO_RECIPE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(NO_RECIPE_DIR / ".env", override=True)

OUT_DIR = NO_RECIPE_DIR / "artifacts" / "teacher_baseline"

TEACHER_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

BENCHMARKS = [
    "banking77", "clinc150", "conll2003", "mnli", "squad_v2",
    "bfcl", "hellaswag", "xsum", "cuad", "spider", "gsm8k_cot_llama",
]


def run_one(bench: str, model: str) -> tuple[str, bool]:
    """Evaluate the teacher model on a single benchmark (zero-shot)."""
    cmd = [
        sys.executable, "-m", "benchmark_runner.cli", "run",
        "--benchmark", bench,
        "--model", model,
        "--eval-base",
        "--no-d3",
        "--no-bootstrap",
        "--out", str(OUT_DIR / bench),
    ]

    print(f"\n{'='*60}")
    print(f"  {bench}: evaluating teacher ({model.split('/')[-1]})")
    print(f"{'='*60}\n")

    result = subprocess.run(cmd, cwd=str(NO_RECIPE_DIR), env=os.environ)
    ok = result.returncode == 0
    status = "OK" if ok else f"FAILED (exit {result.returncode})"
    print(f"\n  {bench}: {status}")
    return bench, ok


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the teacher model (Llama 70B) on all benchmarks",
    )
    parser.add_argument(
        "--benchmarks", nargs="+", default=None,
        help=f"Run only these benchmarks (default: all {len(BENCHMARKS)})",
    )
    parser.add_argument(
        "--model", default=TEACHER_MODEL,
        help=f"Teacher model ID (default: {TEACHER_MODEL})",
    )
    parser.add_argument(
        "--parallel", type=int, default=3,
        help="Max parallel benchmark evaluations (default: 3)",
    )
    args = parser.parse_args()

    targets = args.benchmarks or BENCHMARKS
    unknown = set(targets) - set(BENCHMARKS)
    if unknown:
        parser.error(f"Unknown benchmarks: {unknown}. Choose from: {BENCHMARKS}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Teacher Baseline Evaluation")
    print(f"  Model: {args.model}")
    print(f"  Benchmarks: {', '.join(targets)}")
    print(f"{'='*60}")

    results = {}
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = {
            pool.submit(run_one, bench, args.model): bench
            for bench in targets
        }
        for future in as_completed(futures):
            bench, ok = future.result()
            results[bench] = ok

    print(f"\n{'='*60}")
    print(f"  Summary")
    print(f"{'='*60}")
    for bench in targets:
        ok = results.get(bench, False)
        icon = "+" if ok else "x"
        print(f"  {icon} {bench}")

    n_ok = sum(results.values())
    print(f"\n  {n_ok}/{len(results)} benchmarks completed successfully")
    print(f"  Results in: {OUT_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
