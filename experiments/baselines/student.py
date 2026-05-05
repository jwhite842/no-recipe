#!/usr/bin/env python3
"""Student model baseline: evaluate Llama 3.1-8B-Instruct (zero-shot)
on all benchmarks to get per-example predictions with logprobs.

Mirror of teacher.py but for the student model.

Usage:
    python experiments/baselines/student.py
    python experiments/baselines/student.py --benchmarks banking77 clinc150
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

OUT_DIR = NO_RECIPE_DIR / "artifacts" / "student_baseline"

BENCHMARKS = [
    "banking77", "clinc150", "conll2003", "mnli", "squad_v2",
    "bfcl", "hellaswag", "xsum", "cuad", "spider", "gsm8k_cot_llama",
]


def run_one(bench: str, model: str) -> tuple[str, bool]:
    """Evaluate the student model on a single benchmark (zero-shot)."""
    cmd = [
        sys.executable, "-m", "benchmark_runner.cli", "run",
        "--benchmark", bench,
        "--eval-base",
        "--no-d3",
        "--no-bootstrap",
        "--out", str(OUT_DIR / bench),
    ]

    print(f"\n{'='*60}")
    print(f"  {bench}: evaluating student (Llama-3.1-8B-Instruct)")
    print(f"{'='*60}\n")

    result = subprocess.run(cmd, cwd=str(NO_RECIPE_DIR), env=os.environ)
    ok = result.returncode == 0
    status = "OK" if ok else f"FAILED (exit {result.returncode})"
    print(f"\n  {bench}: {status}")
    return bench, ok


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the student model (Llama 8B) on all benchmarks",
    )
    parser.add_argument(
        "--benchmarks", nargs="+", default=None,
        help=f"Run only these benchmarks (default: all {len(BENCHMARKS)})",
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
    print(f"  Student Baseline Evaluation")
    print(f"  Model: meta-llama/Llama-3.1-8B-Instruct (preset default)")
    print(f"  Benchmarks: {', '.join(targets)}")
    print(f"{'='*60}")

    results = {}
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = {
            pool.submit(run_one, bench, ""): bench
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
