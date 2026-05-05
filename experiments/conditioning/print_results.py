#!/usr/bin/env python3
"""Print results tables for conditioning experiments (steps 1 & 2).

Usage:
  python experiments/conditioning/print_results.py
  python experiments/conditioning/print_results.py --latex
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

NO_RECIPE_DIR = Path(__file__).resolve().parent.parent.parent
ARTIFACTS = NO_RECIPE_DIR / "artifacts"

STEP1_DIR = ARTIFACTS / "conditioning_manual"
STEP2_DIR = ARTIFACTS / "conditioning_examples"

BENCHMARK_LIST = [
    "conll2003", "clinc150", "banking77", "mnli", "squad_v2",
    "cuad", "gsm8k", "spider", "samsum", "bfcl",
]

BENCH_TYPE = {
    "conll2003": "NER", "clinc150": "CLF", "banking77": "CLF",
    "mnli": "CLF", "squad_v2": "EXT", "cuad": "EXT",
    "gsm8k": "GEN", "spider": "GEN", "samsum": "GEN", "bfcl": "FC",
}


def _compute_accuracy(predictions: list[dict]) -> float | None:
    """Case-insensitive exact-match accuracy (for classification tasks)."""
    if not predictions:
        return None
    correct = sum(
        1 for p in predictions
        if str(p.get("expected_response", "")).strip().lower()
        == str(p.get("generated_response", "")).strip().lower()
    )
    return correct / len(predictions)


def _compute_gsm8k_accuracy(predictions: list[dict]) -> float | None:
    """Extract the number after #### and compare (standard GSM8K eval)."""
    import re
    if not predictions:
        return None
    correct = 0
    for p in predictions:
        gen = str(p.get("generated_response", ""))
        exp = str(p.get("expected_response", ""))
        m_gen = re.search(r"####\s*(.+?)$", gen.strip(), re.MULTILINE)
        m_exp = re.search(r"####\s*(.+?)$", exp.strip(), re.MULTILINE)
        if m_gen and m_exp and m_gen.group(1).strip() == m_exp.group(1).strip():
            correct += 1
    return correct / len(predictions)


def _compute_bfcl_accuracy(predictions: list[dict]) -> float | None:
    """JSON-normalised function-call comparison for BFCL."""
    if not predictions:
        return None
    correct = 0
    for p in predictions:
        gen = str(p.get("generated_response", "")).strip()
        exp = str(p.get("expected_response", "")).strip()
        if gen.lower() == exp.lower():
            correct += 1
            continue
        try:
            if json.dumps(json.loads(gen), sort_keys=True) == json.dumps(json.loads(exp), sort_keys=True):
                correct += 1
        except (json.JSONDecodeError, TypeError):
            pass
    return correct / len(predictions)


def _extract_score(data: dict, bench: str = "") -> tuple[float | None, str]:
    """Return (score, metric_name) from an eval_response.

    Uses benchmark-appropriate metrics:
      CLF/NER  → exact-match accuracy
      GSM8K    → #### answer extraction accuracy
      BFCL     → JSON-normalised accuracy
      EXT/GEN  → ROUGE-L (from benchmark-runner)
    """
    btype = BENCH_TYPE.get(bench, "")

    if btype in ("CLF", "NER"):
        acc = data.get("accuracy")
        if acc is None and data.get("predictions"):
            acc = _compute_accuracy(data["predictions"])
        if acc is not None:
            return acc, "acc"

    if bench == "gsm8k" and data.get("predictions"):
        acc = _compute_gsm8k_accuracy(data["predictions"])
        if acc is not None:
            return acc, "acc"

    if bench == "bfcl" and data.get("predictions"):
        acc = _compute_bfcl_accuracy(data["predictions"])
        if acc is not None:
            return acc, "acc"

    rouge = data.get("rouge_l_score")
    if rouge is not None:
        return rouge, "rouge_l"

    bleu = data.get("bleu_score")
    if bleu is not None:
        return bleu, "bleu"

    f1 = data.get("f1_score")
    if f1 is not None:
        return f1, "f1"

    return None, "?"


def _clean_method(name: str, model: str = "llama70b", size: str = "n1000") -> str:
    """Strip model/size suffixes from method tag."""
    name = name.replace("_eval_response.json", "")
    name = name.replace(f"_{model}_{size}", "")
    if name == f"real_{size}":
        return "real"
    return name


def load_results(results_dir: Path, model: str = "llama70b", size: int = 1000) -> dict:
    """Load eval results from a step directory.

    Returns {benchmark: {method: (score, metric)}}.
    """
    run_dir = results_dir / f"{model}_n{size}"
    if not run_dir.exists():
        return {}

    results = {}
    size_tag = f"n{size}"

    for bench in BENCHMARK_LIST:
        bench_dir = run_dir / bench
        if not bench_dir.exists():
            continue

        eval_files = glob.glob(
            str(bench_dir / "**/server_eval/*_eval_response.json"),
            recursive=True,
        )
        if not eval_files:
            continue

        results[bench] = {}
        for ef in eval_files:
            method = _clean_method(os.path.basename(ef), model, size_tag)
            with open(ef) as fh:
                data = json.load(fh)
            if data.get("status") != "complete":
                continue
            score, metric = _extract_score(data, bench=bench)
            if score is not None:
                results[bench][method] = (score, metric)

    return results


def merge_results(*result_dicts: dict) -> dict:
    merged = {}
    for rd in result_dicts:
        for bench, methods in rd.items():
            if bench not in merged:
                merged[bench] = {}
            merged[bench].update(methods)
    return merged


def collect_all_methods(results: dict) -> list[str]:
    methods = set()
    for bench_data in results.values():
        methods.update(bench_data.keys())

    priority = [
        "real",
        "static", "specification_driven",
        "random_k8",
        "taxonomical_k8",
        "embedding_k8",
        "difficulty_hard_k8",
        "difficulty_easy_k8",
        "difficulty_stratified_k8",
    ]
    methods = {m for m in methods if "_k4" not in m}
    ordered = [m for m in priority if m in methods]
    remaining = sorted(methods - set(ordered))
    return ordered + remaining


def print_table(results: dict, latex: bool = False):
    methods = collect_all_methods(results)
    benchmarks = [b for b in BENCHMARK_LIST if b in results]

    if not benchmarks:
        print("No results found.")
        return

    if latex:
        _print_latex(results, methods, benchmarks)
    else:
        _print_terminal(results, methods, benchmarks)


def _print_terminal(results: dict, methods: list[str], benchmarks: list[str]):
    method_labels = {
        "real": "Real (n1000)",
        "static": "Static",
        "specification_driven": "Spec-driven",
        "random_k8": "Random",
        "taxonomical_k8": "Taxonomical",
        "embedding_k8": "Embedding",
        "difficulty_hard_k8": "Diff-Hard",
        "difficulty_easy_k8": "Diff-Easy",
        "difficulty_stratified_k8": "Diff-Stratified",
    }

    meth_w = 18
    col_w = 10
    header = f"{'Method':<{meth_w}}"
    for b in benchmarks:
        header += f" {b:>{col_w}}"
    header += f" {'AVG':>{col_w}}"
    sep = "-" * len(header)

    # Pre-compute best synthetic per benchmark
    best_synth = {}
    for bench in benchmarks:
        bench_data = results.get(bench, {})
        best = -1.0
        for m in methods:
            if not m.startswith("real") and m in bench_data:
                best = max(best, bench_data[m][0])
        best_synth[bench] = best

    print()
    print(sep)
    print(header)
    print(sep)

    for m in methods:
        label = method_labels.get(m, m)
        row = f"{label:<{meth_w}}"
        scores_for_avg = []
        for bench in benchmarks:
            bench_data = results.get(bench, {})
            if m in bench_data:
                score = bench_data[m][0]
                scores_for_avg.append(score)
                val = f"{score*100:.1f}"
                if not m.startswith("real") and score == best_synth[bench] and best_synth[bench] > 0:
                    val = f"*{score*100:.1f}"
                row += f" {val:>{col_w}}"
            else:
                row += f" {'—':>{col_w}}"
        if scores_for_avg:
            avg = sum(scores_for_avg) / len(scores_for_avg)
            row += f" {avg*100:.1f}".rjust(col_w + 1)
        else:
            row += f" {'—':>{col_w}}"
        print(row)

    print(sep)
    print("  * = best synthetic method for that benchmark")
    print()


def _print_latex(results: dict, methods: list[str], benchmarks: list[str]):
    method_labels = {
        "real": r"\textsc{Real}",
        "static": r"\textsc{Static}",
        "specification_driven": r"\textsc{Spec-driven}",
        "random_k8": r"\textsc{Random}",
        "taxonomical_k8": r"\textsc{Taxonomical}",
        "embedding_k8": r"\textsc{Embedding}",
        "difficulty_hard_k8": r"\textsc{Diff-Hard}",
        "difficulty_easy_k8": r"\textsc{Diff-Easy}",
        "difficulty_stratified_k8": r"\textsc{Diff-Strat}",
    }

    col_spec = "l" + "r" * len(benchmarks) + "r"

    best_synth = {}
    for bench in benchmarks:
        bench_data = results.get(bench, {})
        best = -1.0
        for m in methods:
            if not m.startswith("real") and m in bench_data:
                best = max(best, bench_data[m][0])
        best_synth[bench] = best

    print(r"\begin{table}[t]")
    print(r"  \centering")
    print(r"  \caption{Accuracy by conditioning method (gpt-4.1-mini, $n{=}1000$). Best synthetic method per benchmark in \textbf{bold}.}")
    print(r"  \label{tab:conditioning_results}")
    print(r"  \small")
    print(r"  \setlength{\tabcolsep}{4pt}")
    print(f"  \\begin{{tabular}}{{{col_spec}}}")
    print(r"    \toprule")

    header = "    Method"
    for b in benchmarks:
        header += f" & {b}"
    header += r" & Avg \\"
    print(header)
    print(r"    \midrule")

    for m in methods:
        label = method_labels.get(m, m.replace("_", r"\_"))
        row = f"    {label}"
        scores_for_avg = []
        for bench in benchmarks:
            bench_data = results.get(bench, {})
            if m in bench_data:
                score = bench_data[m][0]
                scores_for_avg.append(score)
                val = f"{score*100:.1f}"
                if not m.startswith("real") and score == best_synth[bench] and best_synth[bench] > 0:
                    val = r"\textbf{" + val + "}"
                row += f" & {val}"
            else:
                row += " & ---"
        if scores_for_avg:
            avg = sum(scores_for_avg) / len(scores_for_avg)
            row += f" & {avg*100:.1f}"
        else:
            row += " & ---"
        row += r" \\"
        print(row)

    print(r"    \bottomrule")
    print(r"  \end{tabular}")
    print(r"\end{table}")


def main():
    parser = argparse.ArgumentParser(description="Print conditioning experiment results")
    parser.add_argument("--latex", action="store_true", help="Output LaTeX table")
    parser.add_argument("--model", default="llama70b")
    parser.add_argument("--size", type=int, default=1000)
    args = parser.parse_args()

    step1 = load_results(STEP1_DIR, args.model, args.size)
    step2 = load_results(STEP2_DIR, args.model, args.size)
    combined = merge_results(step1, step2)

    if not combined:
        print("No results found.", file=sys.stderr)
        sys.exit(1)

    print_table(combined, latex=args.latex)


if __name__ == "__main__":
    main()
