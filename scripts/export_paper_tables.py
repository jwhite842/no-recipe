#!/usr/bin/env python3
"""Emit LaTeX table bodies with CIs from local benchmark-runner artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

COMPARO = Path(__file__).resolve().parents[2]
ART = COMPARO / "artifacts"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper.ci_extract import (  # noqa: E402
    extract_score_ci,
    format_cell,
    merge_baselines_student,
    merge_summaries,
)

BENCH_ORDER = [
    "banking77", "clinc150", "conll2003", "mnli", "squad_v2",
    "bfcl", "hellaswag", "xsum", "cuad", "spider", "gsm8k_cot_llama",
]

DP_METHOD = {
    "No training (base)": ("__base__", "student"),
    "Teacher (Llama 70B)": ("__base__", "teacher"),
    "Real data ($n{=}1\\text{K}$)": ("real_n1000", "any"),
    "No filter (baseline)": ("dp_no_filter_llama70b_n1000", "dp"),
    "Normalize": ("dp_normalize_llama70b_n1000", "dp"),
    "Exact dedup": ("dp_exact_dedup_llama70b_n1000", "dp"),
    "MinHash dedup": ("dp_minhash_llama70b_n1000", "dp"),
    "SemDeDup": ("dp_semdedup_llama70b_n1000", "dp"),
    "Perplexity filter": ("dp_perplexity_llama70b_n1000", "dp"),
    "Classifier-based QF (CQF)": ("dp_cqf_llama70b_n1000", "dp"),
    "Reward model (RM)": ("dp_reward_model_llama70b_n1000", "dp"),
    "IFD filter (Cherry LLM)": ("dp_ifd_filter_llama70b_n1000", "dp"),
    "LLM-as-judge": ("dp_llm_judge_llama70b_n1000", "dp"),
    "Self-consistency": ("dp_self_consistency_llama70b_n1000", "dp"),
}


def load_merged_dp() -> dict[tuple[str, str], tuple]:
    roots = [
        ART / "data_processing" / "individual" / "llama70b_n1000",
    ]
    return merge_summaries("summary.json", roots)


def load_base_teacher() -> tuple[dict[str, tuple], dict[str, tuple]]:
    stu = merge_baselines_student(
        [
            ("summary.json", ART / "student_baseline"),
            ("summary.json", ART / "student_baseline_tinker"),
        ],
    )
    tea = merge_summaries("summary.json", [ART / "teacher_baseline"])
    return stu, tea


def entry_for_row(
    row_label: str,
    bench: str,
    dp: dict[tuple[str, str], tuple],
    stu: dict[tuple[str, str], tuple],
    tea: dict[tuple[str, str], tuple],
):
    spec = DP_METHOD.get(row_label)
    if spec is None:
        return None
    ds, kind = spec
    if kind == "student":
        return stu.get((bench, "__base__"))
    if kind == "teacher":
        return tea.get((bench, "__base__"))
    if kind == "any":
        return dp.get((bench, "real_n1000"))
    return dp.get((bench, ds))


def emit_filtering_table() -> None:
    dp = load_merged_dp()
    stu, tea = load_base_teacher()
    lines = []
    for row_label in DP_METHOD:
        cells = [row_label.ljust(30)]
        for bench in BENCH_ORDER:
            pack = entry_for_row(row_label, bench, dp, stu, tea)
            if pack is None:
                cells.append("---")
                continue
            _path, blob = pack
            entry = blob["entry"]
            meta = blob.get("metadata") or {}
            tt = meta.get("task_type")
            score, ci = extract_score_ci(entry, task_type=tt)
            cells.append(format_cell(score, ci))
        lines.append("    " + " & ".join(cells) + " \\\\")
    print("\n".join(lines))


def extract_score_ci_safe(entry, task_type):
    try:
        return extract_score_ci(entry, task_type=task_type)
    except Exception:
        return 0.0, None


# --- Conditioning manual (static, spec, persona, taxonomy) ---
COND_MANUAL = {
    "No training (base)": "__base__",
    "Teacher (Llama 70B)": "__base__",
    "Real data ($n{=}1\\text{K}$)": "real_n1000",
    "Static": "static_llama70b_n1000",
    "Specification-driven": "specification_driven_llama70b_n1000",
    "Persona-based": "persona_based_llama70b_n1000",
    "Taxonomy-driven (GLAN)": "taxonomy_driven_llama70b_n1000",
}


def load_cond_manual() -> dict[tuple[str, str], tuple]:
    return merge_summaries(
        "summary.json",
        [ART / "conditioning_manual" / "llama70b_n1000"],
    )


def emit_cond_manual_table() -> None:
    cm = load_cond_manual()
    stu, tea = load_base_teacher()
    dp = load_merged_dp()
    lines = []
    for label, ds in COND_MANUAL.items():
        cells = [label.ljust(30)]
        for bench in BENCH_ORDER:
            if ds == "__base__":
                pack = stu.get((bench, "__base__")) or tea.get((bench, "__base__"))
                if label.startswith("Teacher"):
                    pack = tea.get((bench, "__base__"))
                elif label.startswith("No training"):
                    pack = stu.get((bench, "__base__"))
            elif ds == "real_n1000":
                pack = dp.get((bench, "real_n1000"))
            else:
                pack = cm.get((bench, ds))
            if pack is None:
                cells.append("---")
                continue
            _p, blob = pack
            entry = blob["entry"]
            tt = (blob.get("metadata") or {}).get("task_type")
            score, ci = extract_score_ci_safe(entry, tt)
            cells.append(format_cell(score, ci))
        lines.append("    " + " & ".join(cells) + " \\\\")
    print("\n".join(lines))


COND_EXAMPLES = {
    "No training (base)": "__base__",
    "Teacher (Llama 70B)": "__base__",
    "Real data ($n{=}1\\text{K}$)": "real_n1000",
    "Random": "random_k8_llama70b_n1000",
    "Taxonomical": "taxonomical_k8_llama70b_n1000",
    "Embedding (farthest-point)": "embedding_k8_llama70b_n1000",
    "Difficulty (hard)": "difficulty_hard_k8_llama70b_n1000",
    "Difficulty (easy)": "difficulty_easy_k8_llama70b_n1000",
    "Difficulty (stratified)": "difficulty_stratified_k8_llama70b_n1000",
    "IFD-based (Cherry LLM)": "ifd_k8_llama70b_n1000",
    "Uncertainty-guided": "uncertainty_k8_llama70b_n1000",
    "Adversarial-guided": "adversarial_k8_llama70b_n1000",
}


def load_cond_examples() -> dict[tuple[str, str], tuple]:
    return merge_summaries(
        "summary.json",
        [ART / "conditioning_examples" / "llama70b_n1000"],
    )


def emit_cond_examples_table() -> None:
    cx = load_cond_examples()
    stu, tea = load_base_teacher()
    dp = load_merged_dp()
    lines = []
    for label, ds in COND_EXAMPLES.items():
        cells = [label.ljust(30)]
        for bench in BENCH_ORDER:
            if ds == "__base__":
                pack = stu.get((bench, "__base__"))
                if label.startswith("Teacher"):
                    pack = tea.get((bench, "__base__"))
                elif label.startswith("No training"):
                    pack = stu.get((bench, "__base__"))
            elif ds == "real_n1000":
                pack = dp.get((bench, "real_n1000"))
            else:
                pack = cx.get((bench, ds))
            if pack is None:
                cells.append("---")
                continue
            _p, blob = pack
            entry = blob["entry"]
            tt = (blob.get("metadata") or {}).get("task_type")
            score, ci = extract_score_ci_safe(entry, tt)
            cells.append(format_cell(score, ci))
        lines.append("    " + " & ".join(cells) + " \\\\")
    print("\n".join(lines))


PIPELINE_METHODS = {
    "Scaffold": "naive_llama70b_n1000",
    "AugGPT (paraphrase)": "augpt_llama70b_n1000",
    "AttrPrompt (attribute-ctrl)": "attrprompt_llama70b_n1000",
    "PersonaHub (persona-driven)": "personahub_llama70b_n1000",
    "Self-Instruct (seed bootstrap)": "self_instruct_llama70b_n1000",
    "Evol-Instruct": "evol_instruct_llama70b_n1000",
    "Arena Learning (judge select.)": "arena_learning_llama70b_n1000",
    "EntiGraph (entity graph)": "entigraph_llama70b_n1000",
    "Agent-FLAN (agent design)": "agent_flan_llama70b_n1000",
    "AgentInstruct (multi-agent)": "agentinstruct_llama70b_n1000",
}


def load_pipeline() -> dict[tuple[str, str], tuple]:
    return merge_summaries(
        "summary.json",
        [ART / "pipeline_comparison" / "llama70b_n1000"],
    )


def emit_pipeline_table() -> None:
    pl = load_pipeline()
    stu, tea = load_base_teacher()
    dp = load_merged_dp()
    lines = []
    for label, ds in PIPELINE_METHODS.items():
        cells = [label.ljust(28), "Linear"]  # placeholder type column — manual fix
        for bench in BENCH_ORDER:
            pack = pl.get((bench, ds))
            if pack is None:
                cells.append("---")
                continue
            _p, blob = pack
            entry = blob["entry"]
            tt = (blob.get("metadata") or {}).get("task_type")
            score, ci = extract_score_ci_safe(entry, tt)
            cells.append(format_cell(score, ci))
        # baseline rows
        lines.append("    " + " & ".join(cells) + " \\\\")
    print("WARNING: pipeline table has Type column — edit script before use")
    print("\n".join(lines))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("table", choices=["filtering", "cond_manual", "cond_examples", "pipeline"])
    args = p.parse_args()
    if args.table == "filtering":
        emit_filtering_table()
    elif args.table == "cond_manual":
        emit_cond_manual_table()
    elif args.table == "cond_examples":
        emit_cond_examples_table()
    else:
        emit_pipeline_table()
