"""Extract (score, CI) from benchmark-runner summary.json entries.

1. Prefer bootstrap intervals on the metric whose *value* matches ``overall_score``
   (rounded to three decimals, or within 1e-4).
2. For BFCL, when the headline score is ``bfcl_ast_match``, use a Wilson interval on
   ``n_correct`` / ``n_examples`` when bootstrap is absent on that metric.
3. For NER span micro-F1, bootstrap is typically unavailable for the headline metric;
   we omit CI rather than attaching sentence ``exact_match`` intervals.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


Z95 = 1.959963984540054

# Map artifact directory names to paper / ``BENCHMARK_LIST`` names.
BENCH_ALIASES: dict[str, str] = {
    "hellaswag_static_solo2": "hellaswag",
}


def _canon_bench(name: str) -> str:
    return BENCH_ALIASES.get(name, name)


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    radius = z * math.sqrt((p * (1 - p) / n + z2 / (4 * n * n))) / denom
    return (max(0.0, centre - radius), min(1.0, centre + radius))


def ci_from_metric_block(block: dict[str, Any]) -> tuple[float, float] | None:
    lo, hi = block.get("ci_lower"), block.get("ci_upper")
    if lo is None or hi is None:
        return None
    return (float(lo), float(hi))


def _metric(m: dict[str, Any], key: str) -> dict[str, Any] | None:
    block = m.get(key)
    return block if isinstance(block, dict) else None


def _aligned(value: float | None, overall: float) -> bool:
    if value is None:
        return False
    v = float(value)
    if abs(v - overall) <= 1e-4:
        return True
    return round(v, 3) == round(overall, 3)


def extract_score_ci(
    entry: dict[str, Any],
    task_type: str | None = None,
) -> tuple[float, tuple[float, float] | None]:
    """Return (overall_score, optional (lo, hi)) for one ``results[]`` item."""
    metrics: dict[str, Any] = entry.get("metrics") or {}
    overall = float(entry.get("overall_score") or 0.0)
    n_ex = int(entry.get("n_examples") or 0)
    tt = (task_type or "").lower()

    # --- BFCL: Wilson on AST binomial when headline is AST match
    bfcl = _metric(metrics, "bfcl_ast_match")
    if bfcl is not None and bfcl.get("value") is not None:
        if _aligned(float(bfcl["value"]), overall):
            det = bfcl.get("details") or {}
            nc = det.get("n_correct")
            if nc is not None and n_ex > 0:
                return overall, wilson_interval(int(nc), n_ex)

    # --- NER: never substitute sentence exact-match bootstrap for span F1
    if tt == "ner":
        return overall, None

    # --- Prefer any metric whose value matches overall and has bootstrap CI
    best_ci: tuple[float, float] | None = None
    best_delta = 1.0
    for block in metrics.values():
        if not isinstance(block, dict):
            continue
        v = block.get("value")
        if v is None:
            continue
        ci = ci_from_metric_block(block)
        if ci is None:
            continue
        d = abs(float(v) - overall)
        if d < best_delta:
            best_delta = d
            best_ci = ci
    if best_ci is not None and best_delta <= 0.002:
        return overall, best_ci

    # --- Relaxed: closest metric with CI within 0.02 (rounding / weighting drift)
    if best_ci is not None and best_delta <= 0.02:
        return overall, best_ci

    return overall, None


def fmt_prob(x: float, digits: int = 3) -> str:
    """Format probability like ``.725`` (drop leading zero for values in [0,1))."""
    t = f"{x:.{digits}f}"
    if t.startswith("0."):
        return t[1:]
    return t


def format_cell(
    score: float,
    ci: tuple[float, float] | None,
    digits: int = 3,
) -> str:
    """LaTeX cell body: point estimate with optional tiny CI range."""
    s = fmt_prob(score, digits)
    if ci is None:
        return s
    lo, hi = ci
    lo_s, hi_s = fmt_prob(lo, digits), fmt_prob(hi, digits)
    return (
        f"\\shortstack[r]{{{s}\\\\[-2pt]{{\\scriptsize [{lo_s},\\,{hi_s}]}}}}"
    )


_RUN_ID_RE = re.compile(r"run_(\d{8})_(\d{6})")


def run_sort_key(path: Path) -> tuple[int, ...]:
    m = _RUN_ID_RE.search(path.parent.name)
    if m:
        return tuple(int(x) for x in m.groups())
    return (0, 0)


def merge_baselines_student(
    globs: list[tuple[str, Path]],
) -> dict[tuple[str, str], tuple[Path, dict[str, Any]]]:
    """Merge ``student_baseline*`` runs and keep ``__base__`` with highest ``overall_score``."""
    merged: dict[tuple[str, str], tuple[Path, dict[str, Any]]] = {}
    for pattern, root in globs:
        for path in sorted(root.rglob(pattern), key=run_sort_key):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            bench = None
            for part in path.parts:
                c = _canon_bench(part)
                if c in (
                    "banking77", "clinc150", "conll2003", "mnli", "squad_v2",
                    "bfcl", "hellaswag", "xsum", "cuad", "spider", "gsm8k_cot_llama",
                ):
                    bench = c
                    break
            if bench is None:
                continue
            for entry in data.get("results") or []:
                if entry.get("dataset_name") != "__base__":
                    continue
                key = (bench, "__base__")
                score = float(entry.get("overall_score") or 0.0)
                prev = merged.get(key)
                prev_score = (
                    float(prev[1]["entry"].get("overall_score") or 0.0)
                    if prev else -1.0
                )
                meta = data.get("metadata") or {}
                if prev is None or score > prev_score:
                    merged[key] = (
                        path,
                        {"entry": entry, "metadata": meta},
                    )
    return merged


def merge_summaries(
    glob_pattern: str,
    roots: list[Path],
) -> dict[tuple[str, str], tuple[Path, dict[str, Any]]]:
    """Collect latest summary per (benchmark_dir_name, dataset_name)."""
    merged: dict[tuple[str, str], tuple[Path, dict[str, Any]]] = {}
    for root in roots:
        for path in sorted(root.rglob(glob_pattern), key=run_sort_key):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            meta = data.get("metadata") or {}
            bench = None
            for part in path.parts:
                c = _canon_bench(part)
                if c in (
                    "banking77", "clinc150", "conll2003", "mnli", "squad_v2",
                    "bfcl", "hellaswag", "xsum", "cuad", "spider", "gsm8k_cot_llama",
                ):
                    bench = c
                    break
            if bench is None:
                continue
            for entry in data.get("results") or []:
                ds = entry.get("dataset_name")
                if not ds:
                    continue
                key = (bench, ds)
                prev = merged.get(key)
                if prev is None or run_sort_key(path) >= run_sort_key(prev[0]):
                    merged[key] = (path, {"entry": entry, "metadata": meta})
    return merged
