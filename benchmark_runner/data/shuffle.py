"""Deterministic shuffling of real training data.

Called automatically by ``benchmark-runner prepare``.  Each benchmark's
``train.jsonl`` is shuffled once and written to
``artifacts/real_training/{bench}.jsonl``.

At runtime, experiment scripts call ``load_real_training(bench, size)``
which reads the first *size* lines from the pre-shuffled file.  Because
the file is shuffled once up front:

  * Results are fully reproducible (seed 42).
  * Any prefix is a strict subset of every longer prefix
    (first 10 ⊂ first 100 ⊂ first 1000 …).
  * No slice files to manage — just one shuffled file per benchmark.
"""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

_DEFAULT_SEED = 42

NO_RECIPE_DIR = Path(__file__).resolve().parent.parent.parent
REAL_TRAINING_DIR = NO_RECIPE_DIR / "artifacts" / "real_training"
CACHE = Path.home() / ".cache/benchmark-runner/presets"

BENCHMARKS = [
    "conll2003", "clinc150", "banking77", "mnli", "squad_v2",
    "cuad", "gsm8k", "gsm8k_cot_llama", "spider", "samsum", "bfcl",
    "math", "xsum", "arc_challenge", "hellaswag", "drop",
]


# ── Shuffling helpers ─────────────────────────────────────────────────

def _label_key(line: str) -> str | None:
    """Extract a classification label from a JSONL line, if present."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    return row.get("label", row.get("category"))


def _shuffle_lines(lines: list[str], seed: int = _DEFAULT_SEED) -> list[str]:
    """Deterministically shuffle lines."""
    rng = random.Random(seed)
    shuffled = lines[:]
    rng.shuffle(shuffled)
    return shuffled


def _stratified_shuffle(lines: list[str], seed: int = _DEFAULT_SEED) -> list[str]:
    """Shuffle with round-robin label interleaving for classification data.

    Guarantees maximum label diversity at every prefix length while keeping
    the order deterministic.  Falls back to plain shuffle for
    non-classification data or if label extraction fails.
    """
    by_label: dict[str, list[str]] = {}
    for line in lines:
        label = _label_key(line)
        if label is None:
            return _shuffle_lines(lines, seed)
        by_label.setdefault(label, []).append(line)

    rng = random.Random(seed)
    label_order = sorted(by_label)
    rng.shuffle(label_order)
    for label in label_order:
        rng.shuffle(by_label[label])

    result: list[str] = []
    queues = {label: iter(by_label[label]) for label in label_order}
    active = list(label_order)
    while active:
        next_active = []
        for label in active:
            val = next(queues[label], None)
            if val is not None:
                result.append(val)
                next_active.append(label)
        active = next_active

    return result


def _shuffle_real_data(lines: list[str], seed: int = _DEFAULT_SEED) -> list[str]:
    """Shuffle real training data, using stratified interleaving when possible."""
    first_label = _label_key(lines[0]) if lines else None
    if first_label is not None:
        return _stratified_shuffle(lines, seed)
    return _shuffle_lines(lines, seed)


# ── Public API ────────────────────────────────────────────────────────

def shuffled_train_path(bench: str) -> Path:
    """Return the canonical path for a benchmark's pre-shuffled training file."""
    return REAL_TRAINING_DIR / f"{bench}.jsonl"


def load_real_training(bench: str, size: int) -> Path:
    """Return a path to a temp file containing the first *size* lines of the
    pre-shuffled training data for *bench*.

    Raises ``FileNotFoundError`` if the shuffled file doesn't exist
    (caller should run ``benchmark-runner prepare --all`` first).
    """
    src = shuffled_train_path(bench)
    if not src.exists():
        raise FileNotFoundError(
            f"{src} not found. Run: benchmark-runner prepare --all"
        )

    tmp = Path(tempfile.mktemp(suffix=".jsonl"))
    with open(src) as fin, open(tmp, "w") as fout:
        for i, line in enumerate(fin):
            if i >= size:
                break
            fout.write(line)
    return tmp


def prepare_shuffled_training(
    benchmarks: list[str] | None = None,
    force: bool = False,
) -> None:
    """Shuffle each benchmark's train.jsonl and write to the shared directory.

    One file per benchmark: ``artifacts/real_training/{bench}.jsonl``.
    Idempotent unless *force* is True.
    """
    benchmarks = benchmarks or BENCHMARKS
    REAL_TRAINING_DIR.mkdir(parents=True, exist_ok=True)

    for bench in benchmarks:
        dst = shuffled_train_path(bench)
        if dst.exists() and not force:
            print(f"  EXISTS  {dst.name}")
            continue

        src = CACHE / bench / "train.jsonl"
        if not src.exists():
            print(f"  SKIP — {src} not found")
            continue

        with open(src) as f:
            lines = [l.rstrip("\n") for l in f if l.strip()]

        shuffled = _shuffle_real_data(lines)
        dst.write_text("\n".join(shuffled) + "\n")
        print(f"  CREATED {dst.name}  ({len(shuffled)} examples)")
