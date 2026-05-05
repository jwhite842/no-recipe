"""Download, convert, cache, and split preset benchmark datasets.

On first use, data is fetched from HuggingFace via the ``datasets`` library,
converted to no-recipe JSONL format, and cached under
``~/.cache/benchmark-runner/presets/<name>/``.
"""

from __future__ import annotations

import csv
import json
import logging
import zipfile
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from .converters import CONVERTERS, convert_clinc150, convert_banking77, convert_bfcl, convert_cuad, convert_spider
from .registry import PRESET_BENCHMARKS

logger = logging.getLogger(__name__)

_CACHE_ROOT = Path.home() / ".cache" / "benchmark-runner" / "presets"


def ensure_preset(name: str, seed: int = 42) -> tuple[Path, Path]:
    """Return ``(train_path, test_path)`` for a preset, downloading if needed."""
    preset = PRESET_BENCHMARKS.get(name)
    if preset is None:
        raise ValueError(f"Unknown preset: {name}")

    cache_dir = _CACHE_ROOT / name
    train_path = cache_dir / "train.jsonl"
    test_path = cache_dir / "test.jsonl"

    if train_path.exists() and test_path.exists():
        logger.info("Using cached preset %s from %s", name, cache_dir)
        return train_path, test_path

    cache_dir.mkdir(parents=True, exist_ok=True)

    custom_prepare = preset.get("custom_prepare")
    if custom_prepare == "bfcl":
        return _prepare_bfcl(cache_dir, train_path, test_path)
    if custom_prepare == "banking77":
        return _prepare_banking77(cache_dir, train_path, test_path)
    if custom_prepare == "cuad":
        return _prepare_cuad(cache_dir, train_path, test_path)
    if custom_prepare == "conll2003":
        return _prepare_conll2003(cache_dir, train_path, test_path)
    if custom_prepare == "spider":
        return _prepare_spider(cache_dir, train_path, test_path)
    if custom_prepare == "math":
        return _prepare_math(cache_dir, train_path, test_path)

    logger.info("Downloading preset %s from HuggingFace (%s)...", name, preset["hf_dataset"])

    from datasets import load_dataset

    hf_dataset = preset["hf_dataset"]
    hf_config = preset.get("hf_config")
    hf_revision = preset.get("hf_revision")
    hf_train_split = preset.get("hf_train_split", "train")
    hf_test_split = preset.get("hf_test_split")
    converter_name = preset["converter"]
    converter = CONVERTERS[converter_name]

    ds_train = load_dataset(
        hf_dataset, hf_config, split=hf_train_split,
        revision=hf_revision,
    )

    label_names = _resolve_label_names(ds_train, converter_name)

    if hf_test_split is not None:
        ds_test = load_dataset(
            hf_dataset, hf_config, split=hf_test_split,
            revision=hf_revision,
        )
    else:
        raise ValueError(
            f"Preset '{name}' has no hf_test_split defined. "
            f"All benchmarks must have a dedicated test split for reproducibility."
        )

    train_rows = _convert_split(ds_train, converter, label_names)
    test_rows = _convert_split(ds_test, converter, label_names)

    _write_jsonl(train_rows, train_path)
    _write_jsonl(test_rows, test_path)
    logger.info(
        "Preset %s cached: %d train, %d test rows → %s",
        name, len(train_rows), len(test_rows), cache_dir,
    )
    return train_path, test_path


def _resolve_label_names(ds: Any, converter_name: str) -> list[str] | None:
    """Extract ClassLabel string names if the converter needs them."""
    if converter_name == "clinc150":
        feat = ds.features.get("intent")
        if feat is not None and hasattr(feat, "names"):
            return feat.names
    if converter_name == "banking77":
        feat = ds.features.get("label")
        if feat is not None and hasattr(feat, "names"):
            return feat.names
    return None


def _convert_split(
    ds: Any,
    converter: Any,
    label_names: list[str] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for example in ds:
        if label_names is not None:
            if converter is convert_banking77:
                converted = convert_banking77(example, label_names=label_names)
            else:
                converted = convert_clinc150(example, label_names=label_names)
        else:
            converted = converter(example)
        if converted is not None:
            rows.append(converted)
    return rows


# ── BFCL custom prepare ──────────────────────────────────────────────────

_BFCL_BASE = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"

_BFCL_TRAIN_CATEGORIES = [
    "BFCL_v3_simple",
    "BFCL_v3_multiple",
    "BFCL_v3_parallel",
    "BFCL_v3_parallel_multiple",
]

_BFCL_TEST_CATEGORIES = [
    "BFCL_v3_live_simple",
    "BFCL_v3_live_multiple",
    "BFCL_v3_live_parallel",
    "BFCL_v3_live_parallel_multiple",
]


def _download_json_lines(url: str) -> list[dict]:
    """Download a JSONL-style JSON file and return parsed lines."""
    with urlopen(url) as resp:
        lines = resp.read().decode("utf-8").strip().splitlines()
    return [json.loads(line) for line in lines]


def _download_bytes(url: str) -> bytes:
    with urlopen(url) as resp:
        return resp.read()


def _prepare_bfcl(
    cache_dir: Path, train_path: Path, test_path: Path,
) -> tuple[Path, Path]:
    """Download BFCL v3 JSON files and build train/test JSONL."""
    logger.info("Downloading BFCL v3 data from HuggingFace (custom loader)...")

    train_rows: list[dict] = []
    for cat in _BFCL_TRAIN_CATEGORIES:
        logger.info("  Fetching %s ...", cat)
        questions = _download_json_lines(f"{_BFCL_BASE}/{cat}.json")
        answers = _download_json_lines(f"{_BFCL_BASE}/possible_answer/{cat}.json")
        ans_by_id = {a["id"]: a for a in answers}
        for q in questions:
            a = ans_by_id.get(q["id"])
            if a is None:
                continue
            train_rows.append(convert_bfcl(q, a))
        logger.info("    → %d rows so far", len(train_rows))

    test_rows: list[dict] = []
    for cat in _BFCL_TEST_CATEGORIES:
        logger.info("  Fetching %s ...", cat)
        questions = _download_json_lines(f"{_BFCL_BASE}/{cat}.json")
        answers = _download_json_lines(f"{_BFCL_BASE}/possible_answer/{cat}.json")
        ans_by_id = {a["id"]: a for a in answers}
        for q in questions:
            a = ans_by_id.get(q["id"])
            if a is None:
                continue
            test_rows.append(convert_bfcl(q, a))
        logger.info("    → %d rows so far", len(test_rows))

    _write_jsonl(train_rows, train_path)
    _write_jsonl(test_rows, test_path)
    logger.info(
        "BFCL cached: %d train, %d test rows → %s",
        len(train_rows), len(test_rows), cache_dir,
    )
    return train_path, test_path


def _prepare_banking77(
    cache_dir: Path, train_path: Path, test_path: Path,
) -> tuple[Path, Path]:
    """Download BANKING77 from the source CSV files and build train/test JSONL."""
    logger.info("Downloading BANKING77 data from the PolyAI GitHub source...")
    base = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"

    def _load_split(filename: str) -> list[dict[str, Any]]:
        payload = _download_bytes(f"{base}/{filename}").decode("utf-8")
        reader = csv.DictReader(payload.splitlines())
        rows: list[dict[str, Any]] = []
        for row in reader:
            text = row.get("text")
            label = row.get("category")
            if text is None or label is None:
                continue
            rows.append({"text": text, "label": label})
        return rows

    train_rows = _load_split("train.csv")
    test_rows = _load_split("test.csv")
    _write_jsonl(train_rows, train_path)
    _write_jsonl(test_rows, test_path)
    logger.info(
        "BANKING77 cached: %d train, %d test rows → %s",
        len(train_rows), len(test_rows), cache_dir,
    )
    return train_path, test_path


_CUAD_MAX_CHARS = 100_000
"""Conservative character limit for CUAD examples (~25k tokens).

CUAD contracts can exceed the 32k-token context window of Llama 3.1 8B.
Examples longer than this are dropped at cache time so both training and
evaluation operate on complete, un-truncated contracts.
"""


def _prepare_cuad(
    cache_dir: Path, train_path: Path, test_path: Path,
) -> tuple[Path, Path]:
    """Download CUAD from the source ZIP and build train/test JSONL."""
    logger.info("Downloading CUAD data from the Atticus Project GitHub source...")
    archive_path = cache_dir / "cuad_data.zip"
    archive_path.write_bytes(_download_bytes("https://github.com/TheAtticusProject/cuad/raw/main/data.zip"))

    raw_dir = cache_dir / "cuad_raw"
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(raw_dir)

    def _load_split(filename: str) -> list[dict[str, Any]]:
        payload = json.loads((raw_dir / filename).read_text(encoding="utf-8"))
        rows: list[dict[str, Any]] = []
        skipped = 0
        for example in payload["data"]:
            title = example.get("title", "").strip()
            for paragraph in example["paragraphs"]:
                context = paragraph["context"].strip()
                for qa in paragraph["qas"]:
                    row = convert_cuad(
                        {
                            "title": title,
                            "context": context,
                            "question": qa["question"].strip(),
                            "id": qa["id"],
                            "answers": {
                                "answer_start": [answer["answer_start"] for answer in qa["answers"]],
                                "text": [answer["text"].strip() for answer in qa["answers"]],
                            },
                        }
                    )
                    total_chars = sum(len(m["content"]) for m in row["messages"])
                    if total_chars > _CUAD_MAX_CHARS:
                        skipped += 1
                        continue
                    rows.append(row)
        if skipped:
            logger.warning(
                "CUAD %s: dropped %d examples exceeding %d chars (~%dk tokens)",
                filename, skipped, _CUAD_MAX_CHARS, _CUAD_MAX_CHARS // 4000,
            )
        return rows

    train_rows = _load_split("train_separate_questions.json")
    test_rows = _load_split("test.json")
    _write_jsonl(train_rows, train_path)
    _write_jsonl(test_rows, test_path)
    logger.info(
        "CUAD cached: %d train, %d test rows → %s",
        len(train_rows), len(test_rows), cache_dir,
    )
    return train_path, test_path


_CONLL_NER_TAG_TO_ID = {
    "O": 0,
    "B-PER": 1,
    "I-PER": 2,
    "B-ORG": 3,
    "I-ORG": 4,
    "B-LOC": 5,
    "I-LOC": 6,
    "B-MISC": 7,
    "I-MISC": 8,
}


def _prepare_conll2003(
    cache_dir: Path, train_path: Path, test_path: Path,
) -> tuple[Path, Path]:
    """Download CoNLL-2003 from the DeepAI mirror and build train/test JSONL."""
    logger.info("Downloading CoNLL-2003 data from the DeepAI mirror...")
    archive_path = cache_dir / "conll2003.zip"
    archive_path.write_bytes(_download_bytes("https://data.deepai.org/conll2003.zip"))

    raw_dir = cache_dir / "conll2003_raw"
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(raw_dir)

    def _load_split(filename: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        tokens: list[str] = []
        ner_tags: list[int] = []
        for line in (raw_dir / filename).read_text(encoding="utf-8").splitlines():
            if line.startswith("-DOCSTART-") or not line.strip():
                if tokens:
                    rows.append(CONVERTERS["conll2003"]({"tokens": tokens, "ner_tags": ner_tags}))
                tokens = []
                ner_tags = []
                continue

            word, _pos, _chunk, ner_tag = line.split(" ")
            tokens.append(word)
            ner_tags.append(_CONLL_NER_TAG_TO_ID[ner_tag.strip()])

        if tokens:
            rows.append(CONVERTERS["conll2003"]({"tokens": tokens, "ner_tags": ner_tags}))
        return rows

    train_rows = _load_split("train.txt")
    test_rows = _load_split("test.txt")
    _write_jsonl(train_rows, train_path)
    _write_jsonl(test_rows, test_path)
    logger.info(
        "CoNLL-2003 cached: %d train, %d test rows → %s",
        len(train_rows), len(test_rows), cache_dir,
    )
    return train_path, test_path


# ── Spider custom prepare ────────────────────────────────────────────────

def _prepare_spider(
    cache_dir: Path, train_path: Path, test_path: Path,
) -> tuple[Path, Path]:
    """Download Spider from HuggingFace with schema-enriched prompts.

    Each example's user message includes the full CREATE TABLE DDL for
    the target database, giving the model the table/column names and
    types it needs to produce valid SQL.
    """
    from ..eval.spider_db import ensure_databases, get_all_schemas

    logger.info("Preparing Spider with schema-enriched prompts...")

    preset = PRESET_BENCHMARKS["spider"]

    from datasets import load_dataset

    ds_train = load_dataset(
        preset["hf_dataset"], preset.get("hf_config"),
        split=preset["hf_train_split"],
        revision=preset.get("hf_revision"),
    )
    ds_test = load_dataset(
        preset["hf_dataset"], preset.get("hf_config"),
        split=preset["hf_test_split"],
        revision=preset.get("hf_revision"),
    )

    ensure_databases()
    schemas = get_all_schemas()
    logger.info("Loaded schemas for %d databases", len(schemas))

    def _convert_with_schema(split) -> list[dict]:
        rows: list[dict] = []
        missing: set[str] = set()
        for example in split:
            db_id = example.get("db_id", "")
            schema = schemas.get(db_id)
            if schema is None and db_id:
                missing.add(db_id)
            rows.append(convert_spider(example, schema=schema))
        if missing:
            logger.warning(
                "Missing schemas for %d databases: %s", len(missing), missing,
            )
        return rows

    train_rows = _convert_with_schema(ds_train)
    test_rows = _convert_with_schema(ds_test)

    _write_jsonl(train_rows, train_path)
    _write_jsonl(test_rows, test_path)
    logger.info(
        "Spider cached: %d train, %d test rows → %s",
        len(train_rows), len(test_rows), cache_dir,
    )
    return train_path, test_path


def _prepare_math(
    cache_dir: Path, train_path: Path, test_path: Path,
) -> tuple[Path, Path]:
    """Download MATH from EleutherAI mirror (multiple configs) and build train/test JSONL."""
    from datasets import load_dataset, concatenate_datasets
    from .converters import convert_math

    logger.info("Downloading MATH dataset from EleutherAI/hendrycks_math...")
    configs = [
        "algebra", "counting_and_probability", "geometry",
        "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
    ]
    train_parts = [load_dataset("EleutherAI/hendrycks_math", c, split="train") for c in configs]
    test_parts = [load_dataset("EleutherAI/hendrycks_math", c, split="test") for c in configs]
    train_ds = concatenate_datasets(train_parts)
    test_ds = concatenate_datasets(test_parts)

    train_rows = [convert_math(row) for row in train_ds]
    test_rows = [convert_math(row) for row in test_ds]
    _write_jsonl(train_rows, train_path)
    _write_jsonl(test_rows, test_path)
    logger.info("MATH cached: %d train, %d test rows → %s", len(train_rows), len(test_rows), cache_dir)
    return train_path, test_path


# ── helpers ──────────────────────────────────────────────────────────────

def _write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
