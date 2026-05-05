"""Data loading utilities for test sets and training data."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dictionaries."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {line_num} in {path}: {e}")
    return records


def load_dataset(path: Path) -> pd.DataFrame:
    """
    Load a dataset from various formats (JSONL, Parquet, CSV).
    
    Expected schema for test sets:
    - id: unique identifier
    - input: the input text/prompt
    - expected (or reference): the expected output
    - metadata (optional): dict with category, difficulty, etc.
    """
    suffix = path.suffix.lower()
    
    if suffix == ".jsonl":
        records = load_jsonl(path)
        df = pd.DataFrame(records)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use .jsonl, .parquet, or .csv")
    
    # Normalize column names
    if "reference" in df.columns and "expected" not in df.columns:
        df = df.rename(columns={"reference": "expected"})

    # Messages-format (decoder/chat datasets): extract input/expected from roles
    if "messages" in df.columns and "input" not in df.columns:
        def _extract_role(msgs, role):
            if not isinstance(msgs, list):
                return ""
            return next((m["content"] for m in msgs if m.get("role") == role), "")
        df["input"] = df["messages"].apply(lambda m: _extract_role(m, "user"))
        df["expected"] = df["messages"].apply(lambda m: _extract_role(m, "assistant"))

    # Bench-format aliases: keep originals for distribution comparison
    if "text" in df.columns and "input" not in df.columns:
        df["input"] = df["text"]
    if "label" in df.columns and "expected" not in df.columns:
        df["expected"] = df["label"]
    if "entities" in df.columns and "expected" not in df.columns:
        df["expected"] = df["entities"].apply(
            lambda e: json.dumps(e) if not isinstance(e, str) else e
        )

    # Ensure required columns exist
    required = ["input"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    
    # Generate IDs if not present
    if "id" not in df.columns:
        df["id"] = [f"example_{i}" for i in range(len(df))]
    
    return df


def sample_eval_subset(
    df: pd.DataFrame,
    max_examples: int,
    seed: int,
    stratify_by: str | None = None,
) -> pd.DataFrame:
    """
    Sample a deterministic subset from the test set.
    
    Args:
        df: Full test dataset
        max_examples: Maximum number of examples to sample
        seed: Random seed for reproducibility
        stratify_by: Optional column name to stratify sampling by (preserves distribution)
    
    Returns:
        Sampled DataFrame
    """
    if len(df) <= max_examples:
        return df.copy()
    
    rng = np.random.default_rng(seed)
    
    if stratify_by and stratify_by in df.columns:
        # Stratified sampling to preserve category distribution
        return _stratified_sample(df, max_examples, stratify_by, rng)
    
    # If stratify_by refers to a metadata field
    if stratify_by and "metadata" in df.columns:
        # Try to extract the field from metadata
        try:
            df = df.copy()
            df["_stratify_col"] = df["metadata"].apply(
                lambda m: m.get(stratify_by) if isinstance(m, dict) else None
            )
            if df["_stratify_col"].notna().any():
                result = _stratified_sample(df, max_examples, "_stratify_col", rng)
                return result.drop(columns=["_stratify_col"])
        except Exception:
            pass
    
    # Simple random sampling
    indices = rng.choice(len(df), size=max_examples, replace=False)
    return df.iloc[sorted(indices)].copy()


def _stratified_sample(
    df: pd.DataFrame,
    max_examples: int,
    stratify_col: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Perform stratified sampling preserving distribution of stratify_col."""
    # Get value counts and compute proportions
    value_counts = df[stratify_col].value_counts()
    total = len(df)
    
    sampled_indices = []
    
    for value, count in value_counts.items():
        # Calculate proportional allocation
        n_samples = max(1, int(round(count / total * max_examples)))
        
        # Get indices for this stratum
        stratum_indices = df[df[stratify_col] == value].index.tolist()
        
        # Sample from this stratum
        if len(stratum_indices) <= n_samples:
            sampled_indices.extend(stratum_indices)
        else:
            chosen = rng.choice(stratum_indices, size=n_samples, replace=False)
            sampled_indices.extend(chosen.tolist())
    
    # If we ended up with too many due to rounding, trim
    if len(sampled_indices) > max_examples:
        sampled_indices = rng.choice(
            sampled_indices, size=max_examples, replace=False
        ).tolist()
    
    return df.loc[sampled_indices].copy()


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Save a list of dictionaries to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
