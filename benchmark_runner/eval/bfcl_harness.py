"""Delegate BFCL evaluation to the official bfcl-eval harness.

Requires: pip install bfcl-eval soundfile

The official harness uses model-specific handlers for prompt formatting
and output parsing (e.g. Llama's chat template with special tokens,
<|python_tag|> stripping, semicolon-separated call parsing).

This module wraps `bfcl generate` + `bfcl evaluate` as subprocess calls,
configuring the OpenAI-compatible endpoint via environment variables.
"""

from __future__ import annotations

import csv
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Map our provider names to BFCL's expected env vars
_PROVIDER_BASE_URLS: dict[str, str] = {
    "fireworks": "https://api.fireworks.ai/inference/v1",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "together": "https://api.together.xyz/v1",
}

# Ungated tokenizer mirrors for gated models
_TOKENIZER_MIRRORS: dict[str, str] = {
    "meta-llama/Llama-3.1-8B-Instruct": "unsloth/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct": "unsloth/Llama-3.3-70B-Instruct",
}


def _find_bfcl_binary() -> str:
    """Find the bfcl binary, preferring the .venv-bfcl venv if it exists."""
    # Check for dedicated BFCL venv
    project_root = Path(__file__).resolve().parent.parent.parent
    bfcl_venv = project_root / ".venv-bfcl" / "bin" / "bfcl"
    if bfcl_venv.exists():
        return str(bfcl_venv)

    # Fall back to current env
    from shutil import which
    bfcl = which("bfcl")
    if bfcl:
        return bfcl

    raise FileNotFoundError(
        "bfcl not found. Install with: uv venv .venv-bfcl --python 3.12 && "
        "uv pip install --python .venv-bfcl/bin/python bfcl-eval soundfile"
    )


def run_bfcl_evaluation(
    model: str,
    test_categories: list[str] | None = None,
    provider: str | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
    output_dir: Path | None = None,
    num_threads: int = 5,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Run BFCL evaluation using the official harness.

    Args:
        model: HuggingFace model ID (e.g. "meta-llama/Llama-3.1-8B-Instruct")
        test_categories: BFCL test categories (default: all non-live + live)
        provider: Inference provider name for base URL resolution
        api_key: API key for the inference provider
        api_url: Override base URL for the inference endpoint
        output_dir: Directory for BFCL results
        num_threads: Concurrent generation threads
        hf_token: HuggingFace token for gated model tokenizers

    Returns:
        Dict with category scores and overall accuracy.
    """
    bfcl = _find_bfcl_binary()
    project_root = output_dir or Path("./artifacts/bfcl_official")
    project_root.mkdir(parents=True, exist_ok=True)

    if test_categories is None:
        test_categories = [
            "simple_python", "multiple", "parallel", "parallel_multiple",
            "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
        ]

    env = {**os.environ}
    env["BFCL_PROJECT_ROOT"] = str(project_root)

    # Configure inference endpoint
    if api_url:
        env["REMOTE_OPENAI_BASE_URL"] = api_url
    elif provider and provider in _PROVIDER_BASE_URLS:
        env["REMOTE_OPENAI_BASE_URL"] = _PROVIDER_BASE_URLS[provider]

    if api_key:
        env["REMOTE_OPENAI_API_KEY"] = api_key

    # Use ungated tokenizer mirror if available
    tokenizer = _TOKENIZER_MIRRORS.get(model, model)
    env["REMOTE_OPENAI_TOKENIZER_PATH"] = tokenizer

    if hf_token:
        env["HF_TOKEN"] = hf_token

    categories_str = ",".join(test_categories)

    # Step 1: Generate
    logger.info("BFCL generate: model=%s categories=%s", model, categories_str)
    gen_cmd = [
        bfcl, "generate",
        "--model", model,
        "--test-category", categories_str,
        "--skip-server-setup",
        "--num-threads", str(num_threads),
    ]
    result = subprocess.run(gen_cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("BFCL generate failed:\n%s", result.stderr[-2000:])
        raise RuntimeError(f"BFCL generate failed: {result.stderr[-500:]}")
    logger.info("BFCL generate complete")

    # Step 2: Evaluate
    logger.info("BFCL evaluate: model=%s", model)
    eval_cmd = [
        bfcl, "evaluate",
        "--model", model,
        "--test-category", categories_str,
    ]
    result = subprocess.run(eval_cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("BFCL evaluate failed:\n%s", result.stderr[-2000:])
        raise RuntimeError(f"BFCL evaluate failed: {result.stderr[-500:]}")
    logger.info("BFCL evaluate complete")

    # Step 3: Parse results
    return _parse_bfcl_scores(project_root, model)


def _parse_bfcl_scores(project_root: Path, model: str) -> dict[str, Any]:
    """Parse BFCL score CSVs into a result dict."""
    scores: dict[str, Any] = {}
    model_key = model.replace("/", "_")

    for csv_name in ["data_overall.csv", "data_live.csv", "data_non_live.csv"]:
        csv_path = project_root / "score" / csv_name
        if not csv_path.exists():
            continue

        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if model_key in row.get("Model", ""):
                    scores[csv_name.replace(".csv", "")] = {
                        k: v for k, v in row.items() if v and v != "N/A"
                    }
                    break

    return scores
