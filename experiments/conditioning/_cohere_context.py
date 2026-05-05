"""Semantic Wikipedia context retrieval using Cohere embeddings.

Streams the first 1M English Wikipedia paragraphs from the pre-embedded
Cohere/wikipedia-2023-11-embed-multilingual-v3 HuggingFace dataset and
caches them locally.  On subsequent runs the cache is loaded instantly
via memory-mapped numpy arrays.

The task description is embedded once via the Cohere API, then a dot-product
search over the cached 1M embeddings returns the top-K most relevant
Wikipedia paragraphs.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CACHE_DIR = _REPO_ROOT / ".cache" / "cohere_wiki_1m"
_EMBEDDING_MODEL = "embed-multilingual-v3.0"
_EMBEDDING_DIM = 1024
_DEFAULT_LIMIT = 1_000_000


def _clean_text(raw: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", raw).strip()
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rsplit(" ", 1)[0].strip()
    return clipped or text[:max_chars].strip()


def ensure_cohere_cache(
    cache_dir: Path | None = None,
    limit: int = _DEFAULT_LIMIT,
) -> Path:
    """Build the local cache if it doesn't exist. Returns the cache directory."""
    cache_dir = Path(cache_dir or _DEFAULT_CACHE_DIR)
    emb_path = cache_dir / "embeddings.npy"
    meta_path = cache_dir / "metadata.jsonl"

    if emb_path.exists() and meta_path.exists():
        logger.info("Cohere Wikipedia cache already exists at %s", cache_dir)
        return cache_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Building Cohere Wikipedia cache (%d docs) — this takes ~15-20 min on first run ...",
        limit,
    )

    from datasets import load_dataset

    hf_token = os.environ.get("HF_TOKEN")
    dataset = load_dataset(
        "Cohere/wikipedia-2023-11-embed-multilingual-v3",
        "en",
        split="train",
        streaming=True,
        token=hf_token,
    )

    embeddings = np.empty((limit, _EMBEDDING_DIM), dtype=np.float32)
    count = 0

    tmp_meta = meta_path.with_suffix(".tmp")
    with open(tmp_meta, "w", encoding="utf-8") as meta_f:
        for i, doc in enumerate(dataset):
            if i >= limit:
                break
            title = str(doc.get("title") or "").strip()
            text = str(doc.get("text") or "").strip()
            url = str(doc.get("url") or "").strip()
            emb = doc["emb"]

            if not title or not text:
                embeddings[i] = emb
                meta_f.write(json.dumps({"title": "", "text": "", "url": ""}) + "\n")
            else:
                embeddings[i] = emb
                meta_f.write(json.dumps({"title": title, "text": text, "url": url}, ensure_ascii=False) + "\n")

            count = i + 1
            if count % 50_000 == 0:
                logger.info("  cached %d / %d docs", count, limit)

    if count < limit:
        embeddings = embeddings[:count]

    tmp_emb = emb_path.with_suffix(".tmp.npy")
    np.save(tmp_emb, embeddings)
    tmp_emb.rename(emb_path)
    tmp_meta.rename(meta_path)

    logger.info("Cohere Wikipedia cache built: %d docs at %s", count, cache_dir)
    return cache_dir


def _load_embeddings(cache_dir: Path) -> np.ndarray:
    return np.load(cache_dir / "embeddings.npy", mmap_mode="r")


def _load_metadata_rows(cache_dir: Path, indices: list[int]) -> list[dict[str, str]]:
    """Load specific rows from the metadata JSONL by line index."""
    target_set = set(indices)
    results: dict[int, dict[str, str]] = {}
    with open(cache_dir / "metadata.jsonl", "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx in target_set:
                results[line_idx] = json.loads(line)
                if len(results) == len(target_set):
                    break
    return [results[i] for i in indices if i in results]


def search_cohere_wikipedia(
    query: str,
    k: int = 30,
    cache_dir: Path | None = None,
) -> list[dict]:
    """Embed *query* via Cohere and return the top-k Wikipedia paragraphs."""
    import cohere

    cache_dir = Path(cache_dir or _DEFAULT_CACHE_DIR)
    ensure_cohere_cache(cache_dir)

    api_key = os.environ.get("COHERE_API_KEY")
    if not api_key:
        raise ValueError("COHERE_API_KEY must be set for semantic Wikipedia search.")

    co = cohere.Client(api_key)
    response = co.embed(
        texts=[query],
        model=_EMBEDDING_MODEL,
        input_type="search_query",
    )
    query_emb = np.array(response.embeddings[0], dtype=np.float32)

    embeddings = _load_embeddings(cache_dir)
    scores = embeddings @ query_emb

    top_indices = np.argsort(scores)[::-1][:k].tolist()
    top_scores = scores[top_indices].tolist()
    docs = _load_metadata_rows(cache_dir, top_indices)

    results = []
    for doc, score in zip(docs, top_scores):
        results.append({**doc, "score": score})
    return results


def build_semantic_wikipedia_contexts(
    *,
    description: str,
    count: int,
    k: int = 30,
    max_chars: int = 900,
    cache_dir: Path | None = None,
) -> list[str]:
    """Return *count* context strings from the top-k semantically matched articles.

    Articles are cycled round-robin across the *count* generation requests.
    """
    if count <= 0:
        return []

    top_docs = search_cohere_wikipedia(description, k=k, cache_dir=cache_dir)
    top_docs = [d for d in top_docs if d.get("title") and d.get("text")]

    if not top_docs:
        logger.warning("Cohere semantic search returned no usable articles.")
        return [""] * count

    contexts: list[str] = []
    for i in range(count):
        doc = top_docs[i % len(top_docs)]
        snippet = _clean_text(doc["text"], max_chars=max_chars)
        contexts.append(
            "Background context from a semantically relevant Wikipedia article. "
            "Make your example related to the article:\n"
            f"Title: {doc['title']}\n"
            f"Snippet: {snippet}"
        )

    return contexts
