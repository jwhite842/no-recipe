from __future__ import annotations

import random
import re
from functools import lru_cache

WIKIPEDIA_STREAM_LIMIT = 10_000


def _clean_text(raw: str, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", raw).strip()
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rsplit(" ", 1)[0].strip()
    return clipped or text[:max_chars].strip()


@lru_cache(maxsize=1)
def _load_wikipedia_pool() -> list[dict[str, str]]:
    from datasets import load_dataset

    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        streaming=True,
    )
    rows: list[dict[str, str]] = []
    for row in dataset.take(WIKIPEDIA_STREAM_LIMIT):
        title = str(row.get("title") or "").strip()
        text = _clean_text(str(row.get("text") or ""), max_chars=1400)
        if not title or not text:
            continue
        rows.append({"title": title, "text": text})
    if not rows:
        raise ValueError("Wikipedia helper loaded no usable article rows.")
    return rows


def build_wikipedia_contexts(
    *,
    count: int,
    seed: int,
    max_chars: int = 900,
) -> list[str]:
    if count <= 0:
        return []

    pool = _load_wikipedia_pool()
    rng = random.Random(seed)
    contexts: list[str] = []

    for _ in range(count):
        article = pool[rng.randrange(len(pool))]
        snippet = _clean_text(article["text"], max_chars=max_chars)
        contexts.append(
            "Background context from a random Wikipedia article "
            "Make your example related to the article:\n"
            f"Title: {article['title']}\n"
            f"Snippet: {snippet}"
        )

    return contexts
