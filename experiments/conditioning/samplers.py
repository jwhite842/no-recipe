"""Example selection strategies for few-shot conditioning experiments.

All samplers share the same interface:
    select_examples(rows, k, bench, spec, **kwargs) -> list[dict]

Strategies:
  A) Random Sampling          – baseline anchor
  B) Label-Based Stratified   – proportional stratified sampling across ground-truth labels
                                 (classification benchmarks only)
  C) Embedding-Space Coverage – farthest-point sampling in Euclidean embedding space
  D) Difficulty-Based         – three variants using model surprisal (mean NLL):
       D1) Hard   – weighted toward high-surprisal examples (hard-example mining)
       D2) Easy   – weighted toward low-surprisal examples (curriculum-style)
       D3) Stratified – equal sampling across difficulty terciles (balanced coverage)
  E) Uncertainty-Guided       – select examples the model is least confident on
  F) Adversarial Guided       – select examples the model gets wrong
"""

import asyncio
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI

NO_RECIPE_DIR = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = NO_RECIPE_DIR / "artifacts" / "conditioning_examples"


def _embedding_cache_path(bench: str) -> Path:
    return ARTIFACTS_DIR / "embeddings" / f"{bench}.npy"


# ═════════════════════════════════════════════════════════════════════════
# (A) Random Sampling
# ═════════════════════════════════════════════════════════════════════════

def select_random(rows: list[dict], k: int, **_kwargs) -> list[dict]:
    return random.sample(rows, min(k, len(rows)))


# ═════════════════════════════════════════════════════════════════════════
# (B) Label-Based Stratified Sampling
# ═════════════════════════════════════════════════════════════════════════


def select_taxonomical(
    rows: list[dict], k: int, bench: str, spec: dict, **_kwargs
) -> list[dict]:
    """Proportional stratified sampling across ground-truth labels.

    Only applicable to classification benchmarks (requires a "label" field).
    Slots are allocated proportionally to label frequency using
    largest-remainder rounding, then filled by uniform random draws
    within each label group.
    """
    if spec.get("type") != "classification":
        raise ValueError(
            f"Label-based taxonomical sampling requires a classification "
            f"benchmark, but {bench} has type={spec.get('type')!r}"
        )

    by_label: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_label[row.get("label", "<NONE>")].append(i)

    n = len(rows)
    labels = list(by_label.keys())

    # Proportional allocation with largest-remainder rounding
    raw_alloc = {lbl: k * len(by_label[lbl]) / n for lbl in labels}
    floor_alloc = {lbl: int(raw_alloc[lbl]) for lbl in labels}
    remainders = {lbl: raw_alloc[lbl] - floor_alloc[lbl] for lbl in labels}

    leftover = k - sum(floor_alloc.values())
    for lbl in sorted(labels, key=lambda l: remainders[l], reverse=True)[:leftover]:
        floor_alloc[lbl] += 1

    selected_idx: list[int] = []
    for lbl in labels:
        count = min(floor_alloc[lbl], len(by_label[lbl]))
        if count > 0:
            selected_idx.extend(random.sample(by_label[lbl], count))

    return [rows[i] for i in selected_idx[:k]]


# ═════════════════════════════════════════════════════════════════════════
# (C) Embedding-Space Coverage
# ═════════════════════════════════════════════════════════════════════════

def _row_to_text(row: dict, spec: dict) -> str:
    """Extract the primary text content from a training row for embedding."""
    btype = spec["type"]
    if btype in ("classification", "ner"):
        return row.get("text", "")
    if btype == "extraction":
        return row.get("input", "")
    if "messages" in row:
        parts = [m["content"] for m in row["messages"] if m["role"] in ("user", "assistant")]
        return " ".join(parts)
    return row.get("input", row.get("text", json.dumps(row)))


async def compute_embeddings(
    rows: list[dict],
    spec: dict,
    bench: str,
    api_key: str | None = None,
) -> np.ndarray:
    """Compute and cache sentence embeddings via OpenAI text-embedding-3-small."""
    cache_path = _embedding_cache_path(bench)
    if cache_path.exists():
        return np.load(cache_path)

    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("OPENAI_API_KEY required for embedding computation")

    client = AsyncOpenAI(api_key=key)
    texts = [_row_to_text(r, spec) for r in rows]
    texts = [t[:8000] if t else " " for t in texts]

    batch_size = 100
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = await client.embeddings.create(
            model="text-embedding-3-small",
            input=batch,
        )
        all_embeddings.extend([e.embedding for e in resp.data])
        print(f"    Embeddings: {min(i + batch_size, len(texts))}/{len(texts)}")

    embeddings = np.array(all_embeddings, dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings)
    return embeddings


def _farthest_point_sampling(embeddings: np.ndarray, k: int) -> list[int]:
    """Farthest-point sampling using Euclidean distance.

    Seeded from a random point (reproducible via the global numpy RNG).
    """
    n = len(embeddings)
    if k >= n:
        return list(range(n))

    selected = [int(np.random.randint(n))]
    min_distances = np.full(n, np.inf)

    for _ in range(k - 1):
        last = embeddings[selected[-1]]
        dist = np.linalg.norm(embeddings - last, axis=1)
        min_distances = np.minimum(min_distances, dist)
        for idx in selected:
            min_distances[idx] = -1.0
        next_idx = int(np.argmax(min_distances))
        selected.append(next_idx)

    return selected


def select_embedding_coverage(
    rows: list[dict],
    k: int,
    bench: str,
    spec: dict,
    embeddings: np.ndarray | None = None,
    **_kwargs,
) -> list[dict]:
    """Select k examples via farthest-point sampling in embedding space.

    Reproducible when the global numpy RNG is seeded.  Embeddings must be
    pre-computed and passed in, or loaded from cache.
    """
    if embeddings is None:
        cache_path = _embedding_cache_path(bench)
        if not cache_path.exists():
            raise RuntimeError(
                f"Embeddings not found for {bench}. "
                f"Call compute_embeddings() first."
            )
        embeddings = np.load(cache_path)

    indices = _farthest_point_sampling(embeddings, k)
    return [rows[i] for i in indices]


# ═════════════════════════════════════════════════════════════════════════
# (D) Difficulty-Based Sampling
# ═════════════════════════════════════════════════════════════════════════

def _difficulty_cache_path(bench: str) -> Path:
    return ARTIFACTS_DIR / "difficulty" / f"{bench}.json"


async def _score_difficulty_one(
    client: AsyncOpenAI,
    model: str,
    row: dict,
    bench: str,
    spec: dict,
    sem: asyncio.Semaphore,
    labels: list[str] | None = None,
) -> float:
    """Difficulty = mean negative log-prob of the model's zero-shot output
    (model surprisal).  Higher values indicate harder examples.
    Requires a provider that returns logprobs.
    Falls back to 0.5 if logprobs are unavailable.
    """
    btype = spec["type"]

    if btype in ("classification", "ner"):
        text = row.get("text", "")
    elif btype == "extraction":
        text = row.get("input", "")
    elif "messages" in row:
        text = next(
            (m["content"] for m in row["messages"] if m["role"] == "user"), ""
        )
    else:
        text = row.get("input", "")

    if btype == "classification" and labels:
        prompt = (
            f"Classify into exactly one label.\n"
            f"Labels: {', '.join(labels)}\n\n"
            f"Input: {text[:4000]}\n\n"
            f"Respond with only the label."
        )
    else:
        task_desc = spec.get("task_system", spec.get("system", "Answer concisely."))
        prompt = f"{task_desc}\n\nInput: {text[:4000]}"

    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Answer concisely."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=256,
                logprobs=True,
                top_logprobs=5,
            )

            lp = resp.choices[0].logprobs
            if lp and lp.content:
                token_lps = [t.logprob for t in lp.content]
                return -sum(token_lps) / len(token_lps)

            return 0.5
        except Exception:
            return 0.5


async def compute_difficulty_scores(
    rows: list[dict],
    bench: str,
    spec: dict,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> list[float]:
    """Score all training rows by difficulty (model surprisal), with caching.

    Uses mean negative log-probability of the model's zero-shot output
    tokens as the difficulty signal.  Examples that are harder for the model
    to generate are scored highest.  Requires a model/provider that supports
    logprobs.
    """
    cache_path = _difficulty_cache_path(bench)
    if cache_path.exists():
        with open(cache_path) as f:
            return json.load(f)

    if model is None:
        raise ValueError("model must be specified for difficulty scoring")

    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("API key required for difficulty scoring")

    labels = None
    if spec["type"] == "classification":
        labels = sorted({r.get("label", "") for r in rows if "label" in r})

    client_kwargs: dict = {"api_key": key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = AsyncOpenAI(**client_kwargs)
    sem = asyncio.Semaphore(30)

    print(f"    Computing difficulty scores for {bench} ({len(rows)} rows, model={model})...")
    tasks = [
        _score_difficulty_one(client, model, r, bench, spec, sem, labels=labels)
        for r in rows
    ]
    scores = await asyncio.gather(*tasks)
    scores = list(scores)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(scores, f)

    return scores


def _load_difficulty_scores(bench: str) -> list[float]:
    cache_path = _difficulty_cache_path(bench)
    if not cache_path.exists():
        raise RuntimeError(
            f"Difficulty scores not found for {bench}. "
            f"Call compute_difficulty_scores() first."
        )
    with open(cache_path) as f:
        return json.load(f)


def select_difficulty_hard(
    rows: list[dict], k: int, bench: str, spec: dict, **_kwargs
) -> list[dict]:
    """Sample k examples weighted toward high difficulty (model surprisal).

    Harder examples are more likely to be selected, but the set varies
    across calls to provide per-prompt diversity.
    """
    scores = _load_difficulty_scores(bench)
    indices = _weighted_sample_indices(scores, k)
    return [rows[i] for i in indices]


def select_difficulty_easy(
    rows: list[dict], k: int, bench: str, spec: dict, **_kwargs
) -> list[dict]:
    """Sample k examples weighted toward low difficulty (model surprisal).

    Easier examples are more likely to be selected — the inverse of
    hard-example mining and closer to classical curriculum learning.
    """
    scores = _load_difficulty_scores(bench)
    max_s = max(scores) + 1e-6
    inverted = [max_s - s for s in scores]
    indices = _weighted_sample_indices(inverted, k)
    return [rows[i] for i in indices]


def select_difficulty_stratified(
    rows: list[dict], k: int, bench: str, spec: dict, **_kwargs
) -> list[dict]:
    """Sample k examples equally across difficulty terciles.

    Splits the pool into easy / medium / hard bins by score rank,
    then draws uniformly within each bin.  Ensures balanced difficulty
    coverage regardless of the score distribution's shape.
    """
    scores = _load_difficulty_scores(bench)

    ranked = sorted(range(len(scores)), key=lambda i: scores[i])
    n = len(ranked)
    terciles = [
        ranked[: n // 3],
        ranked[n // 3 : 2 * n // 3],
        ranked[2 * n // 3 :],
    ]

    per_bin = max(1, k // 3)
    remainder = k - per_bin * 3

    selected: list[int] = []
    for ti, bin_indices in enumerate(terciles):
        draw = per_bin + (1 if ti < remainder else 0)
        draw = min(draw, len(bin_indices))
        selected.extend(random.sample(bin_indices, draw))

    return [rows[i] for i in selected[:k]]


# ═════════════════════════════════════════════════════════════════════════
# (E) Uncertainty-Guided Sampling
# ═════════════════════════════════════════════════════════════════════════

def _uncertainty_cache_path(bench: str) -> Path:
    return ARTIFACTS_DIR / "uncertainty" / f"{bench}.json"


_UNCERTAINTY_N_SAMPLES = 5


async def _score_uncertainty_one(
    client: AsyncOpenAI,
    model: str,
    row: dict,
    spec: dict,
    sem: asyncio.Semaphore,
) -> float:
    """Score uncertainty via multi-sample disagreement.

    Runs N_SAMPLES independent completions at temperature=0.7 and measures
    how many unique answers are produced.  Returns 0.0 (full agreement,
    low uncertainty) to 1.0 (all different, high uncertainty).
    """
    btype = spec["type"]
    task_system = spec.get("task_system", spec.get("system", "Answer concisely."))

    if btype in ("classification", "ner"):
        text = row.get("text", "")
    elif btype == "extraction":
        text = row.get("input", "")
    elif "messages" in row:
        text = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
    else:
        text = row.get("input", "")

    async with sem:
        answers: list[str] = []
        try:
            for _ in range(_UNCERTAINTY_N_SAMPLES):
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": task_system},
                        {"role": "user", "content": text[:4000]},
                    ],
                    temperature=0.7,
                    max_tokens=256,
                )
                answers.append(
                    (resp.choices[0].message.content or "").strip().lower()
                )
        except Exception:
            return 0.5

    unique = len(set(answers))
    return (unique - 1) / max(_UNCERTAINTY_N_SAMPLES - 1, 1)


async def compute_uncertainty_scores(
    rows: list[dict],
    bench: str,
    spec: dict,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> list[float]:
    """Score all training rows by model uncertainty, with caching.

    Uses multi-sample disagreement: runs N completions at T=0.7 and
    measures the fraction of unique answers.  0 = full agreement (low
    uncertainty), 1 = all different (high uncertainty).
    """
    cache_path = _uncertainty_cache_path(bench)
    if cache_path.exists():
        with open(cache_path) as f:
            return json.load(f)

    if model is None:
        raise ValueError("model must be specified for uncertainty scoring")

    key = api_key or os.getenv("FIREWORKS_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    if not key:
        raise RuntimeError("API key required for uncertainty scoring")

    client_kwargs: dict = {"api_key": key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = AsyncOpenAI(**client_kwargs)
    sem = asyncio.Semaphore(30)

    print(f"    Computing uncertainty scores for {bench} ({len(rows)} rows, model={model})...")
    tasks = [_score_uncertainty_one(client, model, r, spec, sem) for r in rows]
    scores = await asyncio.gather(*tasks)
    scores = list(scores)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(scores, f)

    return scores


def _weighted_sample_indices(
    scores: list[float], k: int, *, min_weight: float = 1e-6,
) -> list[int]:
    """Sample k indices without replacement, weighted by scores."""
    weights = np.array([max(s, min_weight) for s in scores])
    weights /= weights.sum()
    n = min(k, len(weights))
    return list(np.random.choice(len(weights), size=n, replace=False, p=weights))


def select_uncertainty_guided(
    rows: list[dict],
    k: int,
    bench: str,
    spec: dict,
    uncertainty_scores: list[float] | None = None,
    **_kwargs,
) -> list[dict]:
    """Sample k examples weighted by uncertainty score.

    Higher-uncertainty examples are more likely to be selected, but the
    set varies across calls to provide per-prompt diversity.
    """
    if uncertainty_scores is None:
        cache_path = _uncertainty_cache_path(bench)
        if not cache_path.exists():
            raise RuntimeError(
                f"Uncertainty scores not found for {bench}. "
                f"Call compute_uncertainty_scores() first."
            )
        with open(cache_path) as f:
            uncertainty_scores = json.load(f)

    indices = _weighted_sample_indices(uncertainty_scores, k)
    return [rows[i] for i in indices]


# ═════════════════════════════════════════════════════════════════════════
# (F) Adversarial Guided Sampling
# ═════════════════════════════════════════════════════════════════════════

def _adversarial_cache_path(bench: str) -> Path:
    return ARTIFACTS_DIR / "adversarial" / f"{bench}.json"


async def _embed_text(client: AsyncOpenAI, text: str) -> np.ndarray | None:
    """Embed a single text for adversarial similarity comparison."""
    try:
        resp = await client.embeddings.create(
            model="text-embedding-3-small",
            input=[text[:8000]],
        )
        return np.array(resp.data[0].embedding, dtype=np.float32)
    except Exception:
        return None


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


async def _score_adversarial_one(
    client: AsyncOpenAI,
    embed_client: AsyncOpenAI,
    model: str,
    row: dict,
    bench: str,
    spec: dict,
    sem: asyncio.Semaphore,
    labels: list[str] | None = None,
) -> float:
    """Run zero-shot, compare to gold, return error score (higher = harder)."""
    btype = spec["type"]

    if btype in ("classification", "ner"):
        text = row.get("text", "")
        gold = row.get("label", row.get("entities", ""))
    elif btype == "extraction":
        text = row.get("input", "")
        gold = row.get("expected", "")
    elif "messages" in row:
        text = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
        gold = next((m["content"] for m in row["messages"] if m["role"] == "assistant"), "")
    else:
        text = row.get("input", "")
        gold = row.get("output", row.get("expected", ""))

    gold_str = json.dumps(gold) if not isinstance(gold, str) else gold

    if btype == "classification" and labels:
        prompt = (
            f"Classify the following input into exactly one label.\n"
            f"Labels: {', '.join(labels)}\n\n"
            f"Input: {text[:4000]}\n\n"
            f"Respond with only the label, nothing else."
        )
    else:
        task_desc = spec.get("task_system", spec.get("system", ""))
        prompt = f"Task: {task_desc}\n\nInput: {text[:4000]}\n\nProvide your answer."

    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "Answer the task concisely."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=512,
            )
            prediction = resp.choices[0].message.content or ""

            if btype == "classification":
                gold_lower = gold_str.strip().lower()
                pred_lower = prediction.strip().lower()
                is_correct = pred_lower == gold_lower
                if not is_correct and labels:
                    matched = [l for l in labels if l.lower() in pred_lower]
                    is_correct = len(matched) == 1 and matched[0].lower() == gold_lower
                return 0.0 if is_correct else 1.0

            gold_emb = await _embed_text(embed_client, gold_str)
            pred_emb = await _embed_text(embed_client, prediction)
            if gold_emb is None or pred_emb is None:
                return 0.5
            similarity = _cosine_similarity(gold_emb, pred_emb)
            return 1.0 - max(0.0, similarity)
        except Exception:
            return 0.5


async def compute_adversarial_scores(
    rows: list[dict],
    bench: str,
    spec: dict,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> list[float]:
    """Score all training rows by adversarial difficulty, with caching.

    Runs zero-shot inference, compares to gold, and returns an error
    score (0 = correct, 1 = wrong).  For classification, uses exact
    label match; for other tasks, uses 1 - cosine(gold_emb, pred_emb).
    """
    cache_path = _adversarial_cache_path(bench)
    if cache_path.exists():
        with open(cache_path) as f:
            return json.load(f)

    if model is None:
        raise ValueError("model must be specified for adversarial scoring")

    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("OPENAI_API_KEY required for adversarial scoring")

    labels = None
    if spec["type"] == "classification":
        labels = sorted({r.get("label", "") for r in rows if "label" in r})

    openai_key = os.getenv("OPENAI_API_KEY", key)
    client_kwargs: dict = {"api_key": key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = AsyncOpenAI(**client_kwargs)
    embed_client = AsyncOpenAI(api_key=openai_key)
    sem = asyncio.Semaphore(30)

    print(f"    Computing adversarial scores for {bench} ({len(rows)} rows, model={model})...")
    tasks = [
        _score_adversarial_one(client, embed_client, model, r, bench, spec, sem, labels=labels)
        for r in rows
    ]
    scores = await asyncio.gather(*tasks)
    scores = list(scores)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(scores, f)

    return scores


def select_adversarial(
    rows: list[dict],
    k: int,
    bench: str,
    spec: dict,
    adversarial_scores: list[float] | None = None,
    **_kwargs,
) -> list[dict]:
    """Sample k examples weighted by adversarial error score.

    Higher-error examples are more likely to be selected, but the
    set varies across calls to provide per-prompt diversity.
    """
    if adversarial_scores is None:
        cache_path = _adversarial_cache_path(bench)
        if not cache_path.exists():
            raise RuntimeError(
                f"Adversarial scores not found for {bench}. "
                f"Call compute_adversarial_scores() first."
            )
        with open(cache_path) as f:
            adversarial_scores = json.load(f)

    indices = _weighted_sample_indices(adversarial_scores, k)
    return [rows[i] for i in indices]


# ═════════════════════════════════════════════════════════════════════════
# (G) IFD-Based Sampling (Li et al., NAACL 2024 "Cherry LLM")
# ═════════════════════════════════════════════════════════════════════════

def _ifd_cache_path(bench: str) -> Path:
    return ARTIFACTS_DIR / "ifd" / f"{bench}.json"


async def _score_ifd_one(
    client: AsyncOpenAI,
    model: str,
    row: dict,
    bench: str,
    spec: dict,
    sem: asyncio.Semaphore,
) -> float:
    """IFD score for one example.

    IFD = NLL(output | instruction) / NLL(output | generic_prompt)

    Both quantities are estimated as the mean negative log-prob of the
    output tokens: conditioned on the full instruction vs. a generic
    "Generate a response." prompt.

    Higher IFD → output is much harder to produce when conditioned on the
    instruction than in isolation, which indicates a more informative
    instruction-following pair.
    """
    btype = spec["type"]

    # Extract instruction and output text from the row
    if btype in ("classification", "ner"):
        instruction = row.get("text", "")
        output = str(row.get("label", row.get("entities", "")))
    elif btype == "extraction":
        instruction = row.get("input", "")
        output = row.get("expected", "")
    elif "messages" in row:
        msgs = row["messages"]
        instruction = next(
            (m["content"] for m in msgs if m["role"] == "user"), ""
        )
        output = next(
            (m["content"] for m in msgs if m["role"] == "assistant"), ""
        )
    else:
        instruction = row.get("input", "")
        output = row.get("output", row.get("expected", ""))

    if not output or not output.strip():
        return 1.0  # neutral score if no output

    async def _mean_nll(system_content: str, user_content: str) -> float:
        """Get mean NLL of *output* tokens when appended as assistant turn."""
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": user_content[:4000]},
                    {"role": "assistant", "content": output[:2000]},
                ],
                temperature=0.0,
                max_tokens=1,
                logprobs=True,
                top_logprobs=1,
                # Requesting logprobs on the assistant turn via echo-style:
                # Some providers support returning logprobs for the full
                # completion including the injected assistant content.
                # We request a 1-token completion so most tokens come from
                # the injected assistant turn.
            )
            lp = resp.choices[0].logprobs
            if lp and lp.content:
                token_lps = [t.logprob for t in lp.content]
                if token_lps:
                    return -sum(token_lps) / len(token_lps)
            return 1.0
        except Exception:
            return 1.0

    async with sem:
        # Conditioned NLL: model sees the instruction
        cond_nll = await _mean_nll(
            "Follow the given instruction carefully.",
            f"Instruction: {instruction[:4000]}\n\nResponse: {output[:2000]}",
        )
        # Unconditioned NLL: model gets only a generic prompt
        uncond_nll = await _mean_nll(
            "Generate a response.",
            f"Response: {output[:2000]}",
        )

    # Avoid division by zero; if unconditioned is 0 fall back to neutral
    if uncond_nll < 1e-9:
        return 1.0
    return cond_nll / uncond_nll


async def compute_ifd_scores(
    rows: list[dict],
    bench: str,
    spec: dict,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> list[float]:
    """Score all pool examples by IFD, with caching.

    Signature matches compute_difficulty_scores so the call site in
    few_shot.py is symmetric.
    """
    cache_path = _ifd_cache_path(bench)
    if cache_path.exists():
        with open(cache_path) as f:
            return json.load(f)

    if model is None:
        raise ValueError("model must be specified for IFD scoring")

    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        raise RuntimeError("API key required for IFD scoring")

    client_kwargs: dict = {"api_key": key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = AsyncOpenAI(**client_kwargs)
    sem = asyncio.Semaphore(30)

    print(f"    Computing IFD scores for {bench} ({len(rows)} rows, model={model})...")
    tasks = [
        _score_ifd_one(client, model, r, bench, spec, sem)
        for r in rows
    ]
    scores = await asyncio.gather(*tasks)
    scores = list(scores)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(scores, f)

    return scores


def _load_ifd_scores(bench: str) -> list[float]:
    cache_path = _ifd_cache_path(bench)
    if not cache_path.exists():
        raise RuntimeError(
            f"IFD scores not found for {bench}. "
            f"Call compute_ifd_scores() first."
        )
    with open(cache_path) as f:
        return json.load(f)


def select_ifd(
    rows: list[dict],
    k: int,
    bench: str,
    spec: dict,
    **_kwargs,
) -> list[dict]:
    """Sample k examples weighted toward HIGH IFD scores.

    Higher IFD indicates the instruction provides more informative
    conditioning; biasing selection toward such examples follows the
    Cherry LLM insight that more informative pairs make better few-shot
    demonstrations.
    """
    scores = _load_ifd_scores(bench)
    indices = _weighted_sample_indices(scores, k)
    return [rows[i] for i in indices]


# ═════════════════════════════════════════════════════════════════════════
# Registry
# ═════════════════════════════════════════════════════════════════════════

SAMPLERS = {
    "random": select_random,
    "taxonomical": select_taxonomical,
    "embedding": select_embedding_coverage,
    "difficulty_hard": select_difficulty_hard,
    "difficulty_easy": select_difficulty_easy,
    "difficulty_stratified": select_difficulty_stratified,
    "uncertainty": select_uncertainty_guided,
    "adversarial": select_adversarial,
    "ifd": select_ifd,
}
