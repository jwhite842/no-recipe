"""Dataset distribution comparison metrics.

Ported from bench/benchmark/metrics.py and generalised to work with
any pair of datasets (not just "real" vs "synth").
"""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .metrics_cache import MetricsCache


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _js_divergence(p: dict[str, int], q: dict[str, int]) -> float:
    """Jensen-Shannon divergence between two label-frequency dicts."""
    all_keys = sorted(set(p) | set(q))
    p_total = sum(p.values()) or 1
    q_total = sum(q.values()) or 1
    p_vec = [p.get(k, 0) / p_total for k in all_keys]
    q_vec = [q.get(k, 0) / q_total for k in all_keys]
    m_vec = [(pi + qi) / 2 for pi, qi in zip(p_vec, q_vec)]

    def _kl(a: list[float], b: list[float]) -> float:
        return sum(ai * math.log(ai / bi) for ai, bi in zip(a, b) if ai > 0 and bi > 0)

    return (_kl(p_vec, m_vec) + _kl(q_vec, m_vec)) / 2


def _word_count_stats(texts: list[str]) -> dict[str, float]:
    lengths = [len(_tokenize(t)) for t in texts]
    if not lengths:
        return {"mean": 0, "median": 0, "std": 0, "min": 0, "max": 0}
    lengths.sort()
    n = len(lengths)
    mean = sum(lengths) / n
    median = lengths[n // 2] if n % 2 else (lengths[n // 2 - 1] + lengths[n // 2]) / 2
    var = sum((x - mean) ** 2 for x in lengths) / n
    return {
        "mean": round(mean, 2),
        "median": round(median, 2),
        "std": round(var ** 0.5, 2),
        "min": min(lengths),
        "max": max(lengths),
    }


def _vocab_stats(texts: list[str]) -> tuple[set[str], float]:
    all_tokens: list[str] = []
    for t in texts:
        all_tokens.extend(_tokenize(t))
    vocab = set(all_tokens)
    ttr = len(vocab) / len(all_tokens) if all_tokens else 0.0
    return vocab, ttr


_MAX_CHARS_PER_TEXT = 30_000  # ~7.5K tokens — stays under the 8192-token per-input limit of text-embedding-3-small

def _extract_texts(rows: list[dict], task_type: str) -> list[str]:
    """Pull the primary text field from each row, adapting to the task type."""
    texts: list[str] = []
    for r in rows:
        if task_type in ("ner", "classification", "extraction"):
            if "text" in r:
                texts.append(_to_str(r["text"]))
            elif "input" in r:
                texts.append(_to_str(r["input"]))
        else:
            msgs = r.get("messages", [])
            if msgs:
                texts.append(" ".join(m.get("content", "") for m in msgs))
            elif "text" in r:
                texts.append(_to_str(r["text"]))
            elif "input" in r:
                texts.append(_to_str(r["input"]))
    return [t[:_MAX_CHARS_PER_TEXT] for t in texts]


def _to_str(value: Any) -> str:
    """Coerce a value to a string; join lists with a space."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)


def _build_openai_client() -> Any:
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY must be set to compute embedding metrics.")
    return OpenAI(api_key=api_key)


def _fetch_openai_embeddings(
    texts: list[str],
    model: str,
    client: Any,
) -> dict[str, Any]:
    import numpy as np

    response = client.embeddings.create(model=model, input=texts)
    results: dict[str, Any] = {}
    for text, item in zip(texts, response.data):
        results[text] = np.asarray(item.embedding, dtype=np.float32)
    return results


def _token_aware_batches(
    texts: list[str], max_tokens: int = 250_000, chars_per_token: float = 4.0
) -> list[list[str]]:
    """Split *texts* into batches that stay under *max_tokens* (estimated)."""
    batches: list[list[str]] = []
    current_batch: list[str] = []
    current_tokens = 0
    for text in texts:
        est_tokens = int(len(text) / chars_per_token) + 1
        if current_batch and current_tokens + est_tokens > max_tokens:
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0
        current_batch.append(text)
        current_tokens += est_tokens
    if current_batch:
        batches.append(current_batch)
    return batches


def _get_embeddings(
    texts: list[str],
    model: str,
    cache_path: str | Path | None = None,
) -> Any:
    import numpy as np

    unique_texts = list(dict.fromkeys(texts))
    cache = MetricsCache(cache_path)
    try:
        cached, missing = cache.load_embeddings(unique_texts, model)
        if missing:
            client = _build_openai_client()
            for batch in _token_aware_batches(missing, max_tokens=250_000):
                fetched = _fetch_openai_embeddings(batch, model=model, client=client)
                cache.store_embeddings(model=model, embeddings=fetched)
                cached.update(fetched)
    finally:
        cache.close()

    return np.vstack([cached[text] for text in texts]) if texts else np.zeros((0, 0), dtype=np.float32)


def _nearest_neighbor_distance_stats(reference_embeddings: Any, candidate_embeddings: Any) -> dict[str, float]:
    import numpy as np

    if len(reference_embeddings) == 0 or len(candidate_embeddings) == 0:
        return {
            "max_min_distance": 0.0,
            "mean_min_distance": 0.0,
            "median_min_distance": 0.0,
            "p90_min_distance": 0.0,
            "min_min_distance": 0.0,
        }

    ref = np.asarray(reference_embeddings, dtype=np.float32)
    cand = np.asarray(candidate_embeddings, dtype=np.float32)

    ref_norm = ref / np.clip(np.linalg.norm(ref, axis=1, keepdims=True), 1e-12, None)
    cand_norm = cand / np.clip(np.linalg.norm(cand, axis=1, keepdims=True), 1e-12, None)

    min_distances = []
    batch_size = 1024
    for start in range(0, ref_norm.shape[0], batch_size):
        batch = ref_norm[start : start + batch_size]
        similarities = batch @ cand_norm.T
        closest = similarities.max(axis=1)
        min_distances.append(1.0 - closest)

    distances = np.concatenate(min_distances)
    return {
        "max_min_distance": round(float(distances.max()), 6),
        "mean_min_distance": round(float(distances.mean()), 6),
        "median_min_distance": round(float(np.median(distances)), 6),
        "p90_min_distance": round(float(np.percentile(distances, 90)), 6),
        "min_min_distance": round(float(distances.min()), 6),
    }


def _vendi_score(embeddings: Any) -> float:
    import numpy as np

    if len(embeddings) == 0:
        return 0.0

    vectors = np.asarray(embeddings, dtype=np.float32)
    norms = np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
    normalized = vectors / norms
    similarity = normalized @ normalized.T
    spectrum = np.linalg.eigvalsh(similarity / similarity.shape[0])
    spectrum = np.clip(spectrum, 0.0, None)
    total = float(spectrum.sum())
    if total <= 0:
        return 0.0
    spectrum = spectrum / total
    mask = spectrum > 0
    entropy = -float(np.sum(spectrum[mask] * np.log(spectrum[mask])))
    return round(float(math.exp(entropy)), 6)


def embedding_coverage_metrics(
    dataset_a: list[dict],
    dataset_b: list[dict],
    task_type: str = "generic",
    label_a: str = "A",
    label_b: str = "B",
    embedding_model: str = "text-embedding-3-small",
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    texts_a = _extract_texts(dataset_a, task_type)
    texts_b = _extract_texts(dataset_b, task_type)
    if not texts_a or not texts_b:
        return {
            "embedding_model": embedding_model,
            "distance_metric": "cosine_distance",
            "reference_label": label_a,
            "candidate_label": label_b,
            "reference_count": len(texts_a),
            "candidate_count": len(texts_b),
            "max_min_distance": 0.0,
            "mean_min_distance": 0.0,
            "median_min_distance": 0.0,
            "p90_min_distance": 0.0,
            "min_min_distance": 0.0,
            "vendi_score": 0.0,
        }

    ref_embeddings = _get_embeddings(texts_a, model=embedding_model, cache_path=cache_path)
    cand_embeddings = _get_embeddings(texts_b, model=embedding_model, cache_path=cache_path)
    stats = _nearest_neighbor_distance_stats(ref_embeddings, cand_embeddings)
    return {
        "embedding_model": embedding_model,
        "distance_metric": "cosine_distance",
        "reference_label": label_a,
        "candidate_label": label_b,
        "reference_count": len(texts_a),
        "candidate_count": len(texts_b),
        **stats,
        "vendi_score": _vendi_score(cand_embeddings),
    }


def dataset_stats(rows: list[dict], task_type: str = "generic") -> dict[str, Any]:
    """Compute distribution stats for a single dataset (non-comparative).

    Returns sample count, text-length stats, vocabulary stats, and
    label/entity-type frequencies where applicable.
    """
    report: dict[str, Any] = {"count": len(rows)}

    texts = _extract_texts(rows, task_type)
    report["word_count"] = _word_count_stats(texts)

    vocab, ttr = _vocab_stats(texts)
    report["vocabulary"] = {
        "unique_tokens": len(vocab),
        "ttr": round(ttr, 4),
    }

    if task_type == "classification":
        label_counts = Counter(r.get("label", r.get("output", "")) for r in rows)
        report["label_distribution"] = dict(sorted(label_counts.items()))

    elif task_type == "ner":
        ent_counts: Counter[str] = Counter()
        ents_per_sent: list[int] = []
        for r in rows:
            ents = r.get("entities", [])
            ents_per_sent.append(len(ents))
            for _, label in ents:
                ent_counts[label.upper()] += 1
        report["entity_type_distribution"] = dict(sorted(ent_counts.items()))
        n = len(ents_per_sent)
        if n:
            s = sorted(ents_per_sent)
            report["entities_per_sentence"] = {
                "mean": round(sum(s) / n, 2),
                "median": s[n // 2],
            }

    return report


# ---------------------------------------------------------------------------
# Pairwise comparison
# ---------------------------------------------------------------------------

def compare_distributions(
    dataset_a: list[dict],
    dataset_b: list[dict],
    task_type: str = "generic",
    label_a: str = "A",
    label_b: str = "B",
    embedding_metric: bool = False,
    embedding_model: str = "text-embedding-3-small",
    embedding_cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare two dataset lists and return a rich metrics dict.

    Supports NER (``text`` + ``entities``), classification (``text`` + ``label``),
    and generic / generation (``messages`` or plain ``text``).
    """
    from scipy.stats import chi2_contingency, ks_2samp

    report: dict[str, Any] = {
        f"{label_a}_count": len(dataset_a),
        f"{label_b}_count": len(dataset_b),
    }

    # --- NER -----------------------------------------------------------------
    if task_type == "ner":
        texts_a = [_to_str(r["text"]) for r in dataset_a]
        texts_b = [_to_str(r["text"]) for r in dataset_b]

        ent_counts_a: Counter[str] = Counter()
        ent_counts_b: Counter[str] = Counter()
        ents_per_sent_a: list[int] = []
        ents_per_sent_b: list[int] = []

        for r in dataset_a:
            ents = r.get("entities", [])
            ents_per_sent_a.append(len(ents))
            for _, label in ents:
                ent_counts_a[label.upper()] += 1
        for r in dataset_b:
            ents = r.get("entities", [])
            ents_per_sent_b.append(len(ents))
            for _, label in ents:
                ent_counts_b[label.upper()] += 1

        all_labels = sorted(set(ent_counts_a) | set(ent_counts_b))
        freq_a = {l: ent_counts_a.get(l, 0) for l in all_labels}
        freq_b = {l: ent_counts_b.get(l, 0) for l in all_labels}
        report["entity_type_distribution"] = {label_a: freq_a, label_b: freq_b}
        report["js_divergence"] = round(_js_divergence(freq_a, freq_b), 6)

        if len(all_labels) >= 2:
            obs = [[freq_a[l] for l in all_labels], [freq_b[l] for l in all_labels]]
            if all(sum(row) > 0 for row in obs):
                chi2, p, _, _ = chi2_contingency(obs)
                report["chi2_statistic"] = round(chi2, 4)
                report["chi2_p_value"] = round(p, 6)

        def _ent_stats(vals: list[int]) -> dict:
            if not vals:
                return {"mean": 0, "median": 0}
            s = sorted(vals)
            return {"mean": round(sum(s) / len(s), 2), "median": s[len(s) // 2]}

        report["entities_per_sentence"] = {
            label_a: _ent_stats(ents_per_sent_a),
            label_b: _ent_stats(ents_per_sent_b),
        }

    # --- Classification ------------------------------------------------------
    elif task_type == "classification":
        texts_a = [_to_str(r["text"]) for r in dataset_a]
        texts_b = [_to_str(r["text"]) for r in dataset_b]

        label_counts_a = Counter(r["label"] for r in dataset_a)
        label_counts_b = Counter(r["label"] for r in dataset_b)

        all_labels = sorted(set(label_counts_a) | set(label_counts_b))
        freq_a = {l: label_counts_a.get(l, 0) for l in all_labels}
        freq_b = {l: label_counts_b.get(l, 0) for l in all_labels}
        report["label_distribution"] = {label_a: freq_a, label_b: freq_b}
        report["js_divergence"] = round(_js_divergence(freq_a, freq_b), 6)

        if len(all_labels) >= 2:
            obs = [[freq_a[l] for l in all_labels], [freq_b[l] for l in all_labels]]
            if all(sum(row) > 0 for row in obs):
                chi2, p, _, _ = chi2_contingency(obs)
                report["chi2_statistic"] = round(chi2, 4)
                report["chi2_p_value"] = round(p, 6)

    # --- Generation / Generic ------------------------------------------------
    else:
        texts_a: list[str] = []
        texts_b: list[str] = []
        for r in dataset_a:
            msgs = r.get("messages", [])
            if msgs:
                texts_a.append(" ".join(_to_str(m.get("content", "")) for m in msgs))
            elif "text" in r:
                texts_a.append(_to_str(r["text"]))
            elif "input" in r:
                texts_a.append(_to_str(r["input"]))
        for r in dataset_b:
            msgs = r.get("messages", [])
            if msgs:
                texts_b.append(" ".join(_to_str(m.get("content", "")) for m in msgs))
            elif "text" in r:
                texts_b.append(_to_str(r["text"]))
            elif "input" in r:
                texts_b.append(_to_str(r["input"]))

    # --- Common text-level stats -------------------------------------------
    report["word_count"] = {
        label_a: _word_count_stats(texts_a),
        label_b: _word_count_stats(texts_b),
    }

    lengths_a = [len(_tokenize(t)) for t in texts_a]
    lengths_b = [len(_tokenize(t)) for t in texts_b]
    if lengths_a and lengths_b:
        ks_stat, ks_p = ks_2samp(lengths_a, lengths_b)
        report["ks_test"] = {"statistic": round(ks_stat, 6), "p_value": round(ks_p, 6)}

    vocab_a, ttr_a = _vocab_stats(texts_a)
    vocab_b, ttr_b = _vocab_stats(texts_b)
    intersection = vocab_a & vocab_b
    union = vocab_a | vocab_b
    report["vocabulary"] = {
        f"{label_a}_unique_tokens": len(vocab_a),
        f"{label_b}_unique_tokens": len(vocab_b),
        "jaccard_similarity": round(len(intersection) / len(union), 4) if union else 0.0,
        "overlap_count": len(intersection),
        f"{label_a}_ttr": round(ttr_a, 4),
        f"{label_b}_ttr": round(ttr_b, 4),
    }

    if embedding_metric:
        report["embedding_coverage"] = embedding_coverage_metrics(
            dataset_a,
            dataset_b,
            task_type=task_type,
            label_a=label_a,
            label_b=label_b,
            embedding_model=embedding_model,
            cache_path=embedding_cache_path,
        )

    return report
