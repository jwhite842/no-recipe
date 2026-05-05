"""Data processing filters for synthetic data quality control.

All filters implement the BaseFilter interface:
    async filter_batch(samples, accepted, spec, bench) -> list[bool]

Stateful filters (dedup variants) process samples sequentially within
each batch and maintain internal state across batches.  Scoring filters
(perplexity, judge, etc.) evaluate samples independently in parallel.

Spec dict keys used by filters:
    type    – benchmark type (ner, classification, extraction, instruction,
              function_calling)
    role    – task role string (used by Moore-Lewis for domain context)
    _labels – (optional) list of classification labels, injected by callers
"""

import asyncio
import hashlib
import json
import os
import re
from abc import ABC

import numpy as np
from openai import AsyncOpenAI

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

try:
    from datasketch import MinHash as DSMinHash, MinHashLSH
except ImportError:
    DSMinHash = None
    MinHashLSH = None


# ── Helpers ──────────────────────────────────────────────────────────────


def extract_text(sample: dict, spec: dict) -> str:
    """Extract primary text content from a sample."""
    btype = spec.get("type", "")
    if btype in ("ner", "classification"):
        return sample.get("text", "")
    if "messages" in sample:
        parts = []
        for m in sample["messages"]:
            if m.get("role") in ("user", "assistant"):
                c = m.get("content", "")
                parts.append(c if isinstance(c, str) else json.dumps(c))
        return " ".join(parts)
    return sample.get("input", sample.get("text", json.dumps(sample)))


def _canonical_hash(sample: dict) -> str:
    raw = json.dumps(sample, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def _clean_text(text: str) -> str:
    text = "".join(c for c in text if not (ord(c) < 32 and c not in "\n\t"))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Base ─────────────────────────────────────────────────────────────────


class BaseFilter(ABC):
    """Abstract base class for data processing filters."""

    name: str = "base"

    async def filter_batch(
        self,
        samples: list[dict],
        accepted: list[dict],
        spec: dict,
        bench: str,
    ) -> list[bool]:
        """Return acceptance mask.  Default: score samples concurrently."""
        return list(
            await asyncio.gather(
                *[self.filter_one(s, accepted, spec, bench) for s in samples]
            )
        )

    async def filter_one(
        self,
        sample: dict,
        accepted: list[dict],
        spec: dict,
        bench: str,
    ) -> bool:
        raise NotImplementedError

    def reset(self):
        """Reset internal state between runs / benchmarks."""


# ═════════════════════════════════════════════════════════════════════════
# Tier 1: Redundancy and Normalization
# ═════════════════════════════════════════════════════════════════════════


class ExactDedup(BaseFilter):
    """Reject exact duplicate documents using SHA-256 hashing."""

    name = "exact_dedup"

    def __init__(self, **_kw):
        self._seen: set[str] = set()

    async def filter_batch(self, samples, accepted, spec, bench):
        results = []
        for s in samples:
            h = _canonical_hash(s)
            if h in self._seen:
                results.append(False)
            else:
                self._seen.add(h)
                results.append(True)
        return results

    def reset(self):
        self._seen.clear()


class MinHashDedup(BaseFilter):
    """Near-duplicate detection via MinHash LSH over word 3-gram shingles."""

    name = "minhash"

    def __init__(self, threshold: float = 0.8, num_perm: int = 128, **_kw):
        if DSMinHash is None:
            raise ImportError("pip install datasketch")
        self.threshold = threshold
        self.num_perm = num_perm
        self._lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self._n = 0

    def _to_minhash(self, text: str) -> "DSMinHash":
        m = DSMinHash(num_perm=self.num_perm)
        tokens = text.lower().split()
        if not tokens:
            m.update(b"__empty__")
            return m
        for i in range(max(len(tokens) - 2, 1)):
            shingle = " ".join(tokens[i : i + 3])
            m.update(shingle.encode("utf-8"))
        return m

    async def filter_batch(self, samples, accepted, spec, bench):
        results = []
        for s in samples:
            text = extract_text(s, spec)
            mh = self._to_minhash(text)
            if self._lsh.query(mh):
                results.append(False)
            else:
                self._lsh.insert(f"k{self._n}", mh)
                self._n += 1
                results.append(True)
        return results

    def reset(self):
        self._lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)
        self._n = 0


class SemDedup(BaseFilter):
    """Semantic deduplication via embedding cosine similarity."""

    name = "semdedup"

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        threshold: float = 0.95,
        **_kw,
    ):
        self._client = client or AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "")
        )
        self.threshold = threshold
        self._embs: list[np.ndarray] = []

    async def _embed_batch(self, texts: list[str]) -> np.ndarray:
        safe = [t[:8000] if t else " " for t in texts]
        resp = await self._client.embeddings.create(
            model="text-embedding-3-small",
            input=safe,
        )
        return np.array([e.embedding for e in resp.data], dtype=np.float32)

    async def filter_batch(self, samples, accepted, spec, bench):
        texts = [extract_text(s, spec) for s in samples]
        embs = await self._embed_batch(texts)
        results = []
        for emb in embs:
            if self._embs:
                mat = np.array(self._embs)
                norms = np.linalg.norm(mat, axis=1) * np.linalg.norm(emb)
                sims = (mat @ emb) / np.maximum(norms, 1e-8)
                if float(np.max(sims)) >= self.threshold:
                    results.append(False)
                    continue
            self._embs.append(emb)
            results.append(True)
        return results

    def reset(self):
        self._embs.clear()


class NormalizeFilter(BaseFilter):
    """Reject malformed samples: missing fields, empty text, bad structure."""

    name = "normalize"

    def __init__(self, min_text_len: int = 10, **_kw):
        self._min_len = min_text_len

    async def filter_one(self, sample, accepted, spec, bench):
        btype = spec.get("type", "")
        if btype in ("ner", "classification"):
            text = _clean_text(sample.get("text", ""))
            if len(text) < self._min_len:
                return False
            if btype == "classification" and not sample.get("label", "").strip():
                return False
            if btype == "ner" and not isinstance(sample.get("entities"), list):
                return False
            return True
        if "messages" in sample:
            for msg in sample["messages"]:
                if msg.get("role") == "user":
                    c = _clean_text(msg.get("content", ""))
                    if len(c) < self._min_len:
                        return False
            return True
        return True


# ═════════════════════════════════════════════════════════════════════════
# Tier 2: Sample Selection / Filtering
# ═════════════════════════════════════════════════════════════════════════


class PerplexityFilter(BaseFilter):
    """Filter by text perplexity under the generator language model.

    Uses the /v1/completions endpoint (not chat) with ``echo=True`` to
    obtain input-token logprobs, then computes
    ``ppl = exp(-mean(token_logprobs))``.  Samples outside a configurable
    band ``[low, high]`` are rejected:

    * ppl < low  → degenerate / repetitive text
    * ppl > high → incoherent or off-distribution text

    Requires a provider whose completions endpoint supports ``echo`` and
    ``logprobs`` (most OpenAI-compatible providers expose this).
    """

    name = "perplexity"

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        model: str = "meta-llama/Llama-3.3-70B-Instruct",
        low: float = 1.5,
        high: float = 100.0,
        **_kw,
    ):
        self._client = client or AsyncOpenAI(
            api_key=os.getenv("FIREWORKS_API_KEY", ""),
            base_url="https://api.fireworks.ai/inference/v1",
        )
        self._model = model
        self._low = low
        self._high = high
        self._sem = asyncio.Semaphore(20)

    async def _compute_perplexity(self, text: str) -> float:
        if not text.strip():
            return float("inf")
        async with self._sem:
            try:
                resp = await self._client.completions.create(
                    model=self._model,
                    prompt=text[:4000],
                    max_tokens=0,
                    logprobs=1,
                    echo=True,
                )
                choice = resp.choices[0]
                if choice.logprobs and choice.logprobs.token_logprobs:
                    lps = [
                        lp
                        for lp in choice.logprobs.token_logprobs
                        if lp is not None
                    ]
                    if lps:
                        return float(np.exp(-np.mean(lps)))
                return float("inf")
            except Exception:
                return float("inf")

    async def filter_one(self, sample, accepted, spec, bench):
        text = extract_text(sample, spec)
        ppl = await self._compute_perplexity(text)
        return self._low <= ppl <= self._high


# ── LLM-as-Judge / CQF ──────────────────────────────────────────────────

_JUDGE_SYSTEM = (
    "You are evaluating a synthetic training example. "
    "Rate on three criteria (each 1-5):\n"
    "1. Correctness: Is the output/label accurate for the input?\n"
    "2. Naturalness: Does the text feel realistic?\n"
    "3. Usefulness: Would this help train a model?\n\n"
    'Respond with ONLY JSON: {"correctness": N, "naturalness": N, "usefulness": N}'
)


class LLMJudgeFilter(BaseFilter):
    """Score quality via a judge LLM and reject below threshold."""

    name = "llm_judge"

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        model: str = "meta-llama/Llama-3.3-70B-Instruct",
        threshold: float = 3.0,
        **_kw,
    ):
        self._client = client or AsyncOpenAI(
            api_key=os.getenv("FIREWORKS_API_KEY", ""),
            base_url="https://api.fireworks.ai/inference/v1",
        )
        self._model = model
        self.threshold = threshold
        self._sem = asyncio.Semaphore(20)

    async def _score(self, sample: dict, spec: dict) -> float:
        user_msg = (
            f"Task type: {spec.get('type', 'unknown')}\n\n"
            f"Example:\n{json.dumps(sample, indent=2, ensure_ascii=False)}"
        )
        async with self._sem:
            try:
                resp = await self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": _JUDGE_SYSTEM},
                        {"role": "user", "content": user_msg[:6000]},
                    ],
                    temperature=0.0,
                    max_tokens=60,
                    response_format={"type": "json_object"},
                )
                scores = json.loads(resp.choices[0].message.content or "{}")
                vals = [
                    float(v)
                    for v in scores.values()
                    if isinstance(v, (int, float))
                ]
                return sum(vals) / len(vals) if vals else 0.0
            except Exception:
                return 0.0

    async def filter_one(self, sample, accepted, spec, bench):
        return (await self._score(sample, spec)) >= self.threshold


# ── Self-Consistency ─────────────────────────────────────────────────────


def _ner_entity_f1(gold: list, pred: list) -> float:
    """Entity-level F1 for NER consistency checks."""

    def _to_set(ents):
        s = set()
        for e in ents:
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                s.add((str(e[0]).lower().strip(), str(e[1]).lower().strip()))
        return s

    g, p = _to_set(gold), _to_set(pred)
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    tp = len(g & p)
    prec = tp / len(p)
    rec = tp / len(g)
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


class SelfConsistencyFilter(BaseFilter):
    """Round-trip verification: regenerate the output independently and
    accept only if the original and reproduced outputs agree.

    Classification → exact label match.
    NER            → entity-level F1 ≥ threshold.
    Other          → embedding cosine similarity ≥ threshold.
    """

    name = "self_consistency"

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        model: str = "meta-llama/Llama-3.3-70B-Instruct",
        embed_client: AsyncOpenAI | None = None,
        similarity_threshold: float = 0.8,
        **_kw,
    ):
        self._client = client or AsyncOpenAI(
            api_key=os.getenv("FIREWORKS_API_KEY", ""),
            base_url="https://api.fireworks.ai/inference/v1",
        )
        self._model = model
        self._embed_client = embed_client or AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "")
        )
        self.sim_thresh = similarity_threshold
        self._sem = asyncio.Semaphore(20)

    def _extract_io(self, sample, spec):
        """Return (system_msg, user_msg, original_output_str)."""
        btype = spec.get("type", "")
        if btype == "classification":
            labels = spec.get("_labels", [])
            lbl_str = ", ".join(labels) if labels else "the appropriate label"
            return (
                {
                    "role": "system",
                    "content": (
                        f"Classify into one label. Labels: {lbl_str}. "
                        "Respond with only the label."
                    ),
                },
                {"role": "user", "content": sample.get("text", "")},
                sample.get("label", ""),
            )
        if btype == "ner":
            return (
                {
                    "role": "system",
                    "content": (
                        "Extract all named entities. Return a JSON array of "
                        "[entity_text, entity_type] pairs."
                    ),
                },
                {"role": "user", "content": sample.get("text", "")},
                json.dumps(sample.get("entities", [])),
            )
        if "messages" in sample:
            msgs = sample["messages"]
            sys_msg = next(
                (m for m in msgs if m["role"] == "system"),
                {"role": "system", "content": ""},
            )
            usr_msg = next(
                (m for m in msgs if m["role"] == "user"),
                {"role": "user", "content": ""},
            )
            asst = next(
                (m["content"] for m in msgs if m["role"] == "assistant"), ""
            )
            return sys_msg, usr_msg, asst
        return (
            {"role": "system", "content": ""},
            {"role": "user", "content": json.dumps(sample)},
            "",
        )

    async def _embed_similarity(self, a: str, b: str) -> float:
        try:
            resp = await self._embed_client.embeddings.create(
                model="text-embedding-3-small",
                input=[a[:8000] or " ", b[:8000] or " "],
            )
            e1 = np.array(resp.data[0].embedding)
            e2 = np.array(resp.data[1].embedding)
            return float(
                np.dot(e1, e2)
                / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)
            )
        except Exception:
            return 0.0

    async def filter_one(self, sample, accepted, spec, bench):
        sys_msg, usr_msg, original = self._extract_io(sample, spec)
        if not original:
            return False

        async with self._sem:
            try:
                resp = await self._client.chat.completions.create(
                    model=self._model,
                    messages=[sys_msg, usr_msg],
                    temperature=0.0,
                    max_tokens=512,
                )
                reproduced = (resp.choices[0].message.content or "").strip()
            except Exception:
                return False

        btype = spec.get("type", "")
        if btype == "classification":
            return reproduced.lower() == original.strip().lower()
        if btype == "ner":
            try:
                return (
                    _ner_entity_f1(json.loads(original), json.loads(reproduced))
                    >= self.sim_thresh
                )
            except (json.JSONDecodeError, ValueError):
                return False
        return (await self._embed_similarity(original, reproduced)) >= self.sim_thresh


# ── Moore-Lewis Domain Scoring ───────────────────────────────────────────


class MooreLewisFilter(BaseFilter):
    """Moore-Lewis cross-entropy difference for domain scoring.

    The canonical algorithm (Moore & Lewis, 2010) scores each sentence as
    H_I(s) - H_G(s), the cross-entropy of the text under an in-domain LM
    minus its cross-entropy under a general-domain LM.  This requires two
    separately trained language models and the ability to compute per-token
    cross-entropy of arbitrary input text — neither of which is available
    through the Chat Completions API.
    """

    name = "moore_lewis"

    def __init__(self, **_kw):
        raise NotImplementedError(
            "Moore-Lewis scoring requires (1) two separately trained language "
            "models (in-domain vs. general-domain) and (2) the ability to "
            "compute cross-entropy of arbitrary input text. The Chat "
            "Completions API provides neither."
        )


# ═════════════════════════════════════════════════════════════════════════
# Tier 2b: Baseline filter (accept all)
# ═════════════════════════════════════════════════════════════════════════


class NoFilter(BaseFilter):
    """Accept all samples — baseline that controls for any filtering effect.

    Useful as a control condition to measure the net effect of any
    filtering strategy vs. simply using all generated samples.
    """

    name = "no_filter"

    async def filter_one(self, sample, accepted, spec, bench) -> bool:
        return True


# ═════════════════════════════════════════════════════════════════════════
# Tier 2c: Classifier-based quality filtering (CQF)
# ═════════════════════════════════════════════════════════════════════════


class CQFFilter(BaseFilter):
    """Classifier-based Quality Filter using a real-vs-synthetic binary classifier.

    Trains a logistic regression on TF-IDF text features to distinguish
    real (training pool) from synthetic examples.  New samples with high
    P(real) are considered higher quality and are accepted.

    The classifier is retrained incrementally as more accepted synthetic
    examples accumulate, so the decision boundary sharpens over time.

    Requires: sklearn (pip install scikit-learn).
    """

    name = "cqf"

    def __init__(
        self,
        real_pool: list[dict] | None = None,
        threshold: float = 0.5,
        min_synthetic_for_training: int = 10,
        **_kw,
    ):
        if not _SKLEARN_AVAILABLE:
            raise ImportError(
                "CQFFilter requires scikit-learn: pip install scikit-learn"
            )
        self._real_pool = real_pool or []
        self.threshold = threshold
        self._min_synthetic = min_synthetic_for_training
        self._vectorizer: TfidfVectorizer | None = None
        self._clf: LogisticRegression | None = None

    def _to_text(self, sample: dict) -> str:
        """Extract a flat text representation from a sample."""
        if "messages" in sample:
            return " ".join(
                m.get("content", "")
                for m in sample["messages"]
                if m.get("role") in ("user", "assistant")
            )
        return " ".join(
            str(v) for v in sample.values()
            if isinstance(v, str)
        )

    def _retrain(self, accepted_synthetic: list[dict]) -> None:
        """Retrain the classifier on real vs accepted-synthetic examples."""
        real_texts = [self._to_text(r) for r in self._real_pool]
        synth_texts = [self._to_text(s) for s in accepted_synthetic]

        if not real_texts or not synth_texts:
            return

        all_texts = real_texts + synth_texts
        labels = [1] * len(real_texts) + [0] * len(synth_texts)

        self._vectorizer = TfidfVectorizer(
            max_features=10_000,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        X = self._vectorizer.fit_transform(all_texts)
        self._clf = LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            solver="lbfgs",
        )
        self._clf.fit(X, labels)

    async def filter_batch(
        self,
        samples: list[dict],
        accepted: list[dict],
        spec: dict,
        bench: str,
    ) -> list[bool]:
        """Score batch, retraining the classifier if enough synthetics exist."""
        # Retrain classifier if we have enough accepted synthetic examples
        if len(accepted) >= self._min_synthetic:
            self._retrain(accepted)

        if self._vectorizer is None or self._clf is None:
            # Not enough data yet — accept everything (warm-up phase)
            return [True] * len(samples)

        texts = [self._to_text(s) for s in samples]
        X = self._vectorizer.transform(texts)
        probs = self._clf.predict_proba(X)
        # Column 1 = P(real)
        real_col = list(self._clf.classes_).index(1)
        return [float(p[real_col]) >= self.threshold for p in probs]

    async def filter_one(self, sample, accepted, spec, bench) -> bool:
        # Delegate to filter_batch for consistent classifier state
        results = await self.filter_batch([sample], accepted, spec, bench)
        return results[0]

    def reset(self):
        self._vectorizer = None
        self._clf = None


# ═════════════════════════════════════════════════════════════════════════
# Tier 2d: Reward model filter (Nemotron-style approximation)
# ═════════════════════════════════════════════════════════════════════════

_REWARD_SYSTEM = (
    "You are a reward model for training data quality assessment. "
    "Score the following training example on three criteria:\n"
    "1. Instructional quality (clarity and precision of the input): 0-10\n"
    "2. Output correctness (accuracy and completeness of the answer): 0-10\n"
    "3. Educational value (how much a student model would learn): 0-10\n\n"
    "Respond with ONLY valid JSON in this exact format:\n"
    '{"instructional_quality": N, "output_correctness": N, "educational_value": N}'
)


class RewardModelFilter(BaseFilter):
    """Reward model scoring via LLM — Nemotron-style approximation.

    Scores each sample on instructional quality, output correctness, and
    educational value using a judge LLM with reward-focused criteria.
    Accepts samples with mean reward score >= threshold.

    Approximates the Nemotron reward model approach (Wang et al., 2024)
    using a general-purpose LLM as a reward proxy.
    """

    name = "reward_model"

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        model: str = "meta-llama/Llama-3.3-70B-Instruct",
        threshold: float = 6.0,
        **_kw,
    ):
        self._client = client or AsyncOpenAI(
            api_key=os.getenv("FIREWORKS_API_KEY", ""),
            base_url="https://api.fireworks.ai/inference/v1",
        )
        self._model = model
        self.threshold = threshold
        self._sem = asyncio.Semaphore(20)

    async def _score(self, sample: dict, spec: dict) -> float:
        user_msg = (
            f"Task type: {spec.get('type', 'unknown')}\n\n"
            f"Training example:\n{json.dumps(sample, indent=2, ensure_ascii=False)}"
        )
        async with self._sem:
            try:
                resp = await self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": _REWARD_SYSTEM},
                        {"role": "user", "content": user_msg[:6000]},
                    ],
                    temperature=0.0,
                    max_tokens=80,
                    response_format={"type": "json_object"},
                )
                scores = json.loads(resp.choices[0].message.content or "{}")
                vals = [
                    float(v)
                    for v in scores.values()
                    if isinstance(v, (int, float)) and 0 <= float(v) <= 10
                ]
                return sum(vals) / len(vals) if vals else 0.0
            except Exception:
                return 0.0

    async def filter_one(self, sample, accepted, spec, bench) -> bool:
        return (await self._score(sample, spec)) >= self.threshold


# ═════════════════════════════════════════════════════════════════════════
# Tier 2e: IFD filter (Li et al., NAACL 2024)
# ═════════════════════════════════════════════════════════════════════════


class IFDFilter(BaseFilter):
    """IFD-based filter: keep samples with highest Instruction-Following Difficulty.

    IFD (Li et al., NAACL 2024 "From Quantity to Quality: Boosting LLM
    Performance with Self-Guided Data Selection for Instruction Tuning")
    measures how much harder it is to follow an instruction than to generate
    a free response.  Higher IFD → more informative for the student model.

    For each sample:
      - Conditioned NLL: NLL of output tokens given the instruction as context
      - Unconditioned NLL: NLL of output tokens given only "Generate a response."
      - IFD = conditioned_NLL / unconditioned_NLL

    Since IFD scoring is expensive (2 API calls per sample), we score samples
    in batches and keep the top fraction rather than using a fixed threshold.
    """

    name = "ifd_filter"

    def __init__(
        self,
        client: AsyncOpenAI | None = None,
        model: str = "meta-llama/Llama-3.3-70B-Instruct",
        top_fraction: float = 0.5,
        **_kw,
    ):
        self._client = client or AsyncOpenAI(
            api_key=os.getenv("FIREWORKS_API_KEY", ""),
            base_url="https://api.fireworks.ai/inference/v1",
        )
        self._model = model
        self.top_fraction = top_fraction
        self._sem = asyncio.Semaphore(20)

    def _extract_io(self, sample: dict, spec: dict) -> tuple[str, str]:
        """Return (instruction_text, output_text) from a sample."""
        btype = spec.get("type", "")
        if btype in ("classification", "ner"):
            instruction = sample.get("text", "")
            output = str(sample.get("label", sample.get("entities", "")))
        elif "messages" in sample:
            msgs = sample["messages"]
            instruction = next(
                (m["content"] for m in msgs if m["role"] == "user"), ""
            )
            output = next(
                (m["content"] for m in msgs if m["role"] == "assistant"), ""
            )
        else:
            instruction = sample.get("input", "")
            output = sample.get("output", sample.get("expected", ""))
        return instruction, str(output)

    async def _compute_ifd(self, sample: dict, spec: dict) -> float:
        """Compute the IFD score for a single sample."""
        instruction, output = self._extract_io(sample, spec)
        if not output.strip():
            return 1.0

        async def _nll(system_content: str, user_content: str) -> float:
            async with self._sem:
                try:
                    resp = await self._client.chat.completions.create(
                        model=self._model,
                        messages=[
                            {"role": "system", "content": system_content},
                            {"role": "user", "content": user_content[:4000]},
                            {"role": "assistant", "content": output[:2000]},
                        ],
                        temperature=0.0,
                        max_tokens=1,
                        logprobs=True,
                        top_logprobs=1,
                    )
                    lp = resp.choices[0].logprobs
                    if lp and lp.content:
                        token_lps = [t.logprob for t in lp.content]
                        if token_lps:
                            return -sum(token_lps) / len(token_lps)
                    return 1.0
                except Exception:
                    return 1.0

        cond_nll = await _nll(
            "Follow the given instruction carefully.",
            f"Instruction: {instruction[:4000]}\n\nResponse: {output[:2000]}",
        )
        uncond_nll = await _nll(
            "Generate a response.",
            f"Response: {output[:2000]}",
        )

        if uncond_nll < 1e-9:
            return 1.0
        return cond_nll / uncond_nll

    async def filter_batch(
        self,
        samples: list[dict],
        accepted: list[dict],
        spec: dict,
        bench: str,
    ) -> list[bool]:
        """Score all samples in the batch and keep the top fraction by IFD."""
        if not samples:
            return []

        tasks = [self._compute_ifd(s, spec) for s in samples]
        scores = list(await asyncio.gather(*tasks))

        n_keep = max(1, int(len(samples) * self.top_fraction))
        # Rank by descending IFD; keep top-n_keep
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        keep_set = set(ranked[:n_keep])
        return [i in keep_set for i in range(len(samples))]

    async def filter_one(self, sample, accepted, spec, bench) -> bool:
        # For single-sample calls, always accept (batch scoring is more meaningful)
        return True


# ═════════════════════════════════════════════════════════════════════════
# Tier 3: Stubs
# ═════════════════════════════════════════════════════════════════════════


class LESSFilter(BaseFilter):
    name = "less"

    def __init__(self, **_kw):
        raise NotImplementedError("LESS requires local model gradient access")


class SMARTFilter(BaseFilter):
    name = "smart"

    def __init__(self, **_kw):
        raise NotImplementedError(
            "SMART requires local model gradient access "
            "and task-specific adaptation"
        )


class Task2VecFilter(BaseFilter):
    name = "task2vec"

    def __init__(self, **_kw):
        raise NotImplementedError("Task2Vec requires task embedding infrastructure")


# ═════════════════════════════════════════════════════════════════════════
# Registry
# ═════════════════════════════════════════════════════════════════════════

FILTER_REGISTRY: dict[str, type[BaseFilter]] = {
    "exact_dedup": ExactDedup,
    "minhash": MinHashDedup,
    "semdedup": SemDedup,
    "normalize": NormalizeFilter,
    "no_filter": NoFilter,
    "cqf": CQFFilter,
    "reward_model": RewardModelFilter,
    "ifd_filter": IFDFilter,
    "perplexity": PerplexityFilter,
    "llm_judge": LLMJudgeFilter,
    "self_consistency": SelfConsistencyFilter,
    "moore_lewis": MooreLewisFilter,
    "less": LESSFilter,
    "smart": SMARTFilter,
    "task2vec": Task2VecFilter,
}


def create_filter(name: str, **kwargs) -> BaseFilter:
    """Instantiate a filter by registry name.

    All extra kwargs are forwarded to the filter constructor.
    """
    if name in ("perplexity_low", "perplexity_band"):
        return PerplexityFilter(**kwargs)
    if name not in FILTER_REGISTRY:
        raise ValueError(
            f"Unknown filter {name!r}. Options: {sorted(FILTER_REGISTRY)}"
        )
    return FILTER_REGISTRY[name](**kwargs)
