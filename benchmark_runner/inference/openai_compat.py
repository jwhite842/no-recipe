"""OpenAI-compatible inference client for direct API evaluation.

Supports any provider with an OpenAI-compatible chat completions endpoint:
any OpenAI-compatible HTTP endpoint (vLLM, llama.cpp server, hosted providers, etc.)

Usage:
    client = OpenAICompatClient(
        api_key="fw_...",
        base_url="https://api.fireworks.ai/inference/v1",
        model="meta-llama/Llama-3.1-8B-Instruct",
    )
    result = client.chat_complete(messages=[...], temperature=0)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

# Default base URLs per provider.
PROVIDER_BASE_URLS: dict[str, str] = {
    "fireworks": "https://api.fireworks.ai/inference/v1",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "together": "https://api.together.xyz/v1",
}


@dataclass
class ChatCompletionResult:
    """Result from a single chat completion call."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    finish_reason: str | None = None
    token_logprobs: list[dict[str, Any]] | None = None


class OpenAICompatClient:
    """Thin wrapper around the OpenAI SDK for any compatible endpoint."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str | None = None,
    ):
        if provider and not base_url:
            base_url = PROVIDER_BASE_URLS.get(provider)
            if base_url is None:
                raise ValueError(
                    f"Unknown provider '{provider}'. "
                    f"Known: {list(PROVIDER_BASE_URLS)}. Pass --inference-api-url instead."
                )

        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url, max_retries=8)
        logger.info("OpenAI-compat client: model=%s base_url=%s", model, base_url)

    def loglikelihood(
        self,
        context: str,
        continuation: str,
    ) -> float:
        """Compute log-likelihood of continuation given context.

        Sends context+continuation as a single prompt with echo=True and
        logprobs=1, then sums the token log-probabilities over the
        continuation portion only.

        Args:
            context: The prompt/context text.
            continuation: The candidate answer to score.

        Returns:
            Sum of token log-probabilities for the continuation.
        """
        prompt = context + continuation

        # Send context+continuation with echo=True to get logprobs for all tokens.
        # Use max_tokens=1 (minimum) since we only care about the prompt logprobs.
        resp = self._client.completions.create(
            model=self.model,
            prompt=prompt,
            max_tokens=1,
            echo=True,
            logprobs=1,
            temperature=0.0,
        )

        choice = resp.choices[0] if resp.choices else None
        if not choice or not choice.logprobs or not choice.logprobs.token_logprobs:
            return float("-inf")

        # Find where the continuation starts by sending context alone
        ctx_resp = self._client.completions.create(
            model=self.model,
            prompt=context,
            max_tokens=1,
            echo=True,
            logprobs=0,
        )
        ctx_choice = ctx_resp.choices[0] if ctx_resp.choices else None
        # Subtract 1 to exclude the generated token from context length
        ctx_tokens = ctx_choice.logprobs.tokens if ctx_choice and ctx_choice.logprobs else []
        # Context token count = total echoed tokens minus the 1 generated token
        ctx_len = max(0, len(ctx_tokens) - 1)

        # Sum logprobs for continuation tokens only (exclude context and any generated tokens)
        token_logprobs = choice.logprobs.token_logprobs
        # The echoed tokens are: [context_tokens... continuation_tokens... 1_generated_token]
        # We want logprobs for continuation_tokens only
        full_tokens = choice.logprobs.tokens or []
        # Total echoed prompt tokens = len(full_tokens) - 1 (generated)
        n_prompt_tokens = len(full_tokens) - 1
        continuation_logprobs = [
            lp for lp in token_logprobs[ctx_len:n_prompt_tokens] if lp is not None
        ]

        return sum(continuation_logprobs) if continuation_logprobs else float("-inf")

    def loglikelihood_batch(
        self,
        context: str,
        continuations: list[str],
        max_workers: int = 5,
    ) -> list[float]:
        """Score multiple continuations against the same context.

        Sends the context-length probe once, then scores all continuations
        in parallel using a thread pool.
        """
        from concurrent.futures import ThreadPoolExecutor

        # Get context token length once
        ctx_resp = self._client.completions.create(
            model=self.model,
            prompt=context,
            max_tokens=1,
            echo=True,
            logprobs=0,
        )
        ctx_choice = ctx_resp.choices[0] if ctx_resp.choices else None
        ctx_tokens = ctx_choice.logprobs.tokens if ctx_choice and ctx_choice.logprobs else []
        ctx_len = max(0, len(ctx_tokens) - 1)

        def _score_one(continuation: str) -> float:
            prompt = context + continuation
            resp = self._client.completions.create(
                model=self.model,
                prompt=prompt,
                max_tokens=1,
                echo=True,
                logprobs=1,
                temperature=0.0,
            )
            choice = resp.choices[0] if resp.choices else None
            if not choice or not choice.logprobs or not choice.logprobs.token_logprobs:
                return float("-inf")
            full_tokens = choice.logprobs.tokens or []
            n_prompt_tokens = len(full_tokens) - 1
            continuation_logprobs = [
                lp for lp in choice.logprobs.token_logprobs[ctx_len:n_prompt_tokens]
                if lp is not None
            ]
            return sum(continuation_logprobs) if continuation_logprobs else float("-inf")

        with ThreadPoolExecutor(max_workers=min(max_workers, len(continuations))) as pool:
            scores = list(pool.map(_score_one, continuations))

        return scores

    def text_complete(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        stop: list[str] | None = None,
        logprobs: int | None = None,
    ) -> ChatCompletionResult:
        """Run a text completion (no chat template). Hits /v1/completions.

        When *logprobs* is set (e.g. 1), the API returns per-token
        log-probabilities for the generated completion tokens.
        """
        start = time.perf_counter()
        kwargs: dict[str, Any] = dict(
            model=self.model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop or None,
        )
        if logprobs is not None:
            kwargs["logprobs"] = logprobs
        resp = self._client.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000

        choice = resp.choices[0] if resp.choices else None
        content = choice.text or "" if choice else ""
        usage = resp.usage

        token_lp: list[dict[str, Any]] | None = None
        if logprobs is not None and choice and choice.logprobs:
            tokens = choice.logprobs.tokens or []
            lps = choice.logprobs.token_logprobs or []
            token_lp = [
                {"token": t, "logprob": lp}
                for t, lp in zip(tokens, lps)
                if lp is not None
            ]

        return ChatCompletionResult(
            content=content,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            latency_ms=latency_ms,
            finish_reason=choice.finish_reason if choice else None,
            token_logprobs=token_lp,
        )

    def chat_complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
    ) -> ChatCompletionResult:
        """Run a single chat completion.

        When *logprobs* is True the API returns per-token log-probabilities
        which are stored in ``token_logprobs`` on the result.
        """
        start = time.perf_counter()
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop or None,
        )
        if logprobs:
            kwargs["logprobs"] = True
            if top_logprobs is not None:
                kwargs["top_logprobs"] = top_logprobs
        resp = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000

        choice = resp.choices[0] if resp.choices else None
        content = choice.message.content or "" if choice else ""
        usage = resp.usage

        token_lp: list[dict[str, Any]] | None = None
        if logprobs and choice and choice.logprobs and choice.logprobs.content:
            token_lp = [
                {
                    "token": tc.token,
                    "logprob": tc.logprob,
                    "top_logprobs": [
                        {"token": t.token, "logprob": t.logprob}
                        for t in (tc.top_logprobs or [])
                    ],
                }
                for tc in choice.logprobs.content
            ]

        return ChatCompletionResult(
            content=content,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            total_tokens=usage.total_tokens if usage else 0,
            latency_ms=latency_ms,
            finish_reason=choice.finish_reason if choice else None,
            token_logprobs=token_lp,
        )
