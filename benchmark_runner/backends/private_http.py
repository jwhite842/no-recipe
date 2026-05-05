"""Generic private HTTP training backend.

Async HTTP client for an OpenAI-compatible training/inference API. Configure
via the ``BACKEND_API_URL`` and ``BACKEND_API_KEY`` environment variables, or
pass ``--api-url`` and ``--api-key`` on the CLI.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from .base import TrainResult
from ..model_names import resolve_huggingface_model_name, resolve_private_http_training_model_name

logger = logging.getLogger(__name__)

_DEFAULT_URL = ""  # set BACKEND_API_URL env var or pass --api-url

_PRIVATE_HTTP_MAX_SEQ_LENGTH = 32_768
_TRAINING_LAUNCH_TIMEOUT_SECONDS = 90


@functools.lru_cache(maxsize=4)
def _load_tokenizer(model_name: str):
    """Load and cache a HuggingFace tokenizer for precise token counting."""
    model_name = resolve_huggingface_model_name(model_name)
    try:
        from transformers import AutoTokenizer  # noqa: F811
    except ImportError:
        logger.warning("transformers package not installed; token-level truncation disabled")
        return None
    logger.info("Loading tokenizer for %s …", model_name)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    logger.info("Tokenizer loaded (model_max_length=%s)", tok.model_max_length)
    return tok


def _truncate_messages_to_fit(
    messages: list[dict[str, str]],
    tokenizer,
    max_length: int,
) -> tuple[list[dict[str, str]] | None, bool]:
    """Truncate the longest user message so the conversation fits in *max_length* tokens.

    Returns ``(messages, was_truncated)``.  *messages* is ``None`` when the
    example cannot be salvaged (overhead alone exceeds the limit).
    """
    token_ids = tokenizer.apply_chat_template(messages, tokenize=True)
    if len(token_ids) <= max_length:
        return messages, False

    overshoot = len(token_ids) - max_length

    user_indices = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if not user_indices:
        return None, False

    target_idx = max(user_indices, key=lambda i: len(messages[i].get("content", "")))
    user_content = messages[target_idx]["content"]
    user_tokens = tokenizer.encode(user_content, add_special_tokens=False)

    # 16-token safety margin for template overhead rounding
    new_count = len(user_tokens) - overshoot - 16
    if new_count < 64:
        return None, False

    messages[target_idx]["content"] = tokenizer.decode(
        user_tokens[:new_count], skip_special_tokens=False,
    )
    return messages, True


def _extract_canonical_system_prompt(eval_path: Path) -> tuple[str | None, bool]:
    """Read the eval JSONL and return its system prompt if it's consistent.

    Returns a ``(prompt, varies)`` tuple:

    * ``(prompt_str, False)`` — every row shares the same system prompt.
    * ``(None, True)``  — rows have system prompts but they differ per row
      (e.g. BFCL, where each row embeds different function definitions).
      Callers should **not** fall back to a generic prompt in this case
      because replacing them would discard row-specific content.
    * ``(None, False)`` — no system messages found (flat-format data,
      missing messages, or empty file).  A registry fallback is safe here.
    """
    prompts_seen: list[str] = []
    with open(eval_path) as f:
        for i, line in enumerate(f):
            if i >= 2:
                break
            row = json.loads(line)
            msgs = row.get("messages")
            if not msgs:
                return None, False
            sys_msg = next((m for m in msgs if m.get("role") == "system"), None)
            if sys_msg is None:
                return None, False
            prompts_seen.append(sys_msg["content"])

    if not prompts_seen:
        return None, False
    if len(prompts_seen) == 2 and prompts_seen[0] != prompts_seen[1]:
        return None, True
    return prompts_seen[0], False


def _row_to_messages(row: dict, labels: list[str] | None = None) -> list[dict[str, str]]:
    """Convert a single data row (any format) to chat messages."""
    if "text" in row and "entities" in row:
        entities_str = json.dumps(row["entities"])
        label_hint = f" Entity types: {', '.join(labels)}." if labels else ""
        return [
            {"role": "system", "content": f"Extract named entities from the text.{label_hint} Return a JSON list of [entity, type] pairs."},
            {"role": "user", "content": row["text"]},
            {"role": "assistant", "content": entities_str},
        ]
    if "text" in row and "label" in row:
        label_hint = f" Labels: {', '.join(labels)}." if labels else ""
        return [
            {"role": "system", "content": f"Classify the following text.{label_hint} Respond with only the label."},
            {"role": "user", "content": row["text"]},
            {"role": "assistant", "content": str(row["label"])},
        ]
    user = row.get("input", row.get("text", ""))
    assistant = row.get("expected", row.get("output", ""))
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


class PrivateHttpBackend:
    """TrainingBackend implemented via the private HTTP backend's HTTP API."""

    def __init__(
        self,
        api_key: str | None = None,
        api_url: str | None = None,
        task_type: str = "generic",
        labels: list[str] | None = None,
    ):
        self._api_key = api_key or os.environ.get("BACKEND_API_KEY", "")
        self._api_url = (api_url or os.environ.get("BACKEND_API_URL", _DEFAULT_URL)).rstrip("/")
        self._task_type = task_type
        self._labels = labels or []
        self._headers = {"X-API-Key": self._api_key, "Content-Type": "application/json"}

        if not self._api_key:
            raise ValueError(
                "private HTTP backend API key required. Set BACKEND_API_KEY env var or pass api_key."
            )

    # -- internal async helpers ------------------------------------------------

    async def _upload_dataset(
        self, filepath: Path, dataset_name: str, dataset_type: str,
    ) -> dict:
        # Step 1: get presigned upload URL
        req_body = {
                "dataset_name": dataset_name,
                "dataset_type": dataset_type,
                "format": "jsonl",
                "filename": filepath.name,
        }
        logger.info("Upload URL request: %s", req_body)
        resp = await self._request_with_retries(
            "POST",
            f"{self._api_url}/v1/datasets/upload/url",
            headers=self._headers,
            json=req_body,
            timeout=60,
            retries=6,
        )
        if resp.status_code != 200:
            import sys
            print(f"[PRIVATE_HTTP] Upload URL failed ({resp.status_code}): {resp.text}", file=sys.stderr, flush=True)
        resp.raise_for_status()
        url_data = resp.json()
        presigned_url = url_data["presigned_url"]
        dataset_id = url_data["dataset_id"]

        # Step 2: upload file to S3
        with open(filepath, "rb") as f:
            put_resp = await self._request_with_retries(
                "PUT",
                presigned_url,
                content=f.read(),
                headers={"Content-Type": "application/octet-stream"},
                timeout=120,
                retries=4,
            )
        put_resp.raise_for_status()

        # Step 3: tell PrivateHttp to process the upload (private HTTP backend)
        proc_resp = await self._request_with_retries(
            "POST",
            f"{self._api_url}/v1/datasets/upload/process",
            headers=self._headers,
            json={"dataset_id": dataset_id},
            timeout=120,
            retries=6,
        )
        proc_resp.raise_for_status()
        result = proc_resp.json()
        version = result.get("version_number", "1")

        # Step 4: poll until dataset is ready for training
        async with httpx.AsyncClient() as client:
            for _ in range(120):
                await asyncio.sleep(5)
                try:
                    status_resp = await client.get(
                        f"{self._api_url}/v1/datasets/{dataset_name}/{version}",
                        headers=self._headers,
                        timeout=15,
                    )
                except httpx.TransportError as exc:
                    logger.warning("Dataset %s poll error: %s", dataset_name, exc)
                    continue
                if status_resp.status_code != 200:
                    continue
                ds = status_resp.json()
                ds_status = ds.get("status", "")
                if ds_status == "ready":
                    logger.info("Dataset %s v%s ready (size=%s)", dataset_name, version, ds.get("size"))
                    return ds
                if ds_status in ("failed", "error"):
                    raise RuntimeError(f"Dataset processing failed for {dataset_name}: {ds.get('processing_error')}")
                logger.info("Dataset %s: %s …", dataset_name, ds_status)

        raise TimeoutError(f"Dataset {dataset_name} not ready after 10 minutes")

    async def _launch_training(
        self,
        model_name: str,
        dataset_name: str,
        base_model: str,
        epochs: int,
        learning_rate: float,
        batch_size: int,
        retries: int = 15,
    ) -> str:
        async with httpx.AsyncClient() as client:
            for attempt in range(retries):
                try:
                    resp = await client.post(
                        f"{self._api_url}/v1/training-jobs",
                        headers=self._headers,
                        json={
                            "model_name": model_name,
                            "datasets": [{"name": dataset_name}],
                            "base_model": base_model,
                            "training_type": "lora",
                            "nr_epochs": epochs,
                            "learning_rate": learning_rate,
                            "batch_size": batch_size,
                        },
                        timeout=_TRAINING_LAUNCH_TIMEOUT_SECONDS,
                    )
                    resp.raise_for_status()
                    job_id = resp.json().get("id")
                    if not job_id:
                        raise RuntimeError(
                            f"Training launch response missing job id for {model_name}: "
                            f"{resp.text[:500]}"
                        )
                    logger.info("Training %s: job %s", model_name, job_id)
                    return job_id
                except httpx.HTTPStatusError as exc:
                    status_code = exc.response.status_code
                    response_body = exc.response.text[:500]
                    retryable = status_code >= 500 or status_code == 429
                    logger.error("%s: %s — %s", model_name, status_code, response_body)
                    if retryable and attempt < retries - 1:
                        wait = 15 * (2 ** attempt) if status_code == 429 else 10 * (2 ** attempt)
                        logger.warning("%s: retrying in %ss...", model_name, wait)
                        await asyncio.sleep(wait)
                    else:
                        raise RuntimeError(
                            f"Training launch failed for {model_name} "
                            f"(status={status_code}, attempt={attempt + 1}/{retries}): "
                            f"{response_body or '<empty response body>'}"
                        ) from exc
                except httpx.TransportError as exc:
                    error_detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                    if attempt < retries - 1:
                        wait = min(30.0, 2.0 ** attempt)
                        logger.warning(
                            "%s: transport error on training launch (attempt %d/%d), "
                            "retrying in %.1fs: %s",
                            model_name,
                            attempt + 1,
                            retries,
                            wait,
                            error_detail,
                        )
                        await asyncio.sleep(wait)
                        continue
                    raise RuntimeError(
                        f"Training launch failed for {model_name} after {retries} attempts "
                        f"due to transport error: {error_detail}"
                    ) from exc

    async def terminate_training_job(self, job_id: str) -> bool:
        """Terminate a training job on the private HTTP backend. Returns True if terminated, False if already gone."""
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self._api_url}/v1/training-jobs/{job_id}/terminate",
                headers=self._headers,
                timeout=15,
            )
            if resp.status_code == 200:
                logger.info("Terminated training job %s", job_id)
                return True
            if resp.status_code == 404:
                logger.debug("Training job %s already gone (404)", job_id)
                return False
            resp.raise_for_status()
            return False

    async def _poll_training(self, job_id: str, poll_interval: int = 15, timeout_polls: int = 2880) -> dict:
        async with httpx.AsyncClient() as client:
            for _ in range(timeout_polls):
                await asyncio.sleep(poll_interval)
                try:
                    resp = await client.get(
                        f"{self._api_url}/v1/training-jobs/{job_id}",
                        headers=self._headers,
                        timeout=15,
                    )
                    resp.raise_for_status()
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    logger.warning("Poll training %s: %s", job_id, exc)
                    continue
                data = resp.json()
                status = data.get("status", "unknown")
                logger.info("Training %s: %s", job_id, status)
                if status in ("complete", "completed", "succeeded", "ready", "deployed"):
                    return data
                if status in ("failed", "error", "errored"):
                    raise RuntimeError(f"Training job {job_id} failed: {data}")
        raise TimeoutError(f"Training job {job_id} timed out after {timeout_polls * poll_interval}s")

    async def _request_with_retries(
        self,
        method: str,
        url: str,
        *,
        retries: int = 5,
        backoff_base: float = 2.0,
        **kwargs,
    ) -> httpx.Response:
        """HTTP request with exponential backoff on transient / rate-limit errors.

        429 (rate limit) and 5xx errors are retried with backoff.
        Other 4xx client errors are raised immediately.
        """
        kwargs.setdefault("timeout", 30)
        async with httpx.AsyncClient() as client:
            last_exc: Exception | None = None
            for attempt in range(retries):
                try:
                    resp = await client.request(method, url, **kwargs)
                    if resp.status_code == 429:
                        wait = min(30, backoff_base ** attempt * 5)
                        logger.warning(
                            "Rate limited (429) on %s (attempt %d/%d), retrying in %.1fs",
                            url.split("?")[0], attempt + 1, retries, wait,
                        )
                        await asyncio.sleep(wait)
                        continue
                    if 400 <= resp.status_code < 500:
                        resp.raise_for_status()
                    if resp.status_code >= 500:
                        last_exc = httpx.HTTPStatusError(
                            f"{resp.status_code}", request=resp.request, response=resp,
                        )
                    else:
                        return resp
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 429:
                        wait = min(30, backoff_base ** attempt * 5)
                        logger.warning(
                            "Rate limited (429) on %s (attempt %d/%d), retrying in %.1fs",
                            url.split("?")[0], attempt + 1, retries, wait,
                        )
                        await asyncio.sleep(wait)
                        continue
                    if exc.response.status_code < 500:
                        raise
                    last_exc = exc
                except httpx.TransportError as exc:
                    last_exc = exc
                wait = backoff_base ** attempt
                logger.warning(
                    "Transient error on %s (attempt %d/%d), retrying in %.1fs: %s",
                    url.split("?")[0], attempt + 1, retries, wait, last_exc,
                )
                await asyncio.sleep(wait)
            raise RuntimeError(
                f"private HTTP backend API request failed after {retries} retries: {last_exc}"
            ) from last_exc

    @staticmethod
    def _ensure_messages_format(
        filepath: Path,
        labels: list[str] | None = None,
        for_training: bool = False,
        canonical_system_prompt: str | None = None,
        base_model: str | None = None,
    ) -> Path:
        """Convert any JSONL to {messages} chat format.

        When *canonical_system_prompt* is provided (and *for_training* is True),
        every row's system message is replaced with the canonical prompt.
        This standardises system prompts across real and synthetic training
        data so that all variants train with the same task instruction.

        When *base_model* is provided and *for_training* is True, examples
        whose token count exceeds the model's context window are truncated
        (longest user message shortened) rather than sent as-is, which would
        cause the training backend to reject them.
        """
        tokenizer = None
        max_length = None
        if for_training and base_model:
            tokenizer = _load_tokenizer(base_model)
            if tokenizer is not None:
                max_length = _PRIVATE_HTTP_MAX_SEQ_LENGTH

        truncated_count = 0
        skipped_count = 0
        total_count = 0
        tmp = Path(tempfile.mktemp(suffix=".jsonl"))
        with open(filepath) as fin, open(tmp, "w") as fout:
            for line in fin:
                total_count += 1
                row = json.loads(line)
                if "messages" in row:
                    msgs = list(row["messages"])
                    roles = {m.get("role") for m in msgs}
                    if "assistant" not in roles:
                        expected = row.get("expected", row.get("output", ""))
                        if expected:
                            msgs.append({"role": "assistant", "content": str(expected)})
                else:
                    msgs = _row_to_messages(row, labels=labels)
                if for_training and canonical_system_prompt is not None:
                    replaced = False
                    for msg in msgs:
                        if msg.get("role") == "system":
                            msg["content"] = canonical_system_prompt
                            replaced = True
                            break
                    if not replaced:
                        msgs.insert(0, {"role": "system", "content": canonical_system_prompt})

                if tokenizer is not None and max_length is not None:
                    result, was_truncated = _truncate_messages_to_fit(
                        msgs, tokenizer, max_length,
                    )
                    if result is None:
                        skipped_count += 1
                        logger.warning(
                            "Skipping example %d — cannot fit within %d tokens even after truncation",
                            total_count, max_length,
                        )
                        continue
                    if was_truncated:
                        truncated_count += 1
                    msgs = result

                fout.write(json.dumps({"messages": msgs}) + "\n")

        if truncated_count or skipped_count:
            logger.warning(
                "Token truncation (%s, max=%s): %d/%d examples truncated, %d skipped",
                base_model, max_length, truncated_count, total_count, skipped_count,
            )
        return tmp

    # -- TrainingBackend interface --------------------------------------------

    async def _train_one(
        self,
        base_model: str,
        training_file: Path,
        name: str,
        epochs: int = 5,
        batch_size: int = 8,
        learning_rate: float = 5e-5,
        lora_rank: int = 16,
        canonical_system_prompt: str | None = None,
    ) -> TrainResult:
        """Async coroutine: upload dataset, launch training, poll until done."""
        uid = uuid.uuid4().hex[:8]
        suffix = f"{int(time.time())}_{uid}_{name}"
        dataset_name = f"cp-{self._task_type}-{name}-{suffix}"
        private_http_training_model = resolve_private_http_training_model_name(base_model)

        private_http_type = "decoder"
        upload_file = self._ensure_messages_format(
            training_file, labels=self._labels, for_training=True,
            canonical_system_prompt=canonical_system_prompt,
            base_model=base_model,
        )

        await self._upload_dataset(upload_file, dataset_name, private_http_type)
        model_name = f"cp-model-{self._task_type}-{name}-{suffix}"
        job_id = await self._launch_training(
            model_name, dataset_name, private_http_training_model, epochs, learning_rate, batch_size,
        )
        result = await self._poll_training(job_id)
        model_id = result.get("model_id", result.get("id", job_id))

        return TrainResult(
            model_id=model_id,
            weights_path=None,
            final_loss=result.get("final_loss"),
            metadata={"job_id": job_id, "dataset_name": dataset_name},
        )

    def train(
        self,
        base_model: str,
        training_file: Path,
        name: str,
        epochs: int = 5,
        batch_size: int = 8,
        learning_rate: float = 5e-5,
        lora_rank: int = 16,
        canonical_system_prompt: str | None = None,
    ) -> TrainResult:
        """Synchronous single-job wrapper around _train_one."""
        return self.train_many([{
            "base_model": base_model,
            "training_file": training_file,
            "name": name,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "lora_rank": lora_rank,
            "canonical_system_prompt": canonical_system_prompt,
        }])[0]

    def train_many(
        self,
        jobs: list[dict[str, Any]],
    ) -> list[TrainResult | None]:
        """Submit and poll multiple training jobs concurrently.

        Each element in *jobs* is a dict of keyword arguments for _train_one.
        Returns results in the same order as *jobs*.  Individual failures are
        returned as ``None`` (and logged) rather than aborting the entire batch.
        """
        loop = _get_or_create_event_loop()
        raw = loop.run_until_complete(
            asyncio.gather(
                *[self._train_one(**j) for j in jobs],
                return_exceptions=True,
            )
        )
        results: list[TrainResult | None] = []
        for i, item in enumerate(raw):
            if isinstance(item, BaseException):
                name = jobs[i].get("name", f"job-{i}")
                logger.error("Training job %s failed: %s", name, item)
                results.append(None)
            else:
                results.append(item)
        return results

    # -- server-side evaluation ------------------------------------------------

    async def _create_evaluation(
        self,
        model_id: str,
        dataset_name: str,
        task_type: str | None = None,
        max_examples: int | None = None,
    ) -> str:
        """POST /v1/evaluations — returns evaluation ID."""
        body: dict[str, Any] = {
            "base_model": model_id,
            "dataset_name": dataset_name,
        }
        if task_type:
            body["task_type"] = task_type
        if max_examples:
            body["max_examples"] = max_examples

        try:
            resp = await self._request_with_retries(
                "POST",
                f"{self._api_url}/v1/evaluations",
                headers=self._headers,
                json=body,
                timeout=30,
            )
        except (httpx.HTTPStatusError, RuntimeError) as exc:
            detail = ""
            if isinstance(exc, httpx.HTTPStatusError):
                detail = f" Response: {exc.response.text[:500]}"
            raise RuntimeError(
                f"Failed to create evaluation (model={model_id}): {exc}{detail}"
            ) from exc
        data = resp.json()
        evaluations = data.get("evaluations", [])
        if not evaluations:
            raise RuntimeError(f"No evaluations created: {data}")
        eval_id = evaluations[0]["id"]
        logger.info("Created evaluation %s for model=%s dataset=%s", eval_id, model_id, dataset_name)
        return eval_id

    async def _poll_evaluation(
        self,
        evaluation_id: str,
        poll_interval: int = 10,
        timeout_polls: int = 360,
    ) -> dict[str, Any]:
        """Poll GET /v1/evaluations/{id} until complete/errored."""
        async with httpx.AsyncClient() as client:
            for i in range(timeout_polls):
                await asyncio.sleep(poll_interval)
                try:
                    resp = await client.get(
                        f"{self._api_url}/v1/evaluations/{evaluation_id}",
                        headers=self._headers,
                        timeout=15,
                    )
                    resp.raise_for_status()
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    logger.warning("Poll evaluation %s attempt %d: %s", evaluation_id, i, exc)
                    continue

                data = resp.json()
                status = data.get("status", "unknown")
                logger.info("Evaluation %s: %s", evaluation_id, status)

                if status in ("complete", "completed"):
                    return data
                if status in ("failed", "errored", "error"):
                    raise RuntimeError(
                        f"Evaluation {evaluation_id} failed: {data.get('error_message', data)}"
                    )
        raise TimeoutError(f"Evaluation {evaluation_id} timed out after {timeout_polls * poll_interval}s")

    async def _warmup_model(
        self,
        model_id: str,
        *,
        max_attempts: int = 30,
        retry_interval: float = 15.0,
    ) -> None:
        """Send a trivial inference request to warm up the LoRA endpoint.

        the private HTTP backend's hosted LoRA deployments need time to scale up
        from zero.  During cold start the ``/inference`` endpoint returns
        ``"All inference providers are currently at capacity"``.  This
        method retries until a successful completion is returned (or
        *max_attempts* is exhausted), so that the subsequent server-side
        evaluation sees a warm endpoint.
        """
        warmup_body = {
            "model_id": model_id,
            "task": "generate",
            "messages": [
                {"role": "system", "content": "Reply with OK."},
                {"role": "user", "content": "ping"},
            ],
            "max_tokens": 4,
            "temperature": 0.0,
        }
        url = f"{self._api_url}/inference"

        async with httpx.AsyncClient() as client:
            for attempt in range(1, max_attempts + 1):
                try:
                    resp = await client.post(
                        url, headers=self._headers, json=warmup_body, timeout=30,
                    )
                    data = resp.json()

                    if "completion" in data:
                        logger.info(
                            "Model %s warmed up after %d attempt(s)", model_id, attempt,
                        )
                        return

                    detail = data.get("detail", "")
                    logger.info(
                        "Warmup %s attempt %d/%d: %s",
                        model_id, attempt, max_attempts, detail,
                    )
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    logger.info(
                        "Warmup %s attempt %d/%d transport error: %s",
                        model_id, attempt, max_attempts, exc,
                    )

                if attempt < max_attempts:
                    await asyncio.sleep(retry_interval)

        logger.warning(
            "Model %s did not warm up after %d attempts; proceeding with evaluation anyway",
            model_id, max_attempts,
        )

    async def _evaluate_one(
        self,
        model_id: str,
        eval_dataset_path: Path,
        dataset_name_prefix: str,
        task_type: str | None = None,
        max_examples: int | None = None,
    ) -> dict[str, Any]:
        """Async coroutine: upload eval dataset, create evaluation, poll until done."""
        private_http_type = "decoder"
        upload_file = self._ensure_messages_format(eval_dataset_path, labels=self._labels)

        uid = uuid.uuid4().hex[:8]
        suffix = f"{int(time.time())}_{uid}_{dataset_name_prefix}"
        ds_name = f"cp-eval-{dataset_name_prefix}-{suffix}"

        await self._warmup_model(model_id)
        await self._upload_dataset(upload_file, ds_name, private_http_type)
        eval_id = await self._create_evaluation(
            model_id, ds_name, task_type=private_http_type, max_examples=max_examples,
        )

        result = await self._poll_evaluation(eval_id)

        logger.info(
            "Evaluation %s complete: f1=%s precision=%s recall=%s accuracy=%s",
            eval_id,
            result.get("f1_score"),
            result.get("precision_score"),
            result.get("recall_score"),
            result.get("accuracy"),
        )
        return result

    def evaluate(
        self,
        model_id: str,
        eval_dataset_path: Path,
        dataset_name_prefix: str,
        task_type: str | None = None,
        max_examples: int | None = None,
    ) -> dict[str, Any]:
        """Synchronous single-job wrapper around _evaluate_one."""
        return self.evaluate_many([{
            "model_id": model_id,
            "eval_dataset_path": eval_dataset_path,
            "dataset_name_prefix": dataset_name_prefix,
            "task_type": task_type,
            "max_examples": max_examples,
        }])[0]

    def evaluate_many(
        self,
        jobs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Submit and poll multiple evaluations concurrently.

        Each element in *jobs* is a dict of keyword arguments for _evaluate_one.
        Returns results in the same order as *jobs*.
        """
        loop = _get_or_create_event_loop()
        return loop.run_until_complete(
            asyncio.gather(*[self._evaluate_one(**j) for j in jobs])
        )

def _get_or_create_event_loop() -> asyncio.AbstractEventLoop:
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop
