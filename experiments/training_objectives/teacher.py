"""Teacher-model utilities for the decoder-objective pilot."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class TeacherTokenTrace:
    token: str
    token_id: int | None
    token_bytes: list[int] | None
    text_offset: int | None
    logprob: float
    top_logprobs: list[dict[str, Any]]


@dataclass
class TeacherCompletion:
    input_text: str
    output_text: str
    confidence: float
    token_traces: list[TeacherTokenTrace]

    def to_record(self) -> dict[str, Any]:
        return {
            "input": self.input_text,
            "output": self.output_text,
            "teacher_confidence": self.confidence,
            "teacher_token_traces": [
                {
                    "token": trace.token,
                    "token_id": trace.token_id,
                    "token_bytes": trace.token_bytes,
                    "text_offset": trace.text_offset,
                    "logprob": trace.logprob,
                    "top_logprobs": trace.top_logprobs,
                }
                for trace in self.token_traces
            ],
        }


class OpenAICompatibleTeacher:
    """Strict OpenAI-compatible teacher client."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        base_url: str | None,
        api_key: str | None,
        api_key_env: str,
        top_k_logprobs: int,
        max_new_tokens: int,
    ):
        from openai import OpenAI

        if provider == "fireworks":
            model = {
                "meta-llama/Llama-3.3-70B-Instruct": "meta-llama/Llama-3.3-70B-Instruct",
            }.get(model, model)

        resolved_api_key = api_key or os.environ.get(api_key_env)
        if not resolved_api_key:
            raise ValueError(
                f"Teacher API key is required. Pass it explicitly or set {api_key_env}."
            )

        kwargs: dict[str, Any] = {"api_key": resolved_api_key}
        if base_url:
            kwargs["base_url"] = base_url

        self.client = OpenAI(**kwargs)
        self.model = model
        self.top_k_logprobs = top_k_logprobs
        self.max_new_tokens = max_new_tokens
        self.max_retries = 5
        self.initial_retry_delay = 2.0

    def complete(self, prompt: str) -> TeacherCompletion:
        response = self._create_completion_with_retry(prompt)

        if not response.choices:
            raise RuntimeError("Teacher endpoint returned no choices.")

        choice = response.choices[0]
        raw_logprobs = getattr(choice, "logprobs", None)
        traces = self._extract_token_traces(raw_logprobs)
        if not traces:
            raise RuntimeError(
                "Teacher endpoint did not return token logprobs. Offline KD requires logprobs=True support."
            )
        message = self._reconstruct_output_from_traces(traces).strip()
        if not message:
            raise RuntimeError("Teacher trace reconstruction produced an empty completion.")

        return TeacherCompletion(
            input_text=prompt,
            output_text=message,
            confidence=self._compute_confidence(traces),
            token_traces=traces,
        )

    def _create_completion_with_retry(self, prompt: str) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are the teacher for a distillation experiment. "
                                "Return only the answer content."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=self.max_new_tokens,
                    logprobs=True,
                    top_logprobs=self.top_k_logprobs,
                )
            except Exception as exc:
                last_error = exc
                status_code = getattr(exc, "status_code", None)
                should_retry = status_code == 429 or "rate limit" in str(exc).lower() or "overloaded" in str(exc).lower()
                if not should_retry or attempt == self.max_retries - 1:
                    raise
                time.sleep(self.initial_retry_delay * (2**attempt))
        if last_error is not None:
            raise last_error
        raise RuntimeError("Teacher completion failed without an explicit exception.")

    @staticmethod
    def _extract_token_traces(logprobs: Any) -> list[TeacherTokenTrace]:
        content = getattr(logprobs, "content", None) if logprobs is not None else None
        if not content:
            return []

        traces: list[TeacherTokenTrace] = []
        for item in content:
            top_items = getattr(item, "top_logprobs", None)
            if top_items is None:
                raise RuntimeError("Teacher token logprobs missing top_logprobs entries.")
            traces.append(
                TeacherTokenTrace(
                    token=str(getattr(item, "token", "")),
                    token_id=getattr(item, "token_id", None),
                    token_bytes=getattr(item, "bytes", None),
                    text_offset=getattr(item, "text_offset", None),
                    logprob=float(getattr(item, "logprob", float("-inf"))),
                    top_logprobs=[
                        {
                            "token": str(getattr(top, "token", "")),
                            "token_id": getattr(top, "token_id", None),
                            "logprob": float(getattr(top, "logprob", float("-inf"))),
                        }
                        for top in top_items
                    ],
                )
            )
        return traces

    @staticmethod
    def _reconstruct_output_from_traces(traces: list[TeacherTokenTrace]) -> str:
        chunks: list[bytes] = []
        for trace in traces:
            token = trace.token
            token_id = trace.token_id
            if token_id is not None and token_id >= 128000:
                break
            if token.startswith("<|") and token.endswith("|>"):
                break
            if trace.token_bytes is None:
                raise RuntimeError("Teacher trace is missing token bytes for canonical output reconstruction.")
            chunks.append(bytes(trace.token_bytes))
        if not chunks:
            return ""
        return b"".join(chunks).decode("utf-8")

    @staticmethod
    def _compute_confidence(traces: list[TeacherTokenTrace]) -> float:
        probs = [math.exp(trace.logprob) for trace in traces]
        return float(sum(probs) / len(probs))


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class LocalTeacherScorer:
    """Score gold target tokens with a local teacher model for KD sanity runs."""

    def __init__(
        self,
        *,
        model_name_or_path: str,
        top_k_logprobs: int,
        load_in_4bit: bool = True,
        bnb_4bit_quant_type: str = "nf4",
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        quant_config = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            bnb_4bit_quant_type=bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            quantization_config=quant_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()
        self.top_k_logprobs = top_k_logprobs

    @staticmethod
    def _render_prompt(prompt: str) -> str:
        return f"Question: {prompt}\n\nAnswer:"

    def score_target(self, *, prompt: str, target: str) -> TeacherCompletion:
        prompt_text = self._render_prompt(prompt)
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
        target_ids = self.tokenizer(target, add_special_tokens=False)["input_ids"]
        if not target_ids:
            raise RuntimeError("Gold target tokenization produced no tokens.")

        input_ids = torch.tensor([prompt_ids + target_ids], dtype=torch.long, device=self.model.device)
        attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits[0]

        traces: list[TeacherTokenTrace] = []
        byte_offset = 0
        chosen_probs: list[float] = []
        prompt_len = len(prompt_ids)
        for idx, token_id in enumerate(target_ids):
            logit_pos = prompt_len + idx - 1
            if logit_pos < 0:
                raise RuntimeError("Invalid prompt/target boundary while scoring gold target.")
            log_probs = torch.log_softmax(logits[logit_pos], dim=-1)
            chosen_logprob = float(log_probs[token_id].item())
            chosen_probs.append(math.exp(chosen_logprob))

            topk_vals, topk_ids = torch.topk(log_probs, k=self.top_k_logprobs)
            top_items: list[dict[str, Any]] = []
            seen: set[int] = {int(token_id)}
            for candidate_id, candidate_logprob in zip(topk_ids.tolist(), topk_vals.tolist()):
                candidate_id = int(candidate_id)
                if candidate_id in seen:
                    continue
                seen.add(candidate_id)
                top_items.append(
                    {
                        "token": self.tokenizer.decode([candidate_id], skip_special_tokens=False),
                        "token_id": candidate_id,
                        "logprob": float(candidate_logprob),
                    }
                )

            token_text = self.tokenizer.decode([token_id], skip_special_tokens=False)
            token_bytes = list(token_text.encode("utf-8"))
            traces.append(
                TeacherTokenTrace(
                    token=token_text,
                    token_id=int(token_id),
                    token_bytes=token_bytes,
                    text_offset=byte_offset,
                    logprob=chosen_logprob,
                    top_logprobs=top_items,
                )
            )
            byte_offset += len(token_bytes)

        return TeacherCompletion(
            input_text=prompt,
            output_text=target,
            confidence=float(sum(chosen_probs) / len(chosen_probs)),
            token_traces=traces,
        )
