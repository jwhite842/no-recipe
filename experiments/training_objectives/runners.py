"""Strict objective runners for the decoder-objective pilot."""

from __future__ import annotations

import json
import gc
import math
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import TrainerCallback

from benchmark_runner.tinker.inference import InferenceResult


PROMPT_PREFIX = "Question: "
ANSWER_PREFIX = "\n\nAnswer:"
_SPIDER_DB_RE = re.compile(r"^Database:\s*(?P<db_id>\S+)\s*\nQuestion:\s*(?P<question>.+)$", re.DOTALL)


@dataclass
class ObjectiveRunResult:
    objective: str
    model_id: str
    backend: str
    training_path: Path
    adapter_path: Path
    metadata: dict[str, Any]


class ObjectiveProgressCallback(TrainerCallback):
    """Emit consistent trainer progress logs for all objectives."""

    def __init__(self, label: str):
        self.label = label

    def on_train_begin(self, args, state, control, **kwargs):
        total_steps = getattr(state, "max_steps", 0) or "unknown"
        print(f"[train] {self.label}: starting training (max_steps={total_steps})", flush=True)
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return control
        visible = {
            key: value
            for key, value in logs.items()
            if key in {"loss", "grad_norm", "learning_rate", "epoch"}
        }
        if visible:
            print(
                f"[train] {self.label}: step={state.global_step} {json.dumps(visible, sort_keys=True)}",
                flush=True,
            )
        return control

    def on_train_end(self, args, state, control, **kwargs):
        print(f"[train] {self.label}: finished at step={state.global_step}", flush=True)
        return control


def release_torch_memory(*objects: Any) -> None:
    for obj in objects:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def _benchmark_generation_max_new_tokens(benchmark: str | None, requested_max_new_tokens: int) -> int:
    if benchmark in {"samsum", "xsum"}:
        return min(requested_max_new_tokens, 96)
    if benchmark == "spider":
        return min(requested_max_new_tokens, 192)
    if benchmark == "gsm8k":
        return min(requested_max_new_tokens, 256)
    if benchmark == "cuad":
        return min(requested_max_new_tokens, 160)
    if benchmark == "bfcl":
        return min(requested_max_new_tokens, 256)
    if benchmark == "hellaswag":
        return min(requested_max_new_tokens, 16)
    return requested_max_new_tokens


def _parse_spider_input(prompt: str) -> tuple[str, str]:
    match = _SPIDER_DB_RE.match(prompt.strip())
    if not match:
        raise RuntimeError(
            "Spider prompt must be formatted as 'Database: <db_id>\\nQuestion: <question>'."
        )
    db_id = match.group("db_id").strip()
    question = match.group("question").strip()
    if not db_id or not question:
        raise RuntimeError("Spider prompt is missing db_id or question.")
    return db_id, question


@lru_cache(maxsize=None)
def _spider_schema_text(db_id: str) -> str:
    from benchmark_runner.eval.spider_db import ensure_databases, get_db_path

    ensure_databases()
    db_path = get_db_path(db_id)
    if db_path is None:
        raise RuntimeError(f"Spider database '{db_id}' is not available locally.")

    conn = sqlite3.connect(str(db_path))
    try:
        cursor = conn.cursor()
        tables = [
            row[0]
            for row in cursor.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        if not tables:
            raise RuntimeError(f"Spider database '{db_id}' has no visible tables.")

        lines: list[str] = []
        for table_name in tables:
            columns = cursor.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            column_names = [column[1] for column in columns]
            if not column_names:
                raise RuntimeError(f"Spider table '{table_name}' in '{db_id}' has no columns.")
            lines.append(f"- {table_name}({', '.join(column_names)})")
        return "\n".join(lines)
    finally:
        conn.close()


def render_prompt(prompt: str, benchmark: str | None = None) -> str:
    if benchmark == "samsum":
        return (
            "Summarize the following dialogue in 1-2 sentences. "
            "Return only the summary text.\n\nDialogue:\n"
            f"{prompt}\n\nSummary:"
        )
    if benchmark == "xsum":
        return (
            "Summarize the following news article in exactly one sentence. "
            "Return only the summary text.\n\nArticle:\n"
            f"{prompt}\n\nSummary:"
        )
    if benchmark == "spider":
        db_id, question = _parse_spider_input(prompt)
        schema_text = _spider_schema_text(db_id)
        return (
            "You are given a database schema and a question. "
            "Write a SQL query that answers the question. "
            "Return only the SQL query with no explanation or markdown.\n\n"
            f"Database ID: {db_id}\n"
            f"Schema:\n{schema_text}\n\n"
            f"Question: {question}\n\nSQL:"
        )
    if benchmark == "gsm8k":
        return (
            "Solve the following grade-school math problem. "
            "Return the final line as #### <number>.\n\n"
            f"Problem:\n{prompt}\n\nAnswer:"
        )
    if benchmark == "cuad":
        return (
            "Extract the answer span from the contract snippet for the legal question below. "
            "If the answer is not present, return NO_ANSWER. "
            "Return only the answer span text.\n\n"
            f"{prompt}\n\nAnswer:"
        )
    if benchmark == "bfcl":
        return (
            "Read the user request and available function schema. "
            "Return only a JSON array of function calls, with each call represented as "
            "{\"name\": <function_name>, \"arguments\": { ... }}. "
            "If no function applies, return an empty JSON array.\n\n"
            f"{prompt}\n\nJSON:"
        )
    if benchmark == "hellaswag":
        return (
            "Choose the single best ending for the context below. "
            "Return only the option label: A, B, C, or D.\n\n"
            f"{prompt}\n\nAnswer:"
        )
    return f"{PROMPT_PREFIX}{prompt}{ANSWER_PREFIX}"


def _build_chat_messages(prompt: str, benchmark: str | None = None) -> list[dict[str, str]]:
    return [{"role": "user", "content": render_prompt(prompt, benchmark)}]


def _render_model_prompt(tokenizer: Any, prompt: str, benchmark: str | None = None) -> str:
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_chat_template) and getattr(tokenizer, "chat_template", None):
        return apply_chat_template(
            _build_chat_messages(prompt, benchmark),
            tokenize=False,
            add_generation_prompt=True,
        )
    return render_prompt(prompt, benchmark)


def _build_training_text(
    tokenizer: Any,
    prompt: str,
    completion: str,
    benchmark: str | None = None,
) -> str:
    if _tokenizer_uses_chat_template(tokenizer):
        return tokenizer.apply_chat_template(
            _build_chat_messages(prompt, benchmark)
            + [{"role": "assistant", "content": completion}],
            tokenize=False,
            add_generation_prompt=False,
        )
    return f"{render_prompt(prompt, benchmark)} {completion}".rstrip()


def _build_dpo_prompt_text(
    tokenizer: Any,
    prompt: str,
    benchmark: str | None = None,
) -> str:
    if _tokenizer_uses_chat_template(tokenizer):
        return _render_model_prompt(tokenizer, prompt, benchmark)
    return f"{render_prompt(prompt, benchmark)} "


def _build_prompt_token_ids(tokenizer: Any, prompt: str, benchmark: str | None = None) -> list[int]:
    if _tokenizer_uses_chat_template(tokenizer):
        encoded = tokenizer.apply_chat_template(
            _build_chat_messages(prompt, benchmark),
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        return list(encoded["input_ids"])
    return tokenizer(render_prompt(prompt, benchmark), add_special_tokens=True)["input_ids"]


def _tokenizer_uses_chat_template(tokenizer: Any) -> bool:
    return callable(getattr(tokenizer, "apply_chat_template", None)) and bool(
        getattr(tokenizer, "chat_template", None)
    )


def _generation_eos_token_id(tokenizer: Any) -> int | list[int]:
    eos_ids: list[int] = []
    if getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids.append(int(tokenizer.eos_token_id))
    try:
        eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    except Exception:
        eot_id = None
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in eos_ids:
        eos_ids.append(eot_id)
    if not eos_ids:
        raise RuntimeError("Tokenizer does not expose a valid eos_token_id for generation.")
    return eos_ids[0] if len(eos_ids) == 1 else eos_ids


def postprocess_completion(completion: str, benchmark: str | None = None) -> str:
    text = completion.strip()
    for role_prefix in ("assistant", "system", "user"):
        if text == role_prefix:
            text = ""
            break
        if text.startswith(f"{role_prefix}\n"):
            text = text[len(role_prefix):].strip()
    if "<|start_header_id|>" in text or "<|end_header_id|>" in text:
        text = text.replace("<|start_header_id|>", "").replace("<|end_header_id|>", "").strip()
    if benchmark in {"samsum", "xsum"}:
        instruction_prefixes = (
            "Summary:",
            "Answer:",
            "Question:",
            "Summarize the following dialogue in 1-2 sentences. Return only the summary.",
            "Summarize the following dialogue in 1-2 sentences. Return only the summary text.",
            "Summarize the following news article in exactly one sentence. Return only the summary text.",
        )
        for prefix in instruction_prefixes:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        return text.split("\n")[0].strip()
    if benchmark == "spider":
        if "```" in text:
            parts = text.split("```")
            for part in parts:
                stripped = part.strip()
                if stripped.lower().startswith("sql"):
                    stripped = stripped[3:].strip()
                if stripped.upper().startswith(("SELECT ", "WITH ", "INSERT ", "UPDATE ", "DELETE ")):
                    text = stripped
                    break
        text = text.replace("Answer:", "").replace("SQL:", "").strip()
        sql_lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not sql_lines:
            return ""
        if sql_lines[0].lower() == "sql":
            sql_lines = sql_lines[1:]
        return " ".join(sql_lines).rstrip(";").strip()
    if benchmark == "hellaswag":
        text = text.replace("Answer:", "").strip()
        first_line = text.splitlines()[0].strip()
        match = re.search(r"\b([ABCD])\b", first_line, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
        return first_line[:1].upper()
    if benchmark == "bfcl":
        return text
    if benchmark == "cuad":
        for prefix in ("Answer:", "Final Answer:"):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        return text
    return text


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_inference_results(
    *,
    examples: list[dict[str, Any]],
    predictions: list[str],
) -> list[InferenceResult]:
    return [
        InferenceResult(
            id=str(example.get("id", "unknown")),
            input=example["input"],
            output=prediction,
            expected=example.get("expected"),
            metadata=example.get("metadata", {}),
        )
        for example, prediction in zip(examples, predictions)
    ]


def _load_transformers_stack():
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    return {
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
        "Trainer": Trainer,
        "TrainingArguments": TrainingArguments,
        "LoraConfig": LoraConfig,
        "PeftModel": PeftModel,
        "get_peft_model": get_peft_model,
        "DPOConfig": DPOConfig,
        "DPOTrainer": DPOTrainer,
        "SFTConfig": SFTConfig,
        "SFTTrainer": SFTTrainer,
    }


def _load_dataset_module():
    from datasets import Dataset

    return Dataset


def _build_peft_config(config: Any):
    stack = _load_transformers_stack()
    return stack["LoraConfig"](
        r=config.lora.rank,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=config.lora.target_modules,
    )


def _load_tokenizer(model_name_or_path: str):
    stack = _load_transformers_stack()
    tokenizer = stack["AutoTokenizer"].from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_student_model(model_name_or_path: str):
    stack = _load_transformers_stack()
    return stack["AutoModelForCausalLM"].from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )


def _load_local_teacher_model(config: Any):
    stack = _load_transformers_stack()
    quant_config = stack["BitsAndBytesConfig"](
        load_in_4bit=config.local_teacher.load_in_4bit,
        bnb_4bit_quant_type=config.local_teacher.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    return stack["AutoModelForCausalLM"].from_pretrained(
        config.local_teacher.model_name_or_path,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )


def _load_adapter_model(base_model_name_or_path: str, adapter_path: Path):
    stack = _load_transformers_stack()
    tokenizer = _load_tokenizer(adapter_path.as_posix())
    tokenizer.padding_side = "left"
    base_model = _load_student_model(base_model_name_or_path)
    model = stack["PeftModel"].from_pretrained(base_model, adapter_path.as_posix())
    model.eval()
    return model, tokenizer


def _generate_completions(
    *,
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float = 1.0,
    batch_size: int = 8,
    progress_label: str | None = None,
    benchmark: str | None = None,
) -> list[str]:
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    outputs: list[str] = []
    total = len(prompts)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_prompts = prompts[start:end]
        if _tokenizer_uses_chat_template(tokenizer):
            inputs = tokenizer.apply_chat_template(
                [_build_chat_messages(prompt, benchmark) for prompt in batch_prompts],
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                truncation=True,
                return_tensors="pt",
                return_dict=True,
            ).to(device)
        else:
            rendered_batch = [render_prompt(prompt, benchmark) for prompt in batch_prompts]
            inputs = tokenizer(
                rendered_batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)
        generation = model.generate(
            **inputs,
            max_new_tokens=_benchmark_generation_max_new_tokens(benchmark, max_new_tokens),
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=_generation_eos_token_id(tokenizer),
        )
        input_seq_len = int(inputs["input_ids"].shape[1])
        for row_idx in range(end - start):
            completion = tokenizer.decode(
                generation[row_idx][input_seq_len:],
                skip_special_tokens=True,
            ).strip()
            completion = postprocess_completion(completion, benchmark)
            if not completion:
                raise RuntimeError("Model generation returned an empty completion.")
            outputs.append(completion)
        if progress_label:
            print(
                f"[eval] {progress_label}: completed {end}/{total} prompts",
                flush=True,
            )
    return outputs


def _save_adapter(model: Any, tokenizer: Any, path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


class SFTObjectiveRunner:
    """Run SFT-style objectives with TRL SFTTrainer."""

    backend = "trl_sft"

    def run(
        self,
        *,
        base_model: str,
        objective: str,
        training_path: Path,
        run_dir: Path,
        config: Any,
    ) -> ObjectiveRunResult:
        stack = _load_transformers_stack()
        Dataset = _load_dataset_module()

        records = read_jsonl(training_path)
        tokenizer = _load_tokenizer(base_model)
        dataset = Dataset.from_list(
            [
                {
                    "text": _build_training_text(tokenizer, r["input"], r["output"], config.benchmark),
                }
                for r in records
            ]
        )
        model = _load_student_model(base_model)
        sft_config = stack["SFTConfig"](
            output_dir=str(run_dir / "trainer_output"),
            bf16=config.train.bf16,
            learning_rate=config.train.learning_rate,
            per_device_train_batch_size=config.train.batch_size,
            gradient_accumulation_steps=config.train.gradient_accumulation_steps,
            num_train_epochs=config.train.num_train_epochs,
            max_length=config.train.max_seq_length,
            packing=False,
            save_strategy="no",
            report_to=[],
            logging_steps=5,
            label_smoothing_factor=(
                config.hparams.label_smoothing_epsilon if objective == "sft_label_smoothed" else 0.0
            ),
        )
        trainer = stack["SFTTrainer"](
            model=model,
            args=sft_config,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=_build_peft_config(config),
            formatting_func=lambda record: record["text"],
        )
        trainer.add_callback(ObjectiveProgressCallback(objective))
        trainer.train()

        print(f"[train] {objective}: saving adapter", flush=True)
        adapter_path = _save_adapter(trainer.model, tokenizer, run_dir / "adapter")
        print(f"[train] {objective}: releasing training memory", flush=True)
        release_torch_memory(trainer, model)
        return ObjectiveRunResult(
            objective=objective,
            model_id=str(adapter_path),
            backend=self.backend,
            training_path=training_path,
            adapter_path=adapter_path,
            metadata={
                "n_train_examples": len(records),
                "eval_batch_size": config.train.eval_batch_size,
                "benchmark": config.benchmark,
            },
        )

    def predict(self, *, base_model: str, result: ObjectiveRunResult, prompts: list[str], max_new_tokens: int) -> list[str]:
        model, tokenizer = _load_adapter_model(base_model, result.adapter_path)
        return _generate_completions(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            batch_size=int(result.metadata.get("eval_batch_size", 8)),
            progress_label=f"{result.objective} eval",
            benchmark=result.metadata.get("benchmark"),
        )


class TokenKDTrainer:
    """Custom Trainer for strict offline token-level KD."""

    def __init__(self, *, model: Any, tokenizer: Any, train_dataset: Any, run_dir: Path, config: Any, weighted: bool):
        stack = _load_transformers_stack()
        self._trainer = stack["Trainer"](
            model=model,
            args=stack["TrainingArguments"](
                output_dir=str(run_dir / "trainer_output"),
                bf16=config.train.bf16,
                learning_rate=config.train.learning_rate,
                per_device_train_batch_size=config.train.batch_size,
                gradient_accumulation_steps=config.train.gradient_accumulation_steps,
                num_train_epochs=config.train.num_train_epochs,
                save_strategy="no",
                report_to=[],
                logging_steps=5,
                remove_unused_columns=False,
            ),
            train_dataset=train_dataset,
            processing_class=tokenizer,
            data_collator=lambda features: _kd_collator(features, tokenizer.pad_token_id),
        )
        def compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
            loss = _compute_kd_loss(
                model=model,
                inputs=inputs,
                kd_alpha=config.hparams.kd_alpha,
                kd_temperature=config.hparams.kd_temperature,
                confidence_floor=config.hparams.confidence_floor,
                weighted=weighted,
            )
            if return_outputs:
                return loss, None
            return loss

        self._trainer.compute_loss = compute_loss
        self._trainer.add_callback(ObjectiveProgressCallback("token_kd_confidence_weighted" if weighted else "token_kd"))
        self.model = model

    def train(self) -> None:
        self._trainer.train()


class TokenKDObjectiveRunner:
    """Run exact offline KD with sparse teacher traces."""

    backend = "hf_kd"

    def __init__(self, weighted: bool):
        self.weighted = weighted

    def run(
        self,
        *,
        base_model: str,
        objective: str,
        training_path: Path,
        run_dir: Path,
        config: Any,
    ) -> ObjectiveRunResult:
        Dataset = _load_dataset_module()
        records = read_jsonl(training_path)
        tokenizer = _load_tokenizer(base_model)
        processed: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for record in records:
            try:
                processed.append(
                    _preprocess_kd_record(
                        record=record,
                        tokenizer=tokenizer,
                        max_seq_length=config.train.max_seq_length,
                        benchmark=config.benchmark,
                    )
                )
            except Exception as exc:
                rejected.append(
                    {
                        "id": record.get("id"),
                        "input": record.get("input"),
                        "output": record.get("output"),
                        "error": str(exc),
                    }
                )
        if not processed:
            raise RuntimeError("No valid KD training records remained after alignment checks.")
        if rejected:
            write_jsonl(rejected, run_dir / "rejected_kd_records.jsonl")
        dataset = Dataset.from_list(processed)
        model = _load_student_model(base_model)
        model = _load_transformers_stack()["get_peft_model"](model, _build_peft_config(config))
        trainer = TokenKDTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dataset,
            run_dir=run_dir,
            config=config,
            weighted=self.weighted,
        )
        trainer.train()

        adapter_path = _save_adapter(model, tokenizer, run_dir / "adapter")
        release_torch_memory(trainer, model)
        return ObjectiveRunResult(
            objective=objective,
            model_id=str(adapter_path),
            backend=self.backend,
            training_path=training_path,
            adapter_path=adapter_path,
            metadata={
                "n_train_examples": len(processed),
                "n_rejected_examples": len(rejected),
                "weighted": self.weighted,
                "eval_batch_size": config.train.eval_batch_size,
                "benchmark": config.benchmark,
            },
        )

    def predict(self, *, base_model: str, result: ObjectiveRunResult, prompts: list[str], max_new_tokens: int) -> list[str]:
        model, tokenizer = _load_adapter_model(base_model, result.adapter_path)
        return _generate_completions(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            batch_size=int(result.metadata.get("eval_batch_size", 8)),
            progress_label=f"{result.objective} eval",
            benchmark=result.metadata.get("benchmark"),
        )


class DPOObjectiveRunner:
    """Run DPO directly from the base instruct model."""

    backend = "trl_dpo"

    def run(
        self,
        *,
        base_model: str,
        objective: str,
        training_path: Path,
        run_dir: Path,
        config: Any,
    ) -> ObjectiveRunResult:
        stack = _load_transformers_stack()
        Dataset = _load_dataset_module()
        tokenizer = _load_tokenizer(base_model)
        model = _load_student_model(base_model)

        dataset = Dataset.from_list(read_jsonl(training_path))
        dpo_config = stack["DPOConfig"](
            output_dir=str(run_dir / "trainer_output"),
            bf16=config.train.bf16,
            learning_rate=config.train.dpo_learning_rate,
            per_device_train_batch_size=config.train.batch_size,
            gradient_accumulation_steps=config.train.gradient_accumulation_steps,
            num_train_epochs=config.train.num_train_epochs,
            save_strategy="no",
            report_to=[],
            logging_steps=5,
            max_length=config.train.max_seq_length,
            beta=config.hparams.dpo_beta,
        )
        trainer = stack["DPOTrainer"](
            model=model,
            ref_model=None,
            args=dpo_config,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=_build_peft_config(config),
        )
        trainer.add_callback(ObjectiveProgressCallback(objective))
        trainer.train()

        print(f"[train] {objective}: saving adapter", flush=True)
        adapter_path = _save_adapter(trainer.model, tokenizer, run_dir / "adapter")
        print(f"[train] {objective}: releasing training memory", flush=True)
        release_torch_memory(trainer, model)
        return ObjectiveRunResult(
            objective=objective,
            model_id=str(adapter_path),
            backend=self.backend,
            training_path=training_path,
            adapter_path=adapter_path,
            metadata={
                "n_train_examples": len(dataset),
                "beta": config.hparams.dpo_beta,
                "eval_batch_size": config.train.eval_batch_size,
                "benchmark": config.benchmark,
            },
        )

    def predict(self, *, base_model: str, result: ObjectiveRunResult, prompts: list[str], max_new_tokens: int) -> list[str]:
        model, tokenizer = _load_adapter_model(base_model, result.adapter_path)
        return _generate_completions(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            batch_size=int(result.metadata.get("eval_batch_size", 8)),
            progress_label=f"{result.objective} eval",
            benchmark=result.metadata.get("benchmark"),
        )


class GKDObjectiveRunner:
    """Run exact TRL experimental GKD with a local quantized teacher."""

    backend = "trl_experimental_gkd"

    def run(
        self,
        *,
        base_model: str,
        objective: str,
        training_path: Path,
        run_dir: Path,
        config: Any,
    ) -> ObjectiveRunResult:
        from trl.experimental.gkd import GKDConfig, GKDTrainer

        Dataset = _load_dataset_module()
        tokenizer = _load_tokenizer(base_model)
        student = _load_student_model(base_model)
        teacher = _load_local_teacher_model(config)

        records = read_jsonl(training_path)
        dataset = Dataset.from_list(
            [
                {
                    "messages": [
                        {"role": "user", "content": render_prompt(record["input"], config.benchmark)},
                        {"role": "assistant", "content": record["output"]},
                    ]
                }
                for record in records
            ]
        )
        gkd_config = GKDConfig(
            output_dir=str(run_dir / "trainer_output"),
            bf16=config.train.bf16,
            learning_rate=config.train.learning_rate,
            per_device_train_batch_size=config.train.batch_size,
            gradient_accumulation_steps=config.train.gradient_accumulation_steps,
            num_train_epochs=config.train.num_train_epochs,
            save_strategy="no",
            report_to=[],
            logging_steps=5,
            max_length=config.train.max_seq_length,
            temperature=config.hparams.kd_temperature,
            lmbda=config.hparams.gkd_lambda,
            beta=config.hparams.gkd_beta,
            max_new_tokens=_benchmark_generation_max_new_tokens(
                config.benchmark,
                config.endpoint_teacher.max_new_tokens,
            ),
            seq_kd=False,
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
        )
        trainer = GKDTrainer(
            model=student,
            teacher_model=teacher,
            args=gkd_config,
            processing_class=tokenizer,
            train_dataset=dataset,
            peft_config=_build_peft_config(config),
        )
        trainer.add_callback(ObjectiveProgressCallback(objective))
        trainer.train()

        print(f"[train] {objective}: saving adapter", flush=True)
        adapter_path = _save_adapter(trainer.model, tokenizer, run_dir / "adapter")
        print(f"[train] {objective}: releasing training memory", flush=True)
        release_torch_memory(trainer, student, teacher)
        return ObjectiveRunResult(
            objective=objective,
            model_id=str(adapter_path),
            backend=self.backend,
            training_path=training_path,
            adapter_path=adapter_path,
            metadata={
                "n_train_examples": len(records),
                "lambda": config.hparams.gkd_lambda,
                "beta": config.hparams.gkd_beta,
                "eval_batch_size": config.train.eval_batch_size,
                "benchmark": config.benchmark,
            },
        )

    def predict(self, *, base_model: str, result: ObjectiveRunResult, prompts: list[str], max_new_tokens: int) -> list[str]:
        model, tokenizer = _load_adapter_model(base_model, result.adapter_path)
        return _generate_completions(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            batch_size=int(result.metadata.get("eval_batch_size", 8)),
            progress_label=f"{result.objective} eval",
            benchmark=result.metadata.get("benchmark"),
        )


def build_dpo_pairs_from_base_student(
    *,
    base_model: str,
    teacher_records: list[dict[str, Any]],
    max_new_tokens: int,
    benchmark: str | None = None,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    tokenizer = _load_tokenizer(base_model)
    model = _load_student_model(base_model)
    rejected = _generate_completions(
        model=model,
        tokenizer=tokenizer,
        prompts=[record["input"] for record in teacher_records],
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        batch_size=batch_size,
        progress_label=f"{benchmark or 'decoder'} dpo pair generation",
        benchmark=benchmark,
    )
    release_torch_memory(model)
    return [
        {
            "prompt": _build_dpo_prompt_text(tokenizer, record["input"], benchmark),
            "chosen": record["output"],
            "rejected": rejected_text,
        }
        for record, rejected_text in zip(teacher_records, rejected)
    ]


def _preprocess_kd_record(
    *,
    record: dict[str, Any],
    tokenizer: Any,
    max_seq_length: int,
    benchmark: str | None = None,
) -> dict[str, Any]:
    target_text = record["output"]
    prompt_ids = _build_prompt_token_ids(tokenizer, record["input"], benchmark)
    target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]

    sparse_ids, sparse_logprobs = _convert_teacher_sparse_traces(
        traces=record["teacher_token_traces"],
        tokenizer=tokenizer,
        target_text=target_text,
    )
    if len(sparse_ids) != len(target_ids):
        raise ValueError("Teacher token trace length does not match the student target length.")
    decoded_first = [ids[0] for ids in sparse_ids]
    if decoded_first != target_ids:
        raise ValueError("Teacher token trace alignment failed against the student tokenizer.")

    input_ids = prompt_ids + target_ids
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt_ids) + target_ids
    if len(input_ids) > max_seq_length:
        raise ValueError(
            f"Tokenized example length {len(input_ids)} exceeds max_seq_length={max_seq_length}."
        )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "teacher_sparse_ids": sparse_ids,
        "teacher_sparse_logprobs": sparse_logprobs,
        "teacher_confidence": float(record["teacher_confidence"]),
    }


def _incremental_token_ids(*, tokenizer: Any, prefix_text: str, token_text: str) -> list[int]:
    before_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
    after_ids = tokenizer(prefix_text + token_text, add_special_tokens=False)["input_ids"]
    return after_ids[len(before_ids):]


def _convert_teacher_sparse_traces(
    *,
    traces: list[dict[str, Any]],
    tokenizer: Any,
    target_text: str,
) -> tuple[list[list[int]], list[list[float]]]:
    target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
    sparse_ids: list[list[int]] = []
    sparse_logprobs: list[list[float]] = []
    target_pos = 0
    for trace in traces:
        primary_token = str(trace["token"])
        primary_id = trace.get("token_id")
        if primary_id is None:
            raise ValueError("Teacher trace is missing token_id. Regenerate teacher supervision artifacts.")
        primary_id = int(primary_id)
        if primary_id >= 128000:
            continue
        if primary_token.startswith("<|") and primary_token.endswith("|>"):
            continue
        if target_pos >= len(target_ids):
            raise ValueError("Teacher token trace extends beyond the tokenized target text.")
        if primary_id != target_ids[target_pos]:
            raise ValueError("Teacher token trace alignment failed against the student tokenizer.")

        candidates = [trace] + trace["top_logprobs"]
        ids_row: list[int] = [primary_id]
        logprobs_row: list[float] = [float(trace["logprob"])]
        seen: set[int] = {primary_id}
        for candidate in candidates:
            token_text = str(candidate["token"])
            token_id = candidate.get("token_id")
            if token_id is None:
                continue
            token_id = int(token_id)
            if token_id >= 128000:
                continue
            if token_text.startswith("<|") and token_text.endswith("|>"):
                continue
            if token_id in seen:
                continue
            seen.add(token_id)
            ids_row.append(token_id)
            logprobs_row.append(float(candidate["logprob"]))
        sparse_ids.append(ids_row)
        sparse_logprobs.append(logprobs_row)
        target_pos += 1
    return sparse_ids, sparse_logprobs


def _kd_collator(features: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    max_len = max(len(feature["input_ids"]) for feature in features)
    batch = {
        "input_ids": [],
        "attention_mask": [],
        "labels": [],
        "teacher_sparse_ids": [],
        "teacher_sparse_logprobs": [],
        "teacher_confidence": [],
    }
    for feature in features:
        pad = max_len - len(feature["input_ids"])
        batch["input_ids"].append(feature["input_ids"] + [pad_token_id] * pad)
        batch["attention_mask"].append(feature["attention_mask"] + [0] * pad)
        batch["labels"].append(feature["labels"] + [-100] * pad)
        batch["teacher_sparse_ids"].append(feature["teacher_sparse_ids"])
        batch["teacher_sparse_logprobs"].append(feature["teacher_sparse_logprobs"])
        batch["teacher_confidence"].append(feature["teacher_confidence"])
    return {
        "input_ids": torch.tensor(batch["input_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
        "labels": torch.tensor(batch["labels"], dtype=torch.long),
        "teacher_sparse_ids": batch["teacher_sparse_ids"],
        "teacher_sparse_logprobs": batch["teacher_sparse_logprobs"],
        "teacher_confidence": torch.tensor(batch["teacher_confidence"], dtype=torch.float32),
    }


def _compute_kd_loss(
    *,
    model: Any,
    inputs: dict[str, Any],
    kd_alpha: float,
    kd_temperature: float,
    confidence_floor: float,
    weighted: bool,
):
    teacher_sparse_ids = inputs.pop("teacher_sparse_ids")
    teacher_sparse_logprobs = inputs.pop("teacher_sparse_logprobs")
    teacher_confidence = inputs.pop("teacher_confidence")
    outputs = model(**inputs)
    logits = outputs.logits
    labels = inputs["labels"]

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    ce_per_token = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(shift_labels.shape)
    supervised_mask = (shift_labels != -100).to(shift_logits.dtype)
    ce_per_example = (
        (ce_per_token * supervised_mask).sum(dim=1)
        / supervised_mask.sum(dim=1).clamp_min(1.0)
    )

    kd_per_example = _sparse_forward_kl(
        student_logits=shift_logits,
        shift_labels=shift_labels,
        teacher_sparse_ids=teacher_sparse_ids,
        teacher_sparse_logprobs=teacher_sparse_logprobs,
        temperature=kd_temperature,
    )
    per_example_loss = (
        kd_alpha * ce_per_example
        + (1 - kd_alpha) * (kd_temperature ** 2) * kd_per_example
    )
    if weighted:
        example_weights = torch.clamp(teacher_confidence, min=confidence_floor)
        return (per_example_loss * example_weights).mean()
    return per_example_loss.mean()


def _sparse_forward_kl(
    *,
    student_logits: torch.Tensor,
    shift_labels: torch.Tensor,
    teacher_sparse_ids: list[list[list[int]]],
    teacher_sparse_logprobs: list[list[list[float]]],
    temperature: float,
) -> torch.Tensor:
    batch_losses: list[torch.Tensor] = []
    for batch_idx in range(student_logits.shape[0]):
        target_positions = torch.nonzero(
            shift_labels[batch_idx] != -100,
            as_tuple=False,
        ).flatten()
        if len(teacher_sparse_ids[batch_idx]) > int(target_positions.numel()):
            raise RuntimeError("KD teacher trace is longer than the supervised target span.")

        example_total = student_logits.new_tensor(0.0)
        example_count = 0
        for pos, ids in enumerate(teacher_sparse_ids[batch_idx]):
            if pos >= int(target_positions.numel()):
                break
            student_pos = int(target_positions[pos].item())
            if shift_labels[batch_idx, student_pos].item() != ids[0]:
                raise RuntimeError("KD teacher trace is not aligned to the supervised label span.")
            teacher_probs = torch.tensor(
                [math.exp(value / temperature) for value in teacher_sparse_logprobs[batch_idx][pos]],
                device=student_logits.device,
                dtype=student_logits.dtype,
            )
            teacher_probs = teacher_probs / teacher_probs.sum()
            subset_logits = student_logits[batch_idx, student_pos, ids] / temperature
            student_subset_log_probs = F.log_softmax(subset_logits, dim=-1)
            example_total = example_total + torch.sum(
                teacher_probs * (torch.log(teacher_probs + 1e-8) - student_subset_log_probs)
            )
            example_count += 1
        if example_count == 0:
            batch_losses.append(student_logits.new_tensor(0.0))
        else:
            batch_losses.append(example_total / example_count)
    if not batch_losses:
        raise RuntimeError("No valid KD positions were available in the batch.")
    return torch.stack(batch_losses)
