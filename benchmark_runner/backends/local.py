"""Local LoRA training backend.

Fine-tunes the student model on the caller's GPU via the HuggingFace +
PEFT + TRL stack, then runs greedy inference against the resulting
adapter. Implements the same ``TrainingBackend`` protocol as ``tinker``
and ``private_http`` so it is a drop-in replacement.

Requires the ``[train]`` extra:
    pip install -e ".[train]"

Hardware:
    The 1B/7B Llama students used in the paper fit on a single 24 GB
    CUDA GPU under LoRA (r=16). Larger configurations need
    correspondingly more VRAM. Falls back to CPU only for the ``--mock``
    smoke-test path; real training requires CUDA.
"""

from __future__ import annotations

import functools
import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from .base import TrainResult
from .private_http import _row_to_messages  # shared chat-template logic

logger = logging.getLogger(__name__)


_DEFAULT_MAX_NEW_TOKENS = 2048
_DEFAULT_GRAD_ACCUM = 8


class LocalBackend:
    """TrainingBackend implemented via local HuggingFace + PEFT LoRA SFT."""

    def __init__(
        self,
        api_key: str | None = None,            # ignored; kept for CLI parity
        api_url: str | None = None,            # ignored; kept for CLI parity
        task_type: str = "generic",
        labels: list[str] | None = None,
        artifacts_root: Path | None = None,
        device: str | None = None,
        bf16: bool = True,
        gradient_accumulation_steps: int = _DEFAULT_GRAD_ACCUM,
    ):
        self._task_type = task_type
        self._labels = labels or []
        self._artifacts_root = Path(
            artifacts_root or Path.cwd() / "artifacts" / "local_train"
        ).resolve()
        self._artifacts_root.mkdir(parents=True, exist_ok=True)
        self._gradient_accumulation_steps = gradient_accumulation_steps
        self._bf16 = bf16
        self._device = device  # autodetected if None
        # adapter_path -> cached (model, tokenizer) for evaluate()
        self._loaded: dict[str, tuple[Any, Any]] = {}

    # -- helpers --------------------------------------------------------------

    def _resolve_device(self) -> str:
        if self._device is not None:
            return self._device
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "Local backend requires `torch`. Install with: pip install -e .[train]"
            ) from exc
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _build_chat_dataset(
        self, training_file: Path, canonical_system_prompt: str | None,
    ) -> list[dict[str, Any]]:
        """Convert any JSONL into a list of {"messages": [...]} examples."""
        rows: list[dict[str, Any]] = []
        with open(training_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "messages" in row:
                    msgs = list(row["messages"])
                    roles = {m.get("role") for m in msgs}
                    if "assistant" not in roles:
                        expected = row.get("expected") or row.get("output", "")
                        if expected:
                            msgs.append({"role": "assistant", "content": str(expected)})
                else:
                    msgs = _row_to_messages(row, labels=self._labels)
                if canonical_system_prompt is not None:
                    replaced = False
                    for msg in msgs:
                        if msg.get("role") == "system":
                            msg["content"] = canonical_system_prompt
                            replaced = True
                            break
                    if not replaced:
                        msgs.insert(0, {"role": "system", "content": canonical_system_prompt})
                rows.append({"messages": msgs})
        return rows

    @functools.lru_cache(maxsize=2)
    def _load_base(self, base_model: str) -> tuple[Any, Any]:
        """Load and cache the tokenizer + base CausalLM."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Local backend requires `transformers`. Install: pip install -e .[train]"
            ) from exc

        device = self._resolve_device()
        logger.info("Local backend: loading %s onto %s", base_model, device)
        tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        dtype = torch.bfloat16 if (self._bf16 and device == "cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        if device != "cpu":
            model = model.to(device)
        return tok, model

    # -- TrainingBackend interface --------------------------------------------

    def train(
        self,
        base_model: str,
        training_file: Path,
        name: str,
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        lora_rank: int = 16,
        canonical_system_prompt: str | None = None,
    ) -> TrainResult:
        try:
            from peft import LoraConfig, get_peft_model
            from trl import SFTConfig, SFTTrainer
        except ImportError as exc:
            raise ImportError(
                "Local backend requires `peft` and `trl`. "
                "Install with: pip install -e .[train]"
            ) from exc

        tokenizer, base = self._load_base(base_model)
        records = self._build_chat_dataset(training_file, canonical_system_prompt)
        if not records:
            raise RuntimeError(f"Training file {training_file} is empty.")

        from datasets import Dataset
        ds = Dataset.from_list(records)

        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=2 * lora_rank,
            lora_dropout=0.05,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora_cfg)

        run_dir = self._artifacts_root / f"{name}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        run_dir.mkdir(parents=True, exist_ok=True)

        sft_config = SFTConfig(
            output_dir=str(run_dir / "trainer"),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=self._gradient_accumulation_steps,
            learning_rate=learning_rate,
            bf16=self._bf16 and self._resolve_device() == "cuda",
            logging_steps=10,
            save_strategy="no",
            report_to=[],
            max_seq_length=4096,
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=ds,
            tokenizer=tokenizer,
        )
        train_result = trainer.train()
        final_loss = float(train_result.training_loss) if train_result.training_loss else None

        adapter_path = run_dir / "adapter"
        model.save_pretrained(str(adapter_path))
        tokenizer.save_pretrained(str(adapter_path))

        # Free the trainer-attached model; evaluate() will reload via PeftModel.
        del trainer
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

        return TrainResult(
            model_id=str(adapter_path),
            weights_path=str(adapter_path),
            final_loss=final_loss,
            metadata={"run_dir": str(run_dir), "base_model": base_model},
        )

    def train_many(self, jobs: list[dict[str, Any]]) -> list[TrainResult | None]:
        """Sequential — local GPU rarely benefits from concurrent training."""
        results: list[TrainResult | None] = []
        for job in jobs:
            try:
                results.append(self.train(**job))
            except Exception as exc:
                logger.exception("Local training failed for %s: %s", job.get("name"), exc)
                results.append(None)
        return results

    def evaluate(
        self,
        model_id: str,
        eval_dataset_path: Path,
        dataset_name_prefix: str,
        task_type: str | None = None,
        max_examples: int | None = None,
    ) -> dict[str, Any]:
        return self.evaluate_many([{
            "model_id": model_id,
            "eval_dataset_path": eval_dataset_path,
            "dataset_name_prefix": dataset_name_prefix,
            "task_type": task_type,
            "max_examples": max_examples,
        }])[0]

    def evaluate_many(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self._evaluate_one(**j) for j in jobs]

    def _evaluate_one(
        self,
        model_id: str,
        eval_dataset_path: Path,
        dataset_name_prefix: str,
        task_type: str | None = None,
        max_examples: int | None = None,
    ) -> dict[str, Any]:
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Local backend requires `peft`. Install: pip install -e .[train]"
            ) from exc

        adapter_path = Path(model_id)
        if not adapter_path.exists():
            raise FileNotFoundError(
                f"Local adapter path not found: {adapter_path}. "
                "Local backend evaluate() expects model_id to be the adapter directory "
                "produced by train()."
            )

        if str(adapter_path) in self._loaded:
            tokenizer, model = self._loaded[str(adapter_path)]
        else:
            adapter_cfg = json.loads((adapter_path / "adapter_config.json").read_text())
            base_model_name = adapter_cfg.get("base_model_name_or_path")
            if base_model_name is None:
                raise RuntimeError(f"adapter_config.json missing base_model_name_or_path")

            device = self._resolve_device()
            tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            dtype = torch.bfloat16 if (self._bf16 and device == "cuda") else torch.float32
            base = AutoModelForCausalLM.from_pretrained(
                base_model_name, torch_dtype=dtype, trust_remote_code=True,
            )
            model = PeftModel.from_pretrained(base, str(adapter_path))
            if device != "cpu":
                model = model.to(device)
            model.eval()
            self._loaded[str(adapter_path)] = (tokenizer, model)

        examples = self._load_eval_examples(eval_dataset_path, max_examples)
        predictions: list[dict[str, Any]] = []
        n_correct = 0
        total_tokens = 0
        device = next(model.parameters()).device

        for ex in examples:
            prompt = tokenizer.apply_chat_template(
                ex["messages"], add_generation_prompt=True, tokenize=False,
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=_DEFAULT_MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            generated = tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True,
            ).strip()
            total_tokens += int(out.shape[1])
            expected = ex.get("expected") or ""
            correct = bool(expected) and generated.strip().lower() == expected.strip().lower()
            if correct:
                n_correct += 1
            predictions.append({
                "text": ex.get("input", ""),
                "correct": correct,
                "expected_response": expected,
                "generated_response": generated,
            })

        total = len(predictions)
        return {
            "model_id": model_id,
            "dataset_name": dataset_name_prefix,
            "status": "complete",
            "accuracy": n_correct / total if total else 0.0,
            "f1_score": None,
            "precision_score": None,
            "recall_score": None,
            "bleu_score": None,
            "rouge_l_score": None,
            "sample_count": total,
            "error_count": 0,
            "total_tokens": total_tokens,
            "predictions": predictions,
            "failed_examples": [],
        }

    def _load_eval_examples(
        self, path: Path, max_examples: int | None = None,
    ) -> list[dict[str, Any]]:
        """Mirror of the cloud adapter._load_eval_examples for chat-template parity."""
        examples: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_examples and i >= max_examples:
                    break
                row = json.loads(line.strip())
                msgs = _row_to_messages(row, labels=self._labels)
                prompt_messages = [m for m in msgs if m["role"] != "assistant"]
                examples.append({
                    "id": row.get("id", f"example_{i}"),
                    "input": row.get("input", row.get("text", "")),
                    "expected": row.get("expected", row.get("label", "")),
                    "messages": prompt_messages,
                })
        return examples
