"""Strict configuration for the decoder-objective pilot."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


DecoderObjective = Literal[
    "sft_hard",
    "token_kd",
    "token_kd_confidence_weighted",
    "sft_label_smoothed",
    "gkd",
    "pseudo_preference_dpo",
]

PILOT_BENCHMARKS = {"gsm8k", "spider", "cuad", "bfcl", "xsum", "hellaswag"}
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class TeacherEndpointConfig(BaseModel):
    """Teacher endpoint settings for generation and offline KD supervision."""

    provider: str = Field(default="openai")
    model: str = Field(default="meta-llama/Llama-3.3-70B-Instruct")
    base_url: str | None = Field(default=None)
    api_key: str | None = Field(default=None)
    api_key_env: str = Field(default="OPENAI_API_KEY")
    top_k_logprobs: int = Field(default=5, ge=1, le=20)
    max_new_tokens: int = Field(default=512, ge=1)

    @field_validator("top_k_logprobs")
    @classmethod
    def validate_top_k_logprobs(cls, value: int) -> int:
        if value > 5:
            raise ValueError("Current teacher endpoint only supports top_k_logprobs up to 5.")
        return value


class LocalTeacherConfig(BaseModel):
    """Local teacher settings for on-policy GKD."""

    model_name_or_path: str = Field(default="meta-llama/Llama-3.3-70B-Instruct")
    load_in_4bit: bool = Field(default=True)
    bnb_4bit_quant_type: str = Field(default="nf4")
    bnb_4bit_compute_dtype: str = Field(default="bfloat16")


class LoRAConfig(BaseModel):
    """Shared LoRA configuration."""

    rank: int = Field(default=16, ge=1)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    target_modules: list[str] = Field(default_factory=lambda: TARGET_MODULES.copy())


class TrainingDefaults(BaseModel):
    """Default optimizer and batching settings."""

    learning_rate: float = Field(default=2e-5, gt=0)
    dpo_learning_rate: float = Field(default=5e-6, gt=0)
    batch_size: int = Field(default=1, ge=1)
    gradient_accumulation_steps: int = Field(default=16, ge=1)
    num_train_epochs: int = Field(default=3, ge=1)
    max_seq_length: int = Field(default=2048, ge=128)
    bf16: bool = Field(default=True)
    eval_batch_size: int = Field(default=8, ge=1)


class ObjectiveHyperparameters(BaseModel):
    """Objective-specific defaults chosen for the pilot."""

    kd_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    kd_temperature: float = Field(default=2.0, gt=0.0)
    confidence_floor: float = Field(default=0.05, ge=0.0, le=1.0)
    label_smoothing_epsilon: float = Field(default=0.05, ge=0.0, le=1.0)
    gkd_lambda: float = Field(default=0.5, ge=0.0, le=1.0)
    gkd_beta: float = Field(default=0.0, ge=0.0, le=1.0)
    dpo_beta: float = Field(default=0.1, gt=0.0)


class DecoderObjectivePilotConfig(BaseModel):
    """Top-level configuration for one pilot run."""

    benchmark: str
    objective: DecoderObjective
    test_set_path: Path
    student_model_name_or_path: str = Field(default="meta-llama/Llama-3.1-8B-Instruct")
    seed_data_dir: Path = Field(default=Path("./artifacts/training_objectives/seed_data"))
    output_root: Path = Field(default=Path("./artifacts/training_objectives/pilot"))
    seed: int = Field(default=42)
    num_train_samples: int = Field(default=100, ge=1)
    seed_examples_per_prompt: int = Field(default=5, ge=1)
    require_unique_seed_groups: bool = Field(default=True)
    max_eval_examples: int = Field(default=200, ge=1)
    endpoint_teacher: TeacherEndpointConfig = Field(default_factory=TeacherEndpointConfig)
    local_teacher: LocalTeacherConfig = Field(default_factory=LocalTeacherConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    train: TrainingDefaults = Field(default_factory=TrainingDefaults)
    hparams: ObjectiveHyperparameters = Field(default_factory=ObjectiveHyperparameters)

    @field_validator("benchmark")
    @classmethod
    def validate_benchmark(cls, value: str) -> str:
        if value not in PILOT_BENCHMARKS:
            raise ValueError(
                f"Pilot only supports {sorted(PILOT_BENCHMARKS)}; got {value!r}."
            )
        return value

    @field_validator("test_set_path")
    @classmethod
    def validate_test_path(cls, value: Path) -> Path:
        if not value.exists():
            raise ValueError(f"Test set path does not exist: {value}")
        return value

    @field_validator("seed_data_dir")
    @classmethod
    def validate_seed_dir(cls, value: Path) -> Path:
        if not value.exists():
            raise ValueError(f"Seed data directory does not exist: {value}")
        return value

    def get_seed_path(self) -> Path:
        seed_path = self.seed_data_dir / f"{self.benchmark}.jsonl"
        if not seed_path.exists():
            raise ValueError(f"Required seed file does not exist: {seed_path}")
        return seed_path

    def get_run_id(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{self.objective}_{timestamp}_seed{self.seed}"

    def get_run_dir(self) -> Path:
        return self.output_root / self.benchmark / self.objective / self.get_run_id()
