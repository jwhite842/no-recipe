"""Configuration models for the benchmark pipeline."""

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class TrainingSet(BaseModel):
    """A training dataset configuration."""

    name: str = Field(..., description="Identifier for this training set (e.g. 'toolA_v3')")
    path: Path = Field(..., description="Path to the training data file")

    @field_validator("path")
    @classmethod
    def validate_path_exists(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"Training set path does not exist: {v}")
        return v


class FineTuneParams(BaseModel):
    """Fine-tuning hyperparameters."""

    epochs: int = Field(default=100, ge=1, le=500)
    learning_rate: float = Field(default=2e-5, gt=0)
    batch_size: int = Field(default=8, ge=1)
    lora_rank: int | None = Field(default=16, description="LoRA rank, None for full fine-tuning")
    lora_alpha: int | None = Field(default=32)
    warmup_ratio: float = Field(default=0.1, ge=0, le=1)
    weight_decay: float = Field(default=0.01, ge=0)


class EvalParams(BaseModel):
    """Evaluation/inference parameters."""

    temperature: float = Field(default=0.0, ge=0, le=2)
    max_tokens: int = Field(default=2048, ge=1)
    top_p: float = Field(default=1.0, ge=0, le=1)
    stop_sequences: list[str] = Field(default_factory=list)
    output_format: str = Field(default="text", description="Inference output format: text or json")
    json_output_key: str = Field(
        default="answer",
        description="JSON key to use when output_format='json'",
    )
    num_fewshot: int = Field(
        default=0, ge=0,
        description="Number of few-shot examples to prepend during evaluation",
    )
    fewshot_as_multiturn: bool = Field(
        default=False,
        description="Format few-shot examples as multi-turn chat messages (required for instruct models)",
    )

    @field_validator("output_format")
    @classmethod
    def validate_output_format(cls, v: str) -> str:
        if isinstance(v, str):
            v = v.lower()
        if v not in {"text", "json"}:
            raise ValueError("output_format must be 'text' or 'json'")
        return v


class MetricsConfig(BaseModel):
    """Configuration for which metrics to compute."""

    exact_match: bool = Field(default=True)
    json_valid_rate: bool = Field(default=True)
    schema_pass_rate: bool = Field(default=False)
    contains_required_fields: bool = Field(default=True)
    length_stats: bool = Field(default=True)
    format_adherence: bool = Field(default=False)
    format_regex: str | None = Field(default=None, description="Regex pattern for format adherence")
    custom_evaluator: str | None = Field(default=None, description="Module path to custom evaluator")
    json_schema_path: Path | None = Field(default=None, description="Path to JSON schema file")
    required_fields: list[str] = Field(default_factory=list)
    d3_enabled: bool = Field(default=True, description="Compute D3 dataset-quality metrics during run-cmd")
    d3_embedding_model: str = Field(default="text-embedding-3-small")
    d3_judge_model: str = Field(default="meta-llama/Llama-3.3-70B-Instruct")
    d3_reference_max_examples: int = Field(default=2000, ge=1)
    d3_candidate_max_examples: int | None = Field(default=2000, ge=1)
    d3_difficulty_max_examples: int = Field(default=200, ge=1)
    d3_dependability_max_examples: int = Field(default=200, ge=1)
    d3_topk_logprobs: int = Field(default=10, ge=1)
    d3_upd_beta: float = Field(default=1.0, gt=0)


class BackendConfig(BaseModel):
    """Training-backend selection and credentials."""

    name: Literal["local", "tinker", "private_http"] = Field(default="local")
    api_key: str | None = Field(default=None, description="API key (overrides env vars)")
    api_url: str | None = Field(default=None, description="Override backend base URL")
    labels: list[str] | None = Field(
        default=None,
        description="Label set for structured private HTTP inference (NER / classification)",
    )


class BenchmarkConfig(BaseModel):
    """Main configuration for a benchmark run."""

    # Required inputs
    test_set_path: Path = Field(..., description="Path to the test set JSONL file")
    training_sets: list[TrainingSet] = Field(default_factory=list)
    target_model: str = Field(..., description="Model identifier")

    # Output configuration
    output_dir: Path = Field(default=Path("./artifacts"))

    # Evaluation settings
    max_eval_examples: int = Field(default=1000, ge=1)
    seed: int = Field(default=42)
    stratify_by: str | None = Field(default="category", description="Metadata field to stratify sampling by")

    # Fine-tuning and inference
    fine_tune_params: FineTuneParams = Field(default_factory=FineTuneParams)
    eval_params: EvalParams = Field(default_factory=EvalParams)

    # Metrics
    metrics: MetricsConfig = Field(default_factory=MetricsConfig)

    # Backend (replaces former tinker_api_key)
    backend: BackendConfig = Field(default_factory=BackendConfig)
    # Kept for backward compatibility; prefer backend.api_key
    tinker_api_key: str | None = Field(default=None, description="Deprecated — use backend.api_key")

    # Task-type awareness (generic | ner | classification | generation)
    task_type: str = Field(default="generic")

    # Preset benchmark name (e.g. "banking77")
    preset_benchmark: str | None = Field(default=None)

    # Optional pipeline features
    compare_train_stats: bool = Field(default=False, description="Run pairwise statistical comparison on training sets (lightweight)")
    eval_base: bool = Field(default=False, description="Also evaluate the un-finetuned base model")
    eval_mode_override: str | None = Field(default=None, description="Override preset eval_mode (generate or loglikelihood)")

    # Direct inference (bypass Structured server-side eval)
    inference_provider: str | None = Field(
        default=None,
        description="OpenAI-compatible provider for direct inference",
    )
    inference_api_key: str | None = Field(default=None, description="API key for inference provider")
    inference_api_url: str | None = Field(default=None, description="Override inference provider base URL")
    text_completion: bool = Field(
        default=False,
        description="Use /v1/completions (text) instead of /v1/chat/completions (chat). Required for base models.",
    )

    # Early stopping (cloud-adapter backend only)
    early_stopping: bool = Field(default=True, description="Enable early stopping on a validation split (cloud-adapter backend only)")
    val_fraction: float = Field(default=0.2, ge=0.01, le=0.5, description="Fraction of training data for validation")
    patience: int = Field(default=3, ge=1, description="Epochs without val improvement before stopping")

    # Advanced settings
    concurrency: int = Field(default=5, ge=1, description="Max concurrent inference requests")
    max_train_parallel: int = Field(default=2, ge=1, description="Max concurrent fine-tuning jobs")
    bootstrap_samples: int = Field(default=1000, description="Number of bootstrap samples for confidence intervals")
    enable_bootstrap: bool = Field(default=True)
    baseline_dataset: str | None = Field(default=None, description="Dataset name to use as baseline for pairwise comparisons")

    @field_validator("test_set_path")
    @classmethod
    def validate_test_path_exists(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"Test set path does not exist: {v}")
        return v

    def get_run_id(self) -> str:
        """Generate a unique run ID based on timestamp and seed."""
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"run_{timestamp}_seed{self.seed}"

    def to_metadata_dict(self) -> dict[str, Any]:
        """Convert config to metadata dict for report."""
        return {
            "target_model": self.target_model,
            "max_eval_examples": self.max_eval_examples,
            "seed": self.seed,
            "stratify_by": self.stratify_by,
            "fine_tune_params": self.fine_tune_params.model_dump(),
            "eval_params": self.eval_params.model_dump(),
            "training_sets": [ts.name for ts in self.training_sets],
            "bootstrap_enabled": self.enable_bootstrap,
            "bootstrap_samples": self.bootstrap_samples if self.enable_bootstrap else None,
            "backend": self.backend.name,
            "task_type": self.task_type,
            "num_fewshot": self.eval_params.num_fewshot,
            "fewshot_as_multiturn": self.eval_params.fewshot_as_multiturn,
            "d3_enabled": self.metrics.d3_enabled,
            "d3_embedding_model": self.metrics.d3_embedding_model,
            "d3_judge_model": self.metrics.d3_judge_model,
        }

    def resolve_api_key(self) -> str | None:
        """Return the effective API key for the selected backend."""
        if self.backend.api_key:
            return self.backend.api_key
        if self.backend.name == "private_http":
            return os.environ.get("BACKEND_API_KEY")
        return self.tinker_api_key or os.environ.get("TINKER_API_KEY")


def load_config_from_file(path: Path) -> BenchmarkConfig:
    """Load configuration from a JSON or YAML file."""
    import json

    with open(path) as f:
        if path.suffix in (".yaml", ".yml"):
            try:
                import yaml
                data = yaml.safe_load(f)
            except ImportError:
                raise ImportError("PyYAML required to load YAML config files. Install with: pip install pyyaml")
        else:
            data = json.load(f)

    return BenchmarkConfig(**data)
