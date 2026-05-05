"""TrainingBackend protocol: the contract all backends must satisfy."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass
class TrainResult:
    """Returned by TrainingBackend.train()."""

    model_id: str
    weights_path: str | None
    final_loss: float | None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TrainingBackend(Protocol):
    """Minimal interface every training backend must implement."""

    def train(
        self,
        base_model: str,
        training_file: Path,
        name: str,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        lora_rank: int,
        canonical_system_prompt: str | None = None,
    ) -> TrainResult:
        """Fine-tune *base_model* on *training_file* and return a handle."""
        ...

    def train_many(
        self,
        jobs: list[dict[str, Any]],
    ) -> list[TrainResult | None]:
        """Submit and poll multiple training jobs concurrently.

        Default implementation falls back to sequential train() calls.
        Individual failures may be returned as ``None``.
        """
        return [self.train(**j) for j in jobs]

    def evaluate(
        self,
        model_id: str,
        eval_dataset_path: Path,
        dataset_name_prefix: str,
        task_type: str | None = None,
        max_examples: int | None = None,
    ) -> dict[str, Any]:
        """Run server-side evaluation and return metrics + predictions."""
        ...

    def evaluate_many(
        self,
        jobs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Submit and poll multiple evaluations concurrently.

        Default implementation falls back to sequential evaluate() calls.
        """
        return [self.evaluate(**j) for j in jobs]
