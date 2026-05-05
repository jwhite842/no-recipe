"""Tinker backend — delegates to the existing tinker/ package."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console

from .base import TrainResult, TrainingBackend
from ..tinker.client import MockTinkerClient, TinkerClient, TinkerSamplingWrapper
from ..tinker.finetune import FineTuneManager
from ..tinker.inference import InferenceRunner, InferenceResult
from ..tinker.prompt_format import _row_to_messages


class TinkerBackend:
    """TrainingBackend implemented via Tinker's SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        console: Console | None = None,
        max_concurrency: int = 100,
        labels: list[str] | None = None,
        early_stopping: bool = False,
        val_fraction: float = 0.2,
        patience: int = 2,
    ):
        self._console = console or Console()
        if api_key == "mock-key":
            self._client = MockTinkerClient()
        else:
            self._client = TinkerClient(api_key=api_key)
        self._finetune_mgr = FineTuneManager(self._client, self._console)
        self._max_concurrency = max_concurrency
        self._labels = labels
        self._early_stopping = early_stopping
        self._val_fraction = val_fraction
        self._patience = patience
        self._sampling_clients: dict[str, TinkerSamplingWrapper] = {}

    # -- sampling client management ------------------------------------------

    def get_sampling_client(self, model_id: str) -> TinkerSamplingWrapper:
        """Create or retrieve a cached sampling client for *model_id*.

        For ``tinker://`` URIs (produced by training), the full path is passed
        as ``model_path`` to Tinker's service client so weights can be
        reloaded across sessions.  Any other value is treated as a
        base-model identifier (used for ``--eval-base``).
        """
        if model_id in self._sampling_clients:
            return self._sampling_clients[model_id]

        if model_id.startswith("tinker://"):
            client = self._client.create_sampling_client(model_path=model_id)
        else:
            client = self._client.create_sampling_client(base_model=model_id)

        self._sampling_clients[model_id] = client
        return client

    # -- TrainingBackend interface -------------------------------------------

    def train(
        self,
        base_model: str,
        training_file: Path,
        name: str,
        epochs: int = 100,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        lora_rank: int = 16,
        canonical_system_prompt: str | None = None,
    ) -> TrainResult:
        ft = self._finetune_mgr.finetune(
            base_model=base_model,
            training_file_path=training_file,
            training_set_name=name,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            lora_rank=lora_rank,
            labels=self._labels,
            canonical_system_prompt=canonical_system_prompt,
            early_stopping=self._early_stopping,
            val_fraction=self._val_fraction,
            patience=self._patience,
        )
        if ft.sampling_client is not None:
            self._sampling_clients[ft.weights_path] = ft.sampling_client
        return TrainResult(
            model_id=ft.weights_path,
            weights_path=ft.weights_path,
            final_loss=ft.final_loss,
            metadata=ft.metadata or {},
        )

    def train_many(
        self,
        jobs: list[dict[str, Any]],
    ) -> list[TrainResult | None]:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        if len(jobs) <= 1:
            return [self.train(**j) for j in jobs]

        results: list[TrainResult | None] = [None] * len(jobs)
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            future_to_idx = {
                pool.submit(self.train, **job): i
                for i, job in enumerate(jobs)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    name = jobs[idx].get("name", f"job-{idx}")
                    self._console.print(f"  [red]✗[/red] Training {name} failed: {e}")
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

    def evaluate_many(
        self,
        jobs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for job in jobs:
            results.append(self._evaluate_one(**job))
        return results

    # -- internals -----------------------------------------------------------

    def _evaluate_one(
        self,
        model_id: str,
        eval_dataset_path: Path,
        dataset_name_prefix: str,
        task_type: str | None = None,
        max_examples: int | None = None,
    ) -> dict[str, Any]:
        sampling_client = self.get_sampling_client(model_id)
        examples = self._load_eval_examples(
            eval_dataset_path, max_examples, labels=self._labels,
        )

        runner = InferenceRunner(
            client=self._client,
            console=self._console,
            max_concurrency=self._max_concurrency,
        )
        inference_results = runner.run_inference(
            sampling_client=sampling_client,
            examples=examples,
            temperature=0.0,
            max_tokens=2048,
        )

        predictions = []
        n_correct = 0
        for r in inference_results:
            correct = (
                r.output.strip().lower() == (r.expected or "").strip().lower()
                if r.expected
                else False
            )
            if correct:
                n_correct += 1
            predictions.append({
                "text": r.input,
                "correct": correct,
                "expected_response": r.expected or "",
                "generated_response": r.output,
            })

        total = len(predictions)
        accuracy = n_correct / total if total else 0.0

        return {
            "model_id": model_id,
            "dataset_name": dataset_name_prefix,
            "status": "complete",
            "accuracy": accuracy,
            "f1_score": None,
            "precision_score": None,
            "recall_score": None,
            "bleu_score": None,
            "rouge_l_score": None,
            "sample_count": total,
            "error_count": sum(1 for r in inference_results if r.error),
            "total_tokens": sum(r.total_tokens for r in inference_results),
            "predictions": predictions,
            "failed_examples": [
                {"id": r.id, "error": r.error}
                for r in inference_results if r.error
            ],
            "_inference_results": inference_results,
        }

    @staticmethod
    def _load_eval_examples(
        path: Path,
        max_examples: int | None = None,
        labels: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Load eval examples and build chat messages for each row.

        Each returned dict has ``id``, ``input``, ``expected``, and
        ``messages`` (the system+user prompt without the assistant turn).
        """
        examples: list[dict[str, Any]] = []
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_examples and i >= max_examples:
                    break
                row = json.loads(line)
                msgs = _row_to_messages(row, labels=labels)
                prompt_messages = [m for m in msgs if m["role"] != "assistant"]
                examples.append({
                    "id": row.get("id", f"example_{i}"),
                    "input": row.get("input", row.get("text", "")),
                    "expected": row.get("expected", row.get("label", "")),
                    "messages": prompt_messages,
                })
        return examples
