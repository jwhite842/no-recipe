"""Fine-tuning using Tinker's training API.

See: https://tinker-docs.thinkingmachines.ai/
"""

import functools
import json
import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TaskProgressColumn

from .client import TinkerClient, TinkerTrainingWrapper
from .prompt_format import _row_to_messages

logger = logging.getLogger(__name__)

_MAX_SEQ_LENGTH = 32_768


@functools.lru_cache(maxsize=4)
def _load_tokenizer(model_name: str):
    """Load and cache a HuggingFace tokenizer for token counting.

    Returns ``None`` (with a warning) if the tokenizer cannot be loaded
    — e.g. gated model without HF access, or transformers not installed.
    """
    try:
        from transformers import AutoTokenizer
    except ImportError:
        logger.warning("transformers not installed; token truncation disabled")
        return None
    from ..model_names import resolve_huggingface_model_name
    model_name = resolve_huggingface_model_name(model_name)
    logger.info("Loading tokenizer for %s …", model_name)
    try:
        return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except Exception as exc:
        logger.warning("Could not load tokenizer for %s: %s — truncation disabled", model_name, exc)
        return None


def _truncate_messages(
    messages: list[dict[str, str]],
    tokenizer,
    max_length: int = _MAX_SEQ_LENGTH,
) -> list[dict[str, str]] | None:
    """Truncate the longest user message so the conversation fits.

    Returns ``None`` if the example can't be salvaged.
    """
    token_ids = tokenizer.apply_chat_template(messages, tokenize=True)
    if len(token_ids) <= max_length:
        return messages

    overshoot = len(token_ids) - max_length
    user_indices = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if not user_indices:
        return None

    target_idx = max(user_indices, key=lambda i: len(messages[i].get("content", "")))
    user_content = messages[target_idx]["content"]
    user_tokens = tokenizer.encode(user_content, add_special_tokens=False)

    new_count = len(user_tokens) - overshoot - 16
    if new_count < 64:
        return None

    messages[target_idx]["content"] = tokenizer.decode(
        user_tokens[:new_count], skip_special_tokens=False,
    )
    return messages


def _cosine_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Cosine schedule with linear warmup."""
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@dataclass
class FineTuneResult:
    """Result of a fine-tuning run."""
    
    model: str
    weights_path: str
    training_set_name: str
    final_loss: float
    n_examples: int
    n_epochs: int
    sampling_client: Any = None  # TinkerSamplingWrapper
    metadata: dict[str, Any] | None = None
    recovered_from_crash: bool = False


class FineTuneManager:
    """
    Manages fine-tuning using Tinker's training API.
    
    Uses:
    - create_lora_training_client() to start training
    - forward_backward() + optim_step() for training loop
    - save_weights_and_get_sampling_client() to save and prepare for inference
    """
    
    def __init__(
        self,
        client: TinkerClient,
        console: Console | None = None,
    ):
        self.client = client
        self.console = console or Console()
    
    def load_training_data(
        self,
        path: Path,
        labels: list[str] | None = None,
        canonical_system_prompt: str | None = None,
        base_model: str | None = None,
    ) -> list[dict[str, Any]]:
        """Load training data from JSONL file and convert to chat messages.

        Each returned dict has a ``messages`` key containing the full
        conversation (system + user + assistant) ready for
        ``apply_chat_template``.  The conversion mirrors the private HTTP backend's
        ``_row_to_messages`` so that Tinker and the private HTTP backend train with
        identical prompt structure.

        When *base_model* is provided, examples exceeding the model's
        max sequence length are truncated (longest user message shortened).
        """
        tokenizer = _load_tokenizer(base_model) if base_model else None
        truncated = 0
        skipped = 0

        data: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                msgs = _row_to_messages(record, labels=labels)

                if canonical_system_prompt is not None:
                    replaced = False
                    for msg in msgs:
                        if msg.get("role") == "system":
                            msg["content"] = canonical_system_prompt
                            replaced = True
                            break
                    if not replaced:
                        msgs.insert(0, {"role": "system", "content": canonical_system_prompt})

                if tokenizer is not None:
                    result = _truncate_messages(msgs, tokenizer)
                    if result is None:
                        skipped += 1
                        continue
                    if result is not msgs:
                        truncated += 1
                    msgs = result

                data.append({"messages": msgs})

        if truncated or skipped:
            self.console.print(
                f"  [yellow]Token truncation: {truncated} truncated, "
                f"{skipped} skipped (max {_MAX_SEQ_LENGTH} tokens)[/yellow]"
            )
        return data

    def _compute_val_loss(
        self,
        training_client: TinkerTrainingWrapper,
        val_data: list[dict[str, Any]],
        batch_size: int,
    ) -> float:
        """Compute mean loss on validation data (forward only, no gradients)."""
        val_losses: list[float] = []
        for i in range(0, len(val_data), batch_size):
            batch = val_data[i : i + batch_size]
            batch_messages = [ex["messages"] for ex in batch]
            loss = training_client.forward(
                messages_list=batch_messages,
                loss_fn="cross_entropy",
            )
            val_losses.append(loss)
        return sum(val_losses) / len(val_losses) if val_losses else float("inf")

    def finetune(
        self,
        base_model: str,
        training_file_path: Path,
        training_set_name: str,
        epochs: int = 100,
        batch_size: int = 8,
        learning_rate: float = 2e-5,
        lora_rank: int = 16,
        lora_alpha: int = 32,  # Not used in Tinker API but kept for config compat
        labels: list[str] | None = None,
        canonical_system_prompt: str | None = None,
        early_stopping: bool = False,
        val_fraction: float = 0.2,
        patience: int = 2,
        min_delta: float = 1e-4,
        seed: int = 42,
    ) -> FineTuneResult:
        """Run fine-tuning using Tinker's pipelined training loop.

        When *early_stopping* is True, *val_fraction* of the training data
        is held out as a validation set.  After each epoch the validation
        loss is computed (forward only — no ``optim_step``).  Training
        stops after *patience* consecutive epochs without improvement and
        the best checkpoint is restored.
        """
        self.console.print(f"[blue]Fine-tuning:[/blue] {training_set_name} on {base_model}")
        
        all_data = self.load_training_data(
            training_file_path,
            labels=labels,
            canonical_system_prompt=canonical_system_prompt,
            base_model=base_model,
        )

        if early_stopping and len(all_data) >= 10:
            rng = random.Random(seed)
            indices = list(range(len(all_data)))
            rng.shuffle(indices)
            n_val = max(1, int(len(all_data) * val_fraction))
            val_indices = set(indices[:n_val])
            train_data = [all_data[i] for i in range(len(all_data)) if i not in val_indices]
            val_data = [all_data[i] for i in indices[:n_val]]
            self.console.print(
                f"  Loaded {len(all_data)} examples "
                f"(train={len(train_data)}, val={len(val_data)})"
            )
        else:
            train_data = all_data
            val_data = []
            if early_stopping:
                self.console.print(
                    f"  [yellow]Too few examples ({len(all_data)}) for val split "
                    f"— disabling early stopping[/yellow]"
                )
                early_stopping = False
            self.console.print(f"  Loaded {len(train_data)} training examples")

        n_train = len(train_data)

        training_client = self.client.create_training_client(
            base_model=base_model,
            lora_rank=lora_rank,
        )
        
        # Pipelined training loop: submit the next batch before awaiting the
        # previous one so the Tinker server never sits idle between clock cycles.
        n_batches = (n_train + batch_size - 1) // batch_size
        total_steps = epochs * n_batches
        warmup_steps = min(n_batches, max(1, total_steps // 20))
        final_loss = 0.0
        global_step = 0

        self.console.print(
            f"  Schedule: cosine LR (peak={learning_rate}, "
            f"warmup={warmup_steps} steps, total={total_steps} steps)"
        )

        best_val_loss = float("inf")
        best_epoch = -1
        best_checkpoint: str | None = None
        epochs_without_improvement = 0
        recovered_from_crash = False

        try:
            with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TextColumn("[dim]{task.fields[loss]}[/dim]"),
                console=self.console,
            ) as progress:
                task = progress.add_task(
                    f"Training {training_set_name}",
                    total=total_steps,
                    loss="",
                )
                
                for epoch in range(epochs):
                    epoch_losses: list[float] = []

                    pending_fwd_future = None
                    pending_data = None
                    pending_step = -1
                    
                    for i in range(0, n_train, batch_size):
                        batch = train_data[i : i + batch_size]
                        batch_messages = [ex["messages"] for ex in batch]

                        data = training_client.prepare_data(batch_messages)
                        if not data:
                            global_step += 1
                            progress.update(task, advance=1, loss="loss: skip")
                            continue

                        step_lr = _cosine_lr(
                            global_step, total_steps, learning_rate, warmup_steps,
                        )
                        fwd_future = training_client.submit_forward_backward(data)
                        training_client.submit_optim_step(learning_rate=step_lr)

                        if pending_fwd_future is not None:
                            result = pending_fwd_future.result(timeout=600)
                            loss = training_client.compute_loss_from_result(result, pending_data)
                            epoch_losses.append(loss)
                            avg_loss = sum(epoch_losses) / len(epoch_losses)
                            progress.update(
                                task, advance=1,
                                loss=f"epoch {epoch + 1}/{epochs}  lr={step_lr:.2e}  loss: {avg_loss:.4f}",
                            )

                        pending_fwd_future = fwd_future
                        pending_data = data
                        pending_step = global_step
                        global_step += 1

                    # Drain the last pending batch for this epoch
                    if pending_fwd_future is not None:
                        result = pending_fwd_future.result(timeout=600)
                        loss = training_client.compute_loss_from_result(result, pending_data)
                        epoch_losses.append(loss)
                        avg_loss = sum(epoch_losses) / len(epoch_losses)
                        progress.update(
                            task, advance=1,
                            loss=f"epoch {epoch + 1}/{epochs}  loss: {avg_loss:.4f}",
                        )

                    if epoch_losses:
                        train_loss = sum(epoch_losses) / len(epoch_losses)
                        final_loss = train_loss

                    if early_stopping:
                        val_loss = self._compute_val_loss(
                            training_client, val_data, batch_size,
                        )
                        ckpt = training_client.save_state(
                            f"{training_set_name}_epoch{epoch + 1}",
                        )
                        self.console.print(
                            f"  Epoch {epoch + 1}: "
                            f"train_loss={train_loss:.4f}  "
                            f"val_loss={val_loss:.4f}  "
                            f"ckpt={ckpt}"
                        )
                        if val_loss < best_val_loss - min_delta:
                            best_val_loss = val_loss
                            best_epoch = epoch + 1
                            best_checkpoint = ckpt
                            epochs_without_improvement = 0
                        else:
                            epochs_without_improvement += 1
                            if epochs_without_improvement >= patience:
                                self.console.print(
                                    f"  [yellow]Early stopping:[/yellow] no improvement "
                                    f"for {patience} epochs"
                                )
                                progress.update(task, completed=total_steps)
                                break
        except Exception as exc:
            if best_checkpoint is not None:
                recovered_from_crash = True
                self.console.print(
                    f"  [red]Training crashed at epoch {epoch + 1}:[/red] {exc}"
                )
                self.console.print(
                    f"  [yellow]Recovering with best checkpoint from epoch "
                    f"{best_epoch} (val_loss={best_val_loss:.4f})[/yellow]"
                )
            else:
                raise

        if early_stopping and best_checkpoint is not None:
            checkpoint_path = best_checkpoint
            self.console.print(
                f"  Best checkpoint: epoch {best_epoch} "
                f"(val_loss={best_val_loss:.4f})"
            )
        else:
            checkpoint_path = training_client.save_state(training_set_name)

        self.console.print(f"  Checkpoint saved: {checkpoint_path}")
        sampling_client = training_client.save_and_get_sampling_client(
            name=training_set_name,
        )
        
        actual_epochs = (best_epoch if early_stopping and best_checkpoint else epochs)
        status = "[yellow]✓ (recovered)[/yellow]" if recovered_from_crash else "[green]✓[/green]"
        self.console.print(f"{status} Fine-tuning complete: {checkpoint_path}")
        self.console.print(f"  Final train loss: {final_loss:.4f}")
        if recovered_from_crash:
            self.console.print(
                f"  [yellow]⚠ Training crashed — using best checkpoint "
                f"from epoch {best_epoch}, not a clean run[/yellow]"
            )
        
        return FineTuneResult(
            model=base_model,
            weights_path=checkpoint_path,
            training_set_name=training_set_name,
            final_loss=final_loss,
            n_examples=len(all_data),
            n_epochs=actual_epochs,
            sampling_client=sampling_client,
            recovered_from_crash=recovered_from_crash,
            metadata={
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "lora_rank": lora_rank,
                "early_stopping": early_stopping,
                "best_epoch": best_epoch if early_stopping else None,
                "best_val_loss": best_val_loss if early_stopping else None,
                "val_fraction": val_fraction if early_stopping else None,
                "patience": patience if early_stopping else None,
                "min_delta": min_delta if early_stopping else None,
                "recovered_from_crash": recovered_from_crash,
            },
        )
