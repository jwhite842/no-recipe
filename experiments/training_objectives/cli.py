"""CLI for the strict decoder-objective pilot."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from .config import DecoderObjectivePilotConfig
from .pipeline import DecoderObjectivePilotPipeline


console = Console()


@click.command()
@click.option("--benchmark", required=True, help="One of: gsm8k, spider, cuad, bfcl, xsum, hellaswag")
@click.option(
    "--objective",
    required=True,
    help=(
        "One of: sft_hard, sft_label_smoothed, token_kd, "
        "token_kd_confidence_weighted, gkd, pseudo_preference_dpo. "
        "sequence_kd is omitted here because in this setup it is effectively "
        "the same as sft_hard: both train on teacher-generated targets."
    ),
)
@click.option("--test", "test_set_path", required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--student-model", "student_model_name_or_path", default="meta-llama/Llama-3.1-8B-Instruct")
@click.option("--teacher-model", "teacher_model", default="meta-llama/Llama-3.3-70B-Instruct")
@click.option("--teacher-provider", default="openai")
@click.option("--teacher-base-url", default=None)
@click.option("--teacher-api-key", default=None)
@click.option("--teacher-api-key-env", default="OPENAI_API_KEY")
@click.option("--teacher-top-k-logprobs", default=5, type=int)
@click.option("--seed-data-dir", default=Path("./artifacts/training_objectives/seed_data"), type=click.Path(exists=True, path_type=Path))
@click.option("--num-train-samples", default=100, type=int)
@click.option("--seed-examples-per-prompt", default=5, type=int)
@click.option("--require-unique-seed-groups/--allow-seed-reuse", default=True)
@click.option("--max-eval-examples", default=200, type=int)
@click.option("--seed", default=42, type=int)
@click.option("--output-root", default=Path("./artifacts/training_objectives/pilot"), type=click.Path(path_type=Path))
@click.option("--learning-rate", default=2e-5, type=float)
@click.option("--dpo-learning-rate", default=5e-6, type=float)
@click.option("--batch-size", default=1, type=int)
@click.option("--gradient-accumulation-steps", default=16, type=int)
@click.option("--num-train-epochs", default=3, type=int)
@click.option("--max-seq-length", default=2048, type=int)
@click.option("--eval-batch-size", default=8, type=int)
@click.option("--label-smoothing-epsilon", default=0.05, type=float)
@click.option("--gkd-lambda", "gkd_lambda", default=0.5, type=float)
@click.option("--gkd-beta", default=0.0, type=float)
@click.option("--dpo-beta", default=0.1, type=float)
@click.option("--kd-alpha", default=0.5, type=float)
@click.option("--kd-temperature", default=2.0, type=float)
@click.option("--lora-rank", default=16, type=int)
@click.option("--lora-alpha", default=32, type=int)
@click.option("--lora-dropout", default=0.05, type=float)
def main(
    benchmark: str,
    objective: str,
    test_set_path: Path,
    student_model_name_or_path: str,
    teacher_model: str,
    teacher_provider: str,
    teacher_base_url: str | None,
    teacher_api_key: str | None,
    teacher_api_key_env: str,
    teacher_top_k_logprobs: int,
    seed_data_dir: Path,
    num_train_samples: int,
    seed_examples_per_prompt: int,
    require_unique_seed_groups: bool,
    max_eval_examples: int,
    seed: int,
    output_root: Path,
    learning_rate: float,
    dpo_learning_rate: float,
    batch_size: int,
    gradient_accumulation_steps: int,
    num_train_epochs: int,
    max_seq_length: int,
    eval_batch_size: int,
    label_smoothing_epsilon: float,
    gkd_lambda: float,
    gkd_beta: float,
    dpo_beta: float,
    kd_alpha: float,
    kd_temperature: float,
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
) -> None:
    config = DecoderObjectivePilotConfig(
        benchmark=benchmark,
        objective=objective,
        test_set_path=test_set_path,
        student_model_name_or_path=student_model_name_or_path,
        seed_data_dir=seed_data_dir,
        output_root=output_root,
        seed=seed,
        num_train_samples=num_train_samples,
        seed_examples_per_prompt=seed_examples_per_prompt,
        require_unique_seed_groups=require_unique_seed_groups,
        max_eval_examples=max_eval_examples,
        endpoint_teacher={
            "provider": teacher_provider,
            "model": teacher_model,
            "base_url": teacher_base_url,
            "api_key": teacher_api_key,
            "api_key_env": teacher_api_key_env,
            "top_k_logprobs": teacher_top_k_logprobs,
        },
        local_teacher={"model_name_or_path": teacher_model},
        train={
            "learning_rate": learning_rate,
            "dpo_learning_rate": dpo_learning_rate,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "num_train_epochs": num_train_epochs,
            "max_seq_length": max_seq_length,
            "eval_batch_size": eval_batch_size,
        },
        hparams={
            "label_smoothing_epsilon": label_smoothing_epsilon,
            "gkd_lambda": gkd_lambda,
            "gkd_beta": gkd_beta,
            "dpo_beta": dpo_beta,
            "kd_alpha": kd_alpha,
            "kd_temperature": kd_temperature,
        },
        lora={
            "rank": lora_rank,
            "alpha": lora_alpha,
            "dropout": lora_dropout,
        },
    )
    pipeline = DecoderObjectivePilotPipeline(config=config, console=console)
    report_path = pipeline.run()
    console.print(f"[bold green]Pilot report:[/bold green] {report_path}")


if __name__ == "__main__":
    main()
