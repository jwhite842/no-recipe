"""Strict end-to-end pipeline for the decoder-objective pilot."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from benchmark_runner.config import MetricsConfig
from benchmark_runner.eval.evaluator import Evaluator
from benchmark_runner.io.loaders import load_dataset, sample_eval_subset, save_jsonl
from benchmark_runner.report.render import ReportRenderer
from .config import DecoderObjectivePilotConfig
from .runners import (
    DPOObjectiveRunner,
    GKDObjectiveRunner,
    ObjectiveRunResult,
    SFTObjectiveRunner,
    TokenKDObjectiveRunner,
    build_dpo_pairs_from_base_student,
    build_inference_results,
    read_jsonl,
    release_torch_memory,
    write_jsonl,
)
from .teacher import OpenAICompatibleTeacher


class DecoderObjectivePilotPipeline:
    """Run one exact pilot experiment."""

    def __init__(self, config: DecoderObjectivePilotConfig, console: Console | None = None):
        self.config = config
        self.console = console or Console()
        self.run_dir = config.get_run_dir()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.teacher = OpenAICompatibleTeacher(
            provider=config.endpoint_teacher.provider,
            model=config.endpoint_teacher.model,
            base_url=config.endpoint_teacher.base_url,
            api_key=config.endpoint_teacher.api_key,
            api_key_env=config.endpoint_teacher.api_key_env,
            top_k_logprobs=config.endpoint_teacher.top_k_logprobs,
            max_new_tokens=config.endpoint_teacher.max_new_tokens,
        )

    def run(self) -> Path:
        self._print_header()
        frozen_prompts_path, teacher_supervision_path = self._materialize_shared_benchmark_data()
        training_path = self._prepare_training_artifact(teacher_supervision_path)
        run_result = self._train_objective(training_path)
        report_path = self._evaluate(run_result)
        self._write_manifest(
            frozen_prompts_path=frozen_prompts_path,
            teacher_supervision_path=teacher_supervision_path,
            training_path=training_path,
            run_result=run_result,
            report_path=report_path,
        )
        return report_path

    def _shared_benchmark_dir(self) -> Path:
        seed_strategy = (
            f"seed{self.config.seed}"
            f"_n{self.config.num_train_samples}"
            f"_k{self.config.seed_examples_per_prompt}"
            f"_{'unique' if self.config.require_unique_seed_groups else 'reuse'}"
        )
        return (
            self.config.output_root
            / "_shared"
            / self.config.benchmark
            / seed_strategy
        )

    def _materialize_shared_benchmark_data(self) -> tuple[Path, Path]:
        shared_dir = self._shared_benchmark_dir()
        frozen_prompts_path = shared_dir / "frozen_prompts.jsonl"
        teacher_supervision_path = shared_dir / "teacher_supervision.jsonl"

        if not frozen_prompts_path.exists():
            frozen_prompts_path = self._materialize_gold_prompts(shared_dir)
        if not teacher_supervision_path.exists():
            teacher_supervision_path = self._freeze_teacher_supervision(frozen_prompts_path, shared_dir)
        return frozen_prompts_path, teacher_supervision_path

    def _materialize_gold_prompts(self, shared_dir: Path) -> Path:
        """Materialize real benchmark prompts (under gold supervision)."""
        self.console.print("[blue]Step 1:[/blue] Loading real benchmark prompts...")
        from benchmark_runner.presets.loader import ensure_preset

        train_path, _ = ensure_preset(self.config.benchmark, seed=self.config.seed)
        records = read_jsonl(train_path)
        if not records:
            raise RuntimeError(f"No real training records found for {self.config.benchmark}.")

        # Cap to num_train_samples and standardize the prompt field as "input".
        capped = records[: self.config.num_train_samples]
        normalized = []
        for record in capped:
            prompt = record.get("input") or record.get("text") or record.get("question")
            if prompt is None and "messages" in record:
                # Use the user message as the prompt
                user_msgs = [m for m in record["messages"] if m.get("role") == "user"]
                prompt = user_msgs[-1]["content"] if user_msgs else ""
            normalized.append({
                "input": prompt or "",
                "gold_output": record.get("output") or record.get("expected") or "",
            })

        frozen_path = shared_dir / "frozen_prompts.jsonl"
        write_jsonl(normalized, frozen_path)
        return frozen_path

    def _freeze_teacher_supervision(self, frozen_prompts_path: Path, shared_dir: Path) -> Path:
        self.console.print("[blue]Step 2:[/blue] Capturing deterministic teacher supervision...")
        prompt_records = read_jsonl(frozen_prompts_path)
        teacher_records = []
        for index, record in enumerate(prompt_records, start=1):
            completion = self.teacher.complete(record["input"])
            teacher_record = completion.to_record()
            teacher_record["id"] = f"{self.config.benchmark}_{index}"
            teacher_records.append(teacher_record)
        out_path = shared_dir / "teacher_supervision.jsonl"
        write_jsonl(teacher_records, out_path)
        return out_path

    def _prepare_training_artifact(self, teacher_supervision_path: Path) -> Path:
        self.console.print("[blue]Step 3:[/blue] Building objective-specific training artifact...")
        teacher_records = read_jsonl(teacher_supervision_path)

        if self.config.objective == "pseudo_preference_dpo":
            dpo_pairs = build_dpo_pairs_from_base_student(
                base_model=self.config.student_model_name_or_path,
                teacher_records=teacher_records,
                max_new_tokens=self.config.endpoint_teacher.max_new_tokens,
                benchmark=self.config.benchmark,
                batch_size=self.config.train.eval_batch_size,
            )
            out_path = self.run_dir / "dpo_pairs.jsonl"
            write_jsonl(dpo_pairs, out_path)
            return out_path

        if self.config.objective in {
            "sft_hard",
            "sft_label_smoothed",
            "gkd",
            "token_kd",
            "token_kd_confidence_weighted",
        }:
            out_path = self.run_dir / "training_records.jsonl"
            write_jsonl(teacher_records, out_path)
            return out_path

        raise ValueError(f"Unsupported objective: {self.config.objective}")

    def _train_objective(self, training_path: Path) -> ObjectiveRunResult:
        self.console.print("[blue]Step 4:[/blue] Training objective...")
        if self.config.objective in {"sft_hard", "sft_label_smoothed"}:
            runner = SFTObjectiveRunner()
        elif self.config.objective == "token_kd":
            runner = TokenKDObjectiveRunner(weighted=False)
        elif self.config.objective == "token_kd_confidence_weighted":
            runner = TokenKDObjectiveRunner(weighted=True)
        elif self.config.objective == "pseudo_preference_dpo":
            runner = DPOObjectiveRunner()
        elif self.config.objective == "gkd":
            runner = GKDObjectiveRunner()
        else:
            raise ValueError(f"Unsupported objective: {self.config.objective}")

        self.runner = runner
        return runner.run(
            base_model=self.config.student_model_name_or_path,
            objective=self.config.objective,
            training_path=training_path,
            run_dir=self.run_dir,
            config=self.config,
        )

    def _evaluate(self, run_result: ObjectiveRunResult) -> Path:
        self.console.print("[blue]Step 5:[/blue] Evaluating objective run...")
        release_torch_memory()
        test_df = load_dataset(self.config.test_set_path)
        eval_df = sample_eval_subset(
            test_df,
            max_examples=self.config.max_eval_examples,
            seed=self.config.seed,
            stratify_by="category",
        )
        eval_examples = eval_df.to_dict(orient="records")
        predictions = self.runner.predict(
            base_model=self.config.student_model_name_or_path,
            result=run_result,
            prompts=[example["input"] for example in eval_examples],
            max_new_tokens=self.config.endpoint_teacher.max_new_tokens,
        )
        inference_results = build_inference_results(examples=eval_examples, predictions=predictions)

        evaluator = Evaluator(MetricsConfig(), self.console)
        evaluation_result = evaluator.evaluate(
            dataset_name=f"{self.config.benchmark}__{self.config.objective}",
            model_id=run_result.model_id,
            results=inference_results,
        )

        predictions_path = self.run_dir / "predictions.jsonl"
        save_jsonl(
            [
                {
                    "id": result.id,
                    "input": result.input,
                    "output": result.output,
                    "expected": result.expected,
                    "metadata": result.metadata,
                }
                for result in inference_results
            ],
            predictions_path,
        )

        report_dir = self.run_dir / "report"
        renderer = ReportRenderer(report_dir)
        report_path = renderer.render(
            [evaluation_result],
            metadata={
                "target_model": self.config.student_model_name_or_path,
                "teacher_model": self.config.endpoint_teacher.model,
                "benchmark": self.config.benchmark,
                "objective": self.config.objective,
                "seed": self.config.seed,
                "max_eval_examples": len(eval_examples),
            },
        )
        return report_path

    def _write_manifest(
        self,
        *,
        frozen_prompts_path: Path,
        teacher_supervision_path: Path,
        training_path: Path,
        run_result: ObjectiveRunResult,
        report_path: Path,
    ) -> None:
        manifest = {
            "benchmark": self.config.benchmark,
            "objective": self.config.objective,
            "student_model_name_or_path": self.config.student_model_name_or_path,
            "endpoint_teacher_model": self.config.endpoint_teacher.model,
            "local_teacher_model": self.config.local_teacher.model_name_or_path,
            "run_dir": str(self.run_dir),
            "frozen_prompts_path": str(frozen_prompts_path),
            "teacher_supervision_path": str(teacher_supervision_path),
            "training_path": str(training_path),
            "adapter_path": str(run_result.adapter_path),
            "report_path": str(report_path),
            "defaults": {
                "learning_rate": self.config.train.learning_rate,
                "dpo_learning_rate": self.config.train.dpo_learning_rate,
                "batch_size": self.config.train.batch_size,
                "gradient_accumulation_steps": self.config.train.gradient_accumulation_steps,
                "max_seq_length": self.config.train.max_seq_length,
                "label_smoothing_epsilon": self.config.hparams.label_smoothing_epsilon,
                "gkd_lambda": self.config.hparams.gkd_lambda,
                "gkd_beta": self.config.hparams.gkd_beta,
                "dpo_beta": self.config.hparams.dpo_beta,
            },
        }
        with open(self.run_dir / "run_manifest.json", "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, default=str)

    def _print_header(self) -> None:
        self.console.print(
            Panel.fit(
                f"[bold]Decoder Objective Pilot[/bold]\n"
                f"Benchmark: {self.config.benchmark}\n"
                f"Objective: {self.config.objective}\n"
                f"Teacher: {self.config.endpoint_teacher.model}\n"
                f"Student: {self.config.student_model_name_or_path}",
                title="training-objectives",
                border_style="blue",
            )
        )
