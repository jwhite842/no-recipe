"""Command-line interface for benchmark runner."""

import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console

from .config import (
    BackendConfig,
    BenchmarkConfig,
    EvalParams,
    FineTuneParams,
    MetricsConfig,
    TrainingSet,
)

console = Console()


def parse_train_arg(ctx, param, value: tuple[str, ...]) -> list[tuple[str, str]]:
    """Parse --train name=path arguments.

    Path existence is validated later in run() so that --benchmark can
    populate the preset cache before the check runs.
    """
    result = []
    for item in value:
        if "=" not in item:
            raise click.BadParameter(f"Invalid format: {item}. Use name=path format.")
        name, path = item.split("=", 1)
        result.append((name.strip(), path.strip()))
    return result


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group(invoke_without_command=True)
@click.pass_context
def main(ctx):
    """Benchmark Runner - Compare training datasets."""
    if ctx.invoked_subcommand is None:
        # If called bare (no subcommand), show help
        click.echo(ctx.get_help())


# ---------------------------------------------------------------------------
# `run` subcommand (the main pipeline)
# ---------------------------------------------------------------------------

@main.command()
@click.pass_context
# --- existing options (unchanged) ---
@click.option("--test", "-t", type=click.Path(exists=True, path_type=Path), default=None,
              help="Path to test set JSONL file")
@click.option("--train", "-d", multiple=True, callback=parse_train_arg,
              help="Training set in name=path format (can specify multiple)")
@click.option("--model", "-m", default=None, help="Target model identifier")
@click.option("--out", "-o", type=click.Path(path_type=Path), default=Path("./artifacts"),
              help="Output directory for artifacts")
@click.option("--max-eval", "-n", type=int, default=1000)
@click.option("--seed", "-s", type=int, default=42)
@click.option("--stratify", type=str, default="category")
@click.option("--epochs", type=int, default=100)
@click.option("--learning-rate", type=float, default=2e-5)
@click.option("--batch-size", type=int, default=8)
@click.option("--lora-rank", type=int, default=16)
@click.option("--temperature", type=float, default=0.0)
@click.option("--max-tokens", type=int, default=2048)
@click.option("--concurrency", type=int, default=5)
@click.option("--max-train-parallel", type=int, default=2,
              help="Max concurrent fine-tuning jobs (default: 2)")
@click.option("--baseline", type=str, default=None)
@click.option("--config", "-c", type=click.Path(exists=True, path_type=Path), default=None,
              help="Path to JSON/YAML config file (overrides CLI options)")
@click.option("--bootstrap/--no-bootstrap", default=True)
@click.option("--required-fields", type=str, default=None)
@click.option("--format-regex", type=str, default=None)
# --- new options ---
@click.option("--backend", "-b", type=click.Choice(["local", "tinker", "private_http"]), default="local",
              help="Training backend")
@click.option("--api-key", type=str, default=None,
              help="API key for the selected backend; otherwise use the backend-specific env var")
@click.option("--api-url", type=str, default=None, help="Override backend base URL")
@click.option("--benchmark", type=str, default=None,
              help="Use a preset benchmark by name (e.g. banking77)")
@click.option("--list-benchmarks", is_flag=True, default=False,
              help="Print available preset benchmarks and exit")
@click.option("--task-type", type=click.Choice(["generic", "ner", "classification", "extraction", "generation"]),
              default="generic", help="Task type for task-specific metrics and routing")
@click.option("--compare-train-stats", is_flag=True, default=False,
              help="Run pairwise statistical comparison on training sets (lightweight)")
@click.option("--eval-base", is_flag=True, default=False,
              help="Also evaluate the un-finetuned base model (zero-shot)")
@click.option("--no-d3", is_flag=True, default=False,
              help="Skip D3 dataset-quality metrics")
@click.option("--labels", type=str, default=None,
              help="Comma-separated label set for private HTTP structured inference")
@click.option("--inject-model", multiple=True,
              help="Inject a pre-trained model ID (name=model_id). Skips training for that set.")
@click.option("--num-fewshot", type=int, default=0,
              help="Number of few-shot examples for evaluation (0 = use preset default or none)")
@click.option("--fewshot-as-multiturn", is_flag=True, default=False,
              help="Format few-shot examples as multi-turn chat messages (required for instruct models)")
@click.option("--inference-provider", type=click.Choice(["fireworks", "openai", "openrouter", "together"]),
              default=None, help="Direct inference via OpenAI-compatible API (bypasses Structured server-side eval)")
@click.option("--inference-api-key", type=str, default=None,
              envvar=["FIREWORKS_API_KEY", "OPENAI_API_KEY"],
              help="API key for inference provider")
@click.option("--inference-api-url", type=str, default=None,
              help="Override inference provider base URL")
@click.option("--eval-mode", type=click.Choice(["auto", "generate", "loglikelihood"]),
              default="auto", help="Override eval mode (auto = use preset default)")
@click.option("--text-completion", is_flag=True, default=False,
              help="Use /v1/completions (text) instead of /v1/chat/completions. Required for base models.")
@click.option("--mock", is_flag=True, default=False,
              help="Use a fake training/inference backend (for smoke tests; no GPU or API key required)")
@click.option("--early-stopping/--no-early-stopping", default=True,
              help="Enable early stopping on a validation split (cloud-adapter backend only)")
@click.option("--val-fraction", type=float, default=0.2,
              help="Fraction of training data to hold out for validation (default: 0.2)")
@click.option("--patience", type=int, default=3,
              help="Epochs without improvement before stopping (default: 3)")
@click.version_option(version="0.2.0", prog_name="benchmark-runner")
def run_cmd(
    ctx,
    test: Optional[Path],
    train: list[tuple[str, str]],
    model: Optional[str],
    out: Path,
    max_eval: int,
    seed: int,
    stratify: str,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    lora_rank: int,
    temperature: float,
    max_tokens: int,
    concurrency: int,
    max_train_parallel: int,
    baseline: Optional[str],
    config: Optional[Path],
    bootstrap: bool,
    required_fields: Optional[str],
    format_regex: Optional[str],
    # new
    backend: str,
    api_key: Optional[str],
    api_url: Optional[str],
    benchmark: Optional[str],
    list_benchmarks: bool,
    task_type: str,
    compare_train_stats: bool,
    eval_base: bool,
    no_d3: bool,
    labels: Optional[str],
    inject_model: tuple[str, ...],
    num_fewshot: int,
    fewshot_as_multiturn: bool,
    inference_provider: Optional[str],
    inference_api_key: Optional[str],
    inference_api_url: Optional[str],
    eval_mode: str,
    text_completion: bool,
    mock: bool,
    early_stopping: bool,
    val_fraction: float,
    patience: int,
) -> None:
    """
    Run the benchmark pipeline.

    Fine-tunes models on each training set and evaluates on a test set,
    producing an interactive HTML report with comparison metrics.

    \b
    Example (cloud-adapter backend, data-agnostic):
        benchmark-runner run-cmd \\
            --test ./data/test.jsonl \\
            --train toolA=./data/train_toolA.jsonl \\
            --train toolB=./data/train_toolB.jsonl \\
            --model meta-llama/Llama-3.2-1B

    \b
    Example (private HTTP backend, preset benchmark):
        benchmark-runner run-cmd \\
            --benchmark conll2003 \\
            --train v1=./generated.jsonl \\
            --backend private_http --api-key $BACKEND_API_KEY \\
            --compare-train-stats --eval-base
    """
    try:
        # -- list presets and exit ----------------------------------------
        if list_benchmarks:
            _print_presets()
            return

        # -- load config from file ----------------------------------------
        if config:
            from .config import load_config_from_file
            benchmark_config = load_config_from_file(config)
            console.print(f"[dim]Loaded config from: {config}[/dim]")
        else:
            # -- resolve preset benchmark ---------------------------------
            preset_test: Path | None = None
            preset_model: str | None = None
            preset_labels: list[str] | None = None
            preset_task: str | None = None

            if benchmark:
                preset_test, preset_model, preset_labels, preset_task = _resolve_preset(
                    benchmark, seed,
                )

            effective_test = test or preset_test
            if effective_test is None:
                raise click.UsageError("--test is required (or use --benchmark for a preset)")

            if not train and not eval_base:
                raise click.UsageError("At least one --train argument is required (or use --eval-base)")

            for name, path in train:
                expanded = Path(path).expanduser()
                if not expanded.exists():
                    raise click.UsageError(f"Training file not found: {path}")

            effective_model = model or preset_model
            if effective_model is None:
                raise click.UsageError("--model is required (or use --benchmark for a preset)")

            effective_task = task_type if task_type != "generic" else (preset_task or "generic")
            parsed_labels = labels.split(",") if labels else preset_labels

            if effective_task == "classification" and not parsed_labels and train:
                parsed_labels = _extract_labels_from_train(train)

            training_sets = [
                TrainingSet(name=name, path=Path(path).expanduser())
                for name, path in train
            ]

            fine_tune_params = FineTuneParams(
                epochs=epochs,
                learning_rate=learning_rate,
                batch_size=batch_size,
                lora_rank=lora_rank if lora_rank > 0 else None,
                lora_alpha=lora_rank * 2 if lora_rank > 0 else None,
            )

            eval_params = EvalParams(
                temperature=temperature,
                max_tokens=max_tokens,
                num_fewshot=num_fewshot,
                fewshot_as_multiturn=fewshot_as_multiturn,
            )

            metrics_config = MetricsConfig(
                required_fields=required_fields.split(",") if required_fields else [],
                format_regex=format_regex,
                format_adherence=format_regex is not None,
                contains_required_fields=required_fields is not None,
                d3_enabled=not no_d3,
            )

            backend_config = BackendConfig(
                name="tinker" if mock else backend,
                api_key="mock-key" if mock else api_key,
                api_url=api_url,
                labels=parsed_labels,
            )

            benchmark_config = BenchmarkConfig(
                test_set_path=effective_test,
                training_sets=training_sets,
                target_model=effective_model,
                output_dir=out,
                max_eval_examples=max_eval,
                seed=seed,
                stratify_by=stratify,
                fine_tune_params=fine_tune_params,
                eval_params=eval_params,
                metrics=metrics_config,
                backend=backend_config,
                tinker_api_key=api_key if backend == "tinker" else None,
                task_type=effective_task,
                preset_benchmark=benchmark,
                compare_train_stats=compare_train_stats,
                eval_base=eval_base,
                eval_mode_override=eval_mode if eval_mode != "auto" else None,
                concurrency=concurrency,
                max_train_parallel=max_train_parallel,
                enable_bootstrap=bootstrap,
                baseline_dataset=baseline,
                inference_provider=inference_provider,
                inference_api_key=inference_api_key,
                inference_api_url=inference_api_url,
                text_completion=text_completion,
                early_stopping=early_stopping,
                val_fraction=val_fraction,
                patience=patience,
            )

        # -- build backend ------------------------------------------------
        if benchmark_config.inference_provider and not benchmark_config.training_sets:
            backend_obj = None
        else:
            backend_obj = _build_backend(benchmark_config)

        # -- run pipeline -------------------------------------------------
        from .pipeline import BenchmarkPipeline

        pipeline = BenchmarkPipeline(
            config=benchmark_config,
            backend=backend_obj,
            console=console,
        )

        if inject_model:
            _inject_cached_models(pipeline, inject_model, benchmark_config)

        report_path = pipeline.run()
        console.print(f"\n[bold green]Report generated:[/bold green] {report_path}")

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _inject_cached_models(pipeline, inject_args: tuple[str, ...], config):
    """Pre-populate the pipeline cache with known model IDs to skip training."""
    from .pipeline import BenchmarkPipeline

    ts_by_name = {ts.name: ts for ts in config.training_sets}

    for arg in inject_args:
        if "=" not in arg:
            console.print(f"[yellow]Ignoring invalid --inject-model: {arg}[/yellow]")
            continue
        name, model_id = arg.split("=", 1)
        name = name.strip()
        model_id = model_id.strip()

        ts = ts_by_name.get(name)
        if ts is None:
            console.print(f"[yellow]--inject-model: no training set '{name}' found[/yellow]")
            continue

        cache_key = pipeline.cache.get_cache_key(name, ts.path, config.target_model)
        pipeline.cache.set_model_id(cache_key, model_id)
        console.print(f"  [green]✓[/green] Injected model for {name}: {model_id}")


def _build_backend(cfg: BenchmarkConfig):
    """Instantiate the correct TrainingBackend."""
    if cfg.backend.name == "private_http":
        from .backends.private_http import PrivateHttpBackend
        return PrivateHttpBackend(
            api_key=cfg.resolve_api_key(),
            api_url=cfg.backend.api_url,
            task_type=cfg.task_type,
            labels=cfg.backend.labels,
        )

    if cfg.backend.name == "tinker":
        from .backends.tinker import TinkerBackend
        return TinkerBackend(
            api_key=cfg.resolve_api_key(),
            console=console,
            max_concurrency=100,
            labels=cfg.backend.labels,
            early_stopping=cfg.early_stopping,
            val_fraction=cfg.val_fraction,
            patience=cfg.patience,
        )

    # default: local (HuggingFace + PEFT LoRA)
    from .backends.local import LocalBackend
    return LocalBackend(
        task_type=cfg.task_type,
        labels=cfg.backend.labels,
    )


def _resolve_preset(name: str, seed: int):
    """Load a preset benchmark, downloading data if necessary.

    Returns (test_path, base_model, labels, task_type).
    """
    import json as _json
    from .presets.registry import PRESET_BENCHMARKS
    from .presets.loader import ensure_preset

    if name not in PRESET_BENCHMARKS:
        available = ", ".join(sorted(PRESET_BENCHMARKS))
        raise click.UsageError(f"Unknown preset '{name}'. Available: {available}")

    preset = PRESET_BENCHMARKS[name]
    train_path, test_path = ensure_preset(name, seed=seed)
    labels = preset.get("labels")

    if labels is None and preset["task_type"] == "classification":
        all_labels: set[str] = set()
        with open(train_path, encoding="utf-8") as f:
            for line in f:
                row = _json.loads(line)
                if "label" in row:
                    all_labels.add(row["label"])
        if all_labels:
            labels = sorted(all_labels)

    return test_path, preset["base_model"], labels, preset["task_type"]


def _print_presets() -> None:
    from .presets.registry import PRESET_BENCHMARKS
    from rich.table import Table

    table = Table(title="Available Preset Benchmarks")
    table.add_column("Name", style="cyan")
    table.add_column("Task Type")
    table.add_column("Base Model")
    table.add_column("Labels")

    for name, p in sorted(PRESET_BENCHMARKS.items()):
        label_str = ", ".join(p["labels"]) if p.get("labels") else "-"
        if len(label_str) > 40:
            label_str = label_str[:37] + "..."
        table.add_row(name, p["task_type"], p["base_model"], label_str)

    console.print(table)


def _extract_labels_from_train(train_args: list[tuple[str, str]]) -> list[str]:
    """Scan training JSONL files for unique 'label' values."""
    import json

    all_labels: set[str] = set()
    for _, path in train_args:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "label" in row:
                    all_labels.add(row["label"])
    return sorted(all_labels) if all_labels else []


# Note: a former ``compare-synthesis`` subcommand was removed because it
# depended on a third-party schema-constrained generator (see INSTALL.md). The
# self-contained orchestration runner remains at
# ``experiments/orchestration/pipeline_comparison.py``.


# ---------------------------------------------------------------------------
# `prepare` subcommand
# ---------------------------------------------------------------------------

@main.command()
@click.argument("names", nargs=-1)
@click.option("--all", "all_presets", is_flag=True, default=False,
              help="Download all preset benchmarks")
@click.option("--seed", "-s", type=int, default=42)
def prepare(names: tuple[str, ...], all_presets: bool, seed: int) -> None:
    """Download and cache preset benchmark datasets.

    \b
    Examples:
        benchmark-runner prepare conll2003 mnli
        benchmark-runner prepare --all
    """
    from .presets.registry import PRESET_BENCHMARKS
    from .presets.loader import ensure_preset

    targets = list(PRESET_BENCHMARKS.keys()) if all_presets else list(names)
    if not targets:
        available = ", ".join(sorted(PRESET_BENCHMARKS))
        raise click.UsageError(
            f"Specify benchmark names or --all.  Available: {available}"
        )

    prepared = []
    for name in targets:
        if name not in PRESET_BENCHMARKS:
            console.print(f"[red]Unknown preset:[/red] {name}")
            continue
        try:
            console.print(f"[blue]Preparing:[/blue] {name}...")
            train_path, test_path = ensure_preset(name, seed=seed)
            console.print(
                f"  [green]✓[/green] train: {train_path}\n"
                f"  [green]✓[/green] test:  {test_path}"
            )
            prepared.append(name)
        except Exception as e:
            console.print(f"  [red]✗[/red] Failed: {e}")

    if prepared:
        from .data.shuffle import prepare_shuffled_training
        console.print(f"\n[blue]Shuffling real training data...[/blue]")
        prepare_shuffled_training(benchmarks=prepared)
        console.print(f"[green]✓[/green] Shuffled training data ready")


# ---------------------------------------------------------------------------
# `list` subcommand (shorthand for --list-benchmarks)
# ---------------------------------------------------------------------------

@main.command(name="list")
def list_cmd() -> None:
    """Print available preset benchmarks."""
    _print_presets()


if __name__ == "__main__":
    main()
