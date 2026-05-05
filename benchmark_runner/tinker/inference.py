"""Inference using Tinker's sampling API.

See: https://tinker-docs.thinkingmachines.ai/
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import re

from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TaskProgressColumn

from .client import TinkerClient, TinkerSamplingWrapper


@dataclass
class InferenceResult:
    """Result from a single inference call."""
    
    id: str
    input: str
    output: str
    expected: Any | None = None
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    error: str | None = None
    normalized_output: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class InferenceRunner:
    """
    Runs inference using Tinker's sampling API.
    """
    
    def __init__(
        self,
        client: TinkerClient,
        console: Console | None = None,
        max_concurrency: int = 5,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        self.client = client
        self.console = console or Console()
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.retry_delay = retry_delay
    
    def _run_single_inference(
        self,
        sampling_client: TinkerSamplingWrapper,
        example: dict[str, Any],
        temperature: float,
        max_tokens: int,
        top_p: float,
        stop_sequences: list[str] | None,
        json_output: bool = False,
        json_output_key: str = "answer",
    ) -> InferenceResult:
        """Run inference on a single example with retries."""
        example_id = example.get("id", "unknown")
        input_text = example["input"]
        expected = example.get("expected")
        messages = example.get("messages")
        
        last_error = None
        for attempt in range(self.max_retries):
            try:
                start_time = time.perf_counter()
                
                prompt = self._build_prompt(
                    input_text=input_text,
                    json_output=json_output,
                    json_output_key=json_output_key,
                    attempt=attempt,
                )

                output = sampling_client.sample(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop_sequences,
                    messages=messages,
                )
                
                normalized_output = output
                output_to_store = output
                if json_output:
                    output_to_store, normalized_output = self._normalize_json_output(
                        output=output,
                        json_output_key=json_output_key,
                    )
                    if attempt < self.max_retries - 1 and normalized_output is None:
                        last_error = "Response was not valid strict JSON with required key"
                        continue

                latency_ms = (time.perf_counter() - start_time) * 1000
                
                # Estimate tokens
                approx_prompt_tokens = len(input_text) // 4
                approx_completion_tokens = len(output_to_store) // 4
                
                return InferenceResult(
                    id=example_id,
                    input=input_text,
                    output=output_to_store,
                    expected=expected,
                    normalized_output=normalized_output,
                    latency_ms=latency_ms,
                    prompt_tokens=approx_prompt_tokens,
                    completion_tokens=approx_completion_tokens,
                    total_tokens=approx_prompt_tokens + approx_completion_tokens,
                    metadata=example.get("metadata", {}),
                )
                
            except Exception as e:
                last_error = str(e)
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
        
        # All retries failed
        return InferenceResult(
            id=example_id,
            input=input_text,
            output="",
            expected=expected,
            normalized_output=None,
            error=last_error,
            metadata=example.get("metadata", {}),
        )

    @staticmethod
    def _extract_json(text: str) -> Any | None:
        """Extract JSON from text, handling common wrapped forms."""
        text = text.strip()
        
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        
        json_pattern = r"```(?:json)?\s*([\s\S]*?)```"
        matches = re.findall(json_pattern, text)
        for match in matches:
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue
        
        for pattern in [r"\{[\s\S]*\}", r"\[[\s\S]*\]"]:
            matches = re.findall(pattern, text)
            for match in matches:
                try:
                    return json.loads(match)
                except json.JSONDecodeError:
                    continue
        
        return None

    @staticmethod
    def _build_prompt(
        input_text: str,
        json_output: bool,
        json_output_key: str,
        attempt: int,
    ) -> str:
        if not json_output:
            return input_text

        key = json_output_key or "answer"
        base_instruction = (
            f"Respond with valid JSON only.\n"
            f"Return exactly one JSON object with key \"{key}\" and no other text.\n"
            f"Example: {{\"{key}\": \"...\"}}"
        )

        if attempt > 0:
            base_instruction = (
                "Previous response was invalid.\n"
                + base_instruction
            )

        return f"{input_text}\n\n{base_instruction}"

    def _normalize_json_output(self, output: str, json_output_key: str) -> tuple[str, str | None]:
        """Normalize model output to strict JSON and extract a candidate scoring value."""
        parsed = self._extract_json(output)
        if parsed is None:
            return output, None

        key = json_output_key or "answer"

        if isinstance(parsed, dict) and key in parsed:
            value = parsed[key]
            normalized_value = value if isinstance(value, str) else json.dumps(value)
            normalized_output = json.dumps({key: value}, ensure_ascii=False)
            return normalized_output, normalized_value

        return output, None
    
    def run_inference(
        self,
        sampling_client: TinkerSamplingWrapper,
        examples: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        top_p: float = 1.0,
        stop_sequences: list[str] | None = None,
        json_output: bool = False,
        json_output_key: str = "answer",
        show_progress: bool = True,
    ) -> list[InferenceResult]:
        """
        Run inference on multiple examples.
        
        Args:
            sampling_client: Tinker sampling client (from fine-tuning)
            examples: List of examples with 'input' and optional 'expected'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            top_p: Top-p sampling parameter
            stop_sequences: Optional stop sequences
            json_output: If true, ask model for strict JSON with one top-level key
            json_output_key: JSON key to extract for scoring
            show_progress: Whether to show progress bar
            
        Returns:
            List of InferenceResult objects
        """
        results: list[InferenceResult] = []
        
        self.console.print(f"[blue]Running inference on {len(examples)} examples[/blue]")
        
        def process_example(example: dict) -> InferenceResult:
            return self._run_single_inference(
                sampling_client=sampling_client,
                example=example,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                stop_sequences=stop_sequences,
                json_output=json_output,
                json_output_key=json_output_key,
            )
        
        if show_progress:
            with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                console=self.console,
            ) as progress:
                task = progress.add_task("Running inference...", total=len(examples))
                
                # Note: Tinker may have rate limits, so we run sequentially by default
                # Adjust max_concurrency based on your Tinker plan
                with ThreadPoolExecutor(max_workers=self.max_concurrency) as executor:
                    futures = [executor.submit(process_example, ex) for ex in examples]
                    
                    for future in futures:
                        result = future.result()
                        results.append(result)
                        progress.advance(task)
        else:
            with ThreadPoolExecutor(max_workers=self.max_concurrency) as executor:
                results = list(executor.map(process_example, examples))
        
        # Summary
        n_success = sum(1 for r in results if r.error is None)
        n_errors = len(results) - n_success
        total_tokens = sum(r.total_tokens for r in results)
        avg_latency = sum(r.latency_ms for r in results) / len(results) if results else 0
        
        self.console.print(f"[green]✓[/green] Completed: {n_success}/{len(results)} successful")
        if n_errors > 0:
            self.console.print(f"[yellow]![/yellow] Errors: {n_errors}")
        self.console.print(f"[dim]Total tokens: {total_tokens:,} | Avg latency: {avg_latency:.0f}ms[/dim]")
        
        return results
    
    def save_predictions(self, results: list[InferenceResult], output_path: Path) -> None:
        """Save inference results to JSONL file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f:
            for result in results:
                record = {
                    "id": result.id,
                    "input": result.input,
                    "output": result.output,
                    "normalized_output": result.normalized_output,
                    "expected": result.expected,
                    "latency_ms": result.latency_ms,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.total_tokens,
                    "error": result.error,
                    "metadata": result.metadata,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        
        self.console.print(f"[dim]Saved predictions to: {output_path}[/dim]")
    
    def load_predictions(self, path: Path) -> list[InferenceResult]:
        """Load inference results from JSONL file."""
        results = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                results.append(InferenceResult(
                    id=record["id"],
                    input=record["input"],
                    output=record["output"],
                    expected=record.get("expected"),
                    normalized_output=record.get("normalized_output"),
                    latency_ms=record.get("latency_ms", 0),
                    prompt_tokens=record.get("prompt_tokens", 0),
                    completion_tokens=record.get("completion_tokens", 0),
                    total_tokens=record.get("total_tokens", 0),
                    error=record.get("error"),
                    metadata=record.get("metadata", {}),
                ))
        return results
