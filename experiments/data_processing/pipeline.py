"""Generate-filter-accumulate loop for data processing experiments.

Generates synthetic data in batches, applies composable filters inline,
and accumulates accepted samples until the target size is reached.
"""

import asyncio
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from filters import BaseFilter
from generate import (
    BENCHMARKS,
    NO_RECIPE_DIR,
    GEN_DIR,
    GenConfig,
    ModelConfig,
    build_user_prompt,
    format_demo,
    format_row,
    generate_batch,
    load_labels,
    log_cost,
    make_client,
)

METRICS_DIR = NO_RECIPE_DIR / "artifacts" / "data_processing"


# ── Prompt helpers ───────────────────────────────────────────────────────


def make_fewshot_prompt_fn(
    bench: str,
    spec: dict,
    pool: list[dict],
    labels: list[str] | None = None,
    k: int = 8,
):
    """Create a few-shot random prompt function.

    Each invocation randomly selects *k* examples from *pool*, matching
    the generation strategy in conditioning/few_shot.py (random
    sampler with per-call resampling).
    """

    def prompt_fn(_idx):
        examples = random.sample(pool, min(k, len(pool)))
        ex_block = "\n\nBelow are example outputs for reference.\n<examples>\n"
        for di, ex in enumerate(examples, 1):
            ex_block += (
                f"<example{di}>{format_demo(bench, spec, ex)}</example{di}>\n"
            )
        ex_block += "</examples>"
        target = random.choice(labels) if labels else None
        usr_p = build_user_prompt(
            bench, spec, target_label=target, examples_block=ex_block,
        )
        return spec["role"], usr_p

    return prompt_fn


def enrich_spec(bench: str, spec: dict) -> dict:
    """Return a copy of *spec* with ``_labels`` added for classification."""
    enriched = dict(spec)
    if spec.get("type") == "classification":
        enriched["_labels"] = load_labels(bench)
    return enriched


# ── Metrics logging ──────────────────────────────────────────────────────


def _log_filter_metrics(
    bench: str,
    method: str,
    model: str,
    target: int,
    metrics: dict,
) -> None:
    path = METRICS_DIR / "filter_metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "benchmark": bench,
        "method": method,
        "model": model,
        "target_size": target,
        **metrics,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ── Core loop ────────────────────────────────────────────────────────────


async def generate_filtered_dataset(
    bench: str,
    method_tag: str,
    mc: ModelConfig,
    target_size: int,
    filters: list[BaseFilter],
    config: GenConfig | None = None,
    prompt_fn=None,
    batch_size: int = 100,
    max_multiplier: float = 10.0,
) -> tuple[Path, dict]:
    """Generate synthetic data with inline filtering.

    Generates in batches, applies *filters* sequentially to each batch,
    and accumulates accepted samples until *target_size* is reached or
    the safety cap (*target_size* × *max_multiplier*) is hit.

    Returns ``(output_path, metrics_dict)``.
    """
    spec = BENCHMARKS[bench]
    outfile = GEN_DIR / f"{bench}_{method_tag}_{mc.short}_n{target_size}.jsonl"
    if outfile.exists():
        print(f"[{bench}:{method_tag}] SKIP — {outfile.name} already exists")
        return outfile, {}

    max_total = int(target_size * max_multiplier)
    client = make_client(mc)
    cfg = config or GenConfig()
    enriched = enrich_spec(bench, spec)

    if prompt_fn is None:
        usr = build_user_prompt(bench, spec)
        prompt_fn = lambda _idx, _s=spec["role"], _u=usr: (_s, _u)

    for f in filters:
        f.reset()

    accepted: list[dict] = []
    total_generated = 0
    total_pt = 0
    total_ct = 0
    t0 = time.monotonic()

    print(
        f"[{bench}:{method_tag}:{mc.short}] "
        f"Target {target_size}, filters: {[f.name for f in filters]}"
    )

    while len(accepted) < target_size and total_generated < max_total:
        remaining = target_size - len(accepted)
        if total_generated > 0 and len(accepted) > 0:
            rate = len(accepted) / total_generated
            needed = int(remaining / max(rate, 0.01) * 1.2)
            batch_n = max(10, min(batch_size, needed))
        else:
            batch_n = min(batch_size, max(remaining, 10))
        batch_n = min(batch_n, max_total - total_generated)
        if batch_n <= 0:
            break

        raw, pt, ct = await generate_batch(
            client, mc.model, "", "", batch_n,
            config=cfg, prompt_fn=prompt_fn,
        )
        total_pt += pt
        total_ct += ct
        total_generated += len(raw)

        formatted = []
        for r in raw:
            try:
                formatted.append(format_row(bench, spec, r))
            except Exception:
                pass

        for filt in filters:
            if not formatted:
                break
            mask = await filt.filter_batch(formatted, accepted, enriched, bench)
            formatted = [s for s, ok in zip(formatted, mask) if ok]

        accepted.extend(formatted)
        rate = len(accepted) / max(total_generated, 1)
        print(
            f"  batch +{len(formatted)} accepted | "
            f"total {len(accepted)}/{target_size} | "
            f"rate {rate:.1%} | generated {total_generated}"
        )

    accepted = accepted[:target_size]
    elapsed = time.monotonic() - t0

    outfile.parent.mkdir(parents=True, exist_ok=True)
    with open(outfile, "w") as f:
        for row in accepted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    log_cost(
        bench, method_tag, mc.short, target_size,
        total_pt, total_ct, latency_seconds=elapsed,
    )

    metrics = {
        "total_generated": total_generated,
        "accepted": len(accepted),
        "acceptance_rate": round(len(accepted) / max(total_generated, 1), 4),
        "prompt_tokens": total_pt,
        "completion_tokens": total_ct,
        "elapsed_seconds": round(elapsed, 1),
    }
    _log_filter_metrics(bench, method_tag, mc.short, target_size, metrics)

    print(
        f"[{bench}:{method_tag}] Done → {outfile.name} "
        f"({len(accepted)} rows, rate={metrics['acceptance_rate']:.1%}, "
        f"{elapsed:.0f}s)"
    )

    if len(accepted) < target_size:
        print(
            f"  WARNING: only {len(accepted)}/{target_size} accepted "
            f"after {total_generated} generations (cap reached)"
        )

    return outfile, metrics
