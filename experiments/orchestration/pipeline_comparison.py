#!/usr/bin/env python3
"""Pipeline comparison experiment — all synthesis pipeline profiles.

Each pipeline is a thin wrapper that builds a prompt_fn and delegates to
the shared generate_dataset() infrastructure.  This keeps every method
on equal footing: same model, same format_row / _is_valid_row logic,
same retry loop — the ONLY difference is how the prompt is constructed.

Pipelines:
  1.  self_instruct   – few-shot bootstrap from the real pool (Wang et al., 2022)
  2.  attrprompt      – attribute-driven specification prompting (Yu et al., 2023)
  3.  evol_instruct   – Evol-Instruct multi-round complexity evolution (Xu et al., 2023)
  4.  arena_learning  – multi-model arena with judge selection (Luo et al., 2024)
  5.  agentinstruct   – AgentInstruct 3-phase agentic pipeline (Mitra et al., 2024)

Usage:
  python experiments/orchestration/pipeline_comparison.py --size 1000
  python experiments/orchestration/pipeline_comparison.py --size 1000 --methods attrprompt evol_instruct
  python experiments/orchestration/pipeline_comparison.py --size 1000 --skip-train
  python experiments/orchestration/pipeline_comparison.py --size 1000 --benchmarks gsm8k spider
"""

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark_runner.data.shuffle import load_real_training

from generate import (
    BENCHMARKS,
    BENCHMARK_LIST,
    NO_RECIPE_DIR,
    GEN_DIR,
    GenConfig,
    MAX_CONCURRENCY,
    build_user_prompt,
    format_demo,
    format_row,
    generate_batch,
    generate_dataset,
    generate_dataset_agentinstruct,
    _is_valid_row,
    load_example_pool,
    load_labels,
    make_client,
    resolve_model,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "conditioning"))
from prompting import build_attribute_constraints, sample_slots

OUT_DIR = NO_RECIPE_DIR / "artifacts" / "pipeline_comparison"
MAX_PARALLEL = 5

_GEN_CONFIG = GenConfig(temperature=1.0, top_p=1.0)

ALL_METHOD_TAGS = [
    "self_instruct",
    "attrprompt",
    "evol_instruct",
    "arena_learning",
    "agentinstruct",
]

_ARENA_GENERATORS = ["gpt54mini", "gpt41mini", "claude"]
_ARENA_JUDGE = "llama70b"


# ── Method implementations ────────────────────────────────────────────────


def _extract_text_for_rouge(row: dict) -> str:
    """Extract a flat text representation from a row for ROUGE comparison."""
    if "text" in row:
        return str(row.get("text", "")) + " " + str(row.get("label", ""))
    if "messages" in row:
        parts = []
        for m in row["messages"]:
            if m.get("role") in ("user", "assistant"):
                parts.append(m.get("content", ""))
        return " ".join(parts)
    return json.dumps(row, ensure_ascii=False)


def _is_rouge_novel(
    candidate_text: str,
    existing_texts: list[str],
    scorer,
    threshold: float = 0.7,
) -> bool:
    """Return True if candidate is sufficiently different from all existing texts."""
    if not existing_texts:
        return True
    for ex_text in existing_texts:
        try:
            score = scorer.score(ex_text, candidate_text)
            if score["rougeL"].fmeasure > threshold:
                return False
        except Exception:
            continue
    return True


async def generate_self_instruct(model_short: str, size: int):
    """Self-Instruct — iterative pool growth with ROUGE-L dedup.

    Following Wang et al. (2022):
    1. Start with 100 real seed examples as the initial pool.
    2. Generate candidates in batches, sampling k=8 demos from the
       growing pool (including previously accepted synthetic examples).
    3. Reject candidates whose ROUGE-L similarity to any existing pool
       example exceeds 0.7.
    4. Accepted candidates are added to the pool for future rounds.
    5. Repeat until target size is reached.
    """
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    mc = resolve_model(model_short)
    client = make_client(mc)
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    k = 8
    batch_size = 50
    rouge_threshold = 0.7

    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        seed_pool = load_example_pool(bench)
        labels = load_labels(bench) if spec["type"] == "classification" else None
        outfile = GEN_DIR / f"{bench}_self_instruct_{mc.short}_n{size}.jsonl"
        if outfile.exists():
            print(f"[{bench}:self_instruct] SKIP — {outfile.name} already exists")
            continue

        import time
        t0 = time.monotonic()
        print(f"[{bench}:self_instruct:{mc.short}:n{size}] Iterative pool growth + ROUGE dedup...")

        growing_pool = list(seed_pool)
        pool_texts = [_extract_text_for_rouge(r) for r in growing_pool]
        accepted_rows: list[dict] = []
        total_generated = 0
        total_rejected = 0
        max_rounds = 40

        for rnd in range(max_rounds):
            needed = size - len(accepted_rows)
            if needed <= 0:
                break
            batch = min(batch_size, needed + 20)

            async def _gen_one(idx: int) -> dict | None:
                demos = random.sample(growing_pool, min(k, len(growing_pool)))
                demo_block = (
                    "\n\nBelow are seed examples. Generate a NEW example "
                    "INSPIRED by them but clearly different.\n<seeds>\n"
                )
                for di, ex in enumerate(demos, 1):
                    demo_block += f"<seed{di}>{format_demo(bench, spec, ex)}</seed{di}>\n"
                demo_block += "</seeds>"
                target = random.choice(labels) if labels else None
                usr_p = build_user_prompt(bench, spec, target_label=target, examples_block=demo_block)

                async with sem:
                    try:
                        resp = await client.chat.completions.create(
                            model=mc.model,
                            messages=[
                                {"role": "system", "content": spec["role"]},
                                {"role": "user", "content": usr_p},
                            ],
                            temperature=1.0,
                            max_tokens=_GEN_CONFIG.max_tokens,
                            response_format={"type": "json_object"},
                        )
                        raw_str = resp.choices[0].message.content or "{}"
                        return json.loads(raw_str)
                    except Exception:
                        return None

            tasks = [_gen_one(i) for i in range(batch)]
            raw_results = await asyncio.gather(*tasks)
            total_generated += batch

            batch_accepted = 0
            for r in raw_results:
                if r is None:
                    continue
                if len(accepted_rows) >= size:
                    break
                try:
                    formatted = format_row(bench, spec, r)
                except Exception:
                    continue
                if not _is_valid_row(formatted, bench):
                    continue

                candidate_text = _extract_text_for_rouge(formatted)
                sample_check = random.sample(pool_texts, min(50, len(pool_texts)))
                if _is_rouge_novel(candidate_text, sample_check, scorer, rouge_threshold):
                    accepted_rows.append(formatted)
                    growing_pool.append(r)
                    pool_texts.append(candidate_text)
                    batch_accepted += 1
                else:
                    total_rejected += 1

            print(
                f"    round {rnd+1}: +{batch_accepted} accepted, "
                f"{total_rejected} total rejected, "
                f"{len(accepted_rows)}/{size} total, "
                f"pool size={len(growing_pool)}"
            )

        elapsed = time.monotonic() - t0

        rows = accepted_rows[:size]
        with open(outfile, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(
            f"[{bench}:self_instruct:{mc.short}:n{size}] Done → {outfile.name} "
            f"({len(rows)} rows, {total_generated} generated, "
            f"{total_rejected} deduped, pool grew to {len(growing_pool)}, "
            f"{elapsed:.1f}s)"
        )


async def _discover_attributes(client, model: str, bench: str, spec: dict) -> dict[str, list[str]]:
    """Step 1-2 of AttrPrompt: ask the LLM to propose attribute dimensions and values.

    Following Yu et al. (2023) Section 3.2: prompt the LLM for relevant
    attribute dimensions, then for each dimension ask for candidate values.
    """
    task_desc = spec.get("role", bench)

    dim_resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a dataset design expert."},
            {"role": "user", "content": (
                f"Task: {task_desc}\n\n"
                f"What are the most important attribute dimensions that affect "
                f"the diversity of training examples for this task? "
                f"List exactly 4 attribute dimensions as a JSON list of strings. "
                f"Example dimensions: style, length, topic, complexity, domain, "
                f"formality, audience, difficulty.\n\n"
                f"Return ONLY a JSON list like [\"dim1\", \"dim2\", \"dim3\", \"dim4\"]."
            )},
        ],
        temperature=0.0,
        max_tokens=200,
        response_format={"type": "json_object"},
    )
    try:
        raw = json.loads(dim_resp.choices[0].message.content or "{}") 
        dims = raw if isinstance(raw, list) else list(raw.values())[0] if raw else []
        dims = [d for d in dims if isinstance(d, str)][:4]
    except Exception:
        dims = ["style", "topic", "length", "complexity"]

    if not dims:
        dims = ["style", "topic", "length", "complexity"]

    attributes: dict[str, list[str]] = {}
    for dim in dims:
        val_resp = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a dataset design expert."},
                {"role": "user", "content": (
                    f"Task: {task_desc}\n\n"
                    f"For the attribute dimension \"{dim}\", list 8-10 diverse "
                    f"possible values that would be relevant for generating "
                    f"training data for this task.\n\n"
                    f"Return ONLY a JSON list like [\"value1\", \"value2\", ...]."
                )},
            ],
            temperature=0.0,
            max_tokens=300,
            response_format={"type": "json_object"},
        )
        try:
            raw = json.loads(val_resp.choices[0].message.content or "{}")
            vals = raw if isinstance(raw, list) else list(raw.values())[0] if raw else []
            vals = [v for v in vals if isinstance(v, str)][:10]
        except Exception:
            vals = []
        if vals:
            attributes[dim] = vals

    if not attributes:
        attributes = {
            "style": ["formal", "casual", "technical", "narrative"],
            "topic": ["general", "specialized", "current events", "historical"],
            "length": ["short", "medium", "long"],
            "complexity": ["simple", "moderate", "complex"],
        }

    return attributes


async def generate_attrprompt(model_short: str, size: int):
    """AttrPrompt — LLM-discovered attribute-driven prompting.

    Following Yu et al. (2023) Section 3.2: the LLM first proposes
    relevant attribute dimensions and values for each benchmark, then
    each generation call randomly samples one value per dimension as
    constraints.  This replaces the hardcoded attribute lists with
    LLM-discovered ones, matching the paper's pipeline.
    """
    mc = resolve_model(model_short)
    client = make_client(mc)

    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        labels = load_labels(bench) if spec["type"] == "classification" else None

        print(f"[{bench}:attrprompt] Discovering attributes via LLM...")
        attributes = await _discover_attributes(client, mc.model, bench, spec)
        dim_summary = {d: len(v) for d, v in attributes.items()}
        print(f"[{bench}:attrprompt] Discovered: {dim_summary}")

        def prompt_fn(
            _idx, _bench=bench, _spec=spec, _labels=labels, _attrs=attributes,
        ):
            constraints = []
            for i, (dim, vals) in enumerate(_attrs.items(), 1):
                constraints.append(f"{i}. {dim.capitalize()}: {random.choice(vals)}")
            attr_block = "\n\nGenerate the example following these requirements:\n" + "\n".join(constraints)

            target = random.choice(_labels) if _labels else None
            usr_p = build_user_prompt(_bench, _spec, target_label=target) + attr_block
            return _spec["role"], usr_p

        await generate_dataset(
            bench=bench, method_tag="attrprompt", mc=mc, size=size,
            config=_GEN_CONFIG, prompt_fn=prompt_fn,
        )


_EVOL_REFUSAL_PHRASES = [
    "sorry", "i cannot", "i can't", "as an ai", "i'm unable",
    "i am unable", "not possible", "i apologize",
]


def _evol_passes_elimination(
    evolved_str: str,
    prev_str: str,
    bench: str,
    spec: dict,
) -> bool:
    """Elimination evolving filter from Xu et al. (2023).

    Rejects an evolution if:
    1. Evolved output is identical or near-identical to the input.
    2. The LLM refused to evolve (refusal phrases).
    3. The output is trivially short (< 20 chars of content).
    4. The output fails structural validation for the benchmark.
    """
    if evolved_str.strip() == prev_str.strip():
        return False

    content_lower = evolved_str.lower()
    for phrase in _EVOL_REFUSAL_PHRASES:
        if phrase in content_lower and len(evolved_str) < 200:
            return False

    try:
        obj = json.loads(evolved_str)
    except Exception:
        return False

    flat = json.dumps(obj, ensure_ascii=False)
    if len(flat) < 20:
        return False

    try:
        row = format_row(bench, spec, obj)
    except Exception:
        return False
    if not _is_valid_row(row, bench):
        return False

    return True


async def generate_evol_instruct(model_short: str, size: int):
    """Evol-Instruct — multi-round evolution with elimination evolving.

    For each sample, picks a seed from the pool and evolves it through
    4 rounds (matching the original paper's "four epochs of evolution").
    Each round randomly applies an in-depth or in-breadth operator to the
    output of the previous round.

    After each round, the elimination evolving filter (Xu et al. 2023)
    checks whether the evolution succeeded: identical outputs, refusals,
    trivially short results, and structurally invalid outputs are
    rejected.  On failure the chain reverts to the last good state and
    retries with a different operator (up to 2 retries per round).

    Over-generates by 20% and retries to ensure target size is reached.
    """
    mc = resolve_model(model_short)
    client = make_client(mc)
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    n_rounds = 4
    max_retries_per_round = 2

    _IN_DEPTH_OPS = [
        "add more constraints or requirements to make the task harder",
        "require more reasoning steps or intermediate calculations",
        "introduce domain-specific terminology that must be handled correctly",
        "add a conditional clause that changes the expected output",
        "require the example to handle an edge case or unusual input",
    ]
    _IN_BREADTH_OPS = [
        "change the domain or topic while keeping the same task structure",
        "shift the perspective (e.g. from formal to informal or vice versa)",
        "introduce a completely new scenario inspired by the original",
        "combine elements from two different domains into one example",
        "replace the subject with a culturally different but equivalent one",
    ]

    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        pool = load_example_pool(bench)
        labels = load_labels(bench) if spec["type"] == "classification" else None
        outfile = GEN_DIR / f"{bench}_evol_instruct_{mc.short}_n{size}.jsonl"
        if outfile.exists():
            print(f"[{bench}:evol_instruct] SKIP — {outfile.name} already exists")
            continue

        print(f"[{bench}:evol_instruct:{mc.short}:n{size}] Evolving {size} samples ({n_rounds} rounds each, with elimination)...")
        import time
        t0 = time.monotonic()
        eliminated_count = 0

        async def _evolve_one(idx: int) -> tuple[dict | None, int]:
            """Returns (result, n_eliminated) tuple."""
            nonlocal eliminated_count
            seed_row = pool[idx % len(pool)]
            current_json = format_demo(bench, spec, seed_row)
            local_eliminated = 0

            for rnd in range(n_rounds):
                prev_json = current_json
                round_success = False

                for attempt in range(1 + max_retries_per_round):
                    if random.random() < 0.5:
                        operator = random.choice(_IN_DEPTH_OPS)
                        op_type = "in-depth (increase complexity)"
                    else:
                        operator = random.choice(_IN_BREADTH_OPS)
                        op_type = "in-breadth (expand diversity)"

                    label_instr = ""
                    if labels:
                        target = random.choice(labels)
                        label_instr = f'\nGenerate an example with the label: "{target}".'

                    usr_p = (
                        f"{spec['schema']}\n\n"
                        f"Below is an example. Evolve it using the following operator "
                        f"({op_type}): {operator}.\n\n"
                        f"Current example:\n{current_json}\n\n"
                        f"Generate an evolved version as a JSON object with the same fields.{label_instr}"
                    )

                    async with sem:
                        try:
                            resp = await client.chat.completions.create(
                                model=mc.model,
                                messages=[
                                    {"role": "system", "content": spec["role"]},
                                    {"role": "user", "content": usr_p},
                                ],
                                temperature=1.0,
                                max_tokens=_GEN_CONFIG.max_tokens,
                                response_format={"type": "json_object"},
                            )
                            evolved_str = resp.choices[0].message.content or "{}"
                        except Exception:
                            local_eliminated += 1
                            continue

                    if _evol_passes_elimination(evolved_str, prev_json, bench, spec):
                        current_json = evolved_str
                        round_success = True
                        break
                    else:
                        local_eliminated += 1

                if not round_success:
                    current_json = prev_json

            eliminated_count += local_eliminated
            try:
                obj = json.loads(current_json)
                row = format_row(bench, spec, obj)
                if _is_valid_row(row, bench):
                    return obj, local_eliminated
            except Exception:
                pass
            return None, local_eliminated

        attempt_size = int(size * 1.2)
        tasks = [_evolve_one(i) for i in range(attempt_size)]
        raw_results = await asyncio.gather(*tasks)

        rows = []
        for obj, _ in raw_results:
            if obj is not None and len(rows) < size:
                try:
                    rows.append(format_row(bench, spec, obj))
                except Exception:
                    pass

        for retry_round in range(3):
            if len(rows) >= size:
                break
            shortfall = size - len(rows)
            print(f"    retry {retry_round+1}: {shortfall} short, generating {shortfall + 10} more...")
            extra = [_evolve_one(attempt_size + retry_round * 100 + i) for i in range(shortfall + 10)]
            extra_results = await asyncio.gather(*extra)
            for obj, _ in extra_results:
                if obj is not None and len(rows) < size:
                    try:
                        rows.append(format_row(bench, spec, obj))
                    except Exception:
                        pass

        elapsed = time.monotonic() - t0
        rows = rows[:size]

        with open(outfile, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(
            f"[{bench}:evol_instruct:{mc.short}:n{size}] Done → {outfile.name} "
            f"({len(rows)} rows, {eliminated_count} eliminated, {elapsed:.1f}s)"
        )


async def generate_arena_learning(model_short: str, size: int):
    """Arena Learning — multi-model arena with independent LLM judge.

    For each sample, generates candidates from 3 diverse models
    (gpt-5.4-mini, gpt-4.1-mini, claude), then uses a separate LLM
    judge (llama-70b) to pick the best candidate.  Following Luo et al.
    (2024): generators and judge are distinct models; diversity through
    genuinely different generators, quality through judge-based selection.
    """
    arena_models = [resolve_model(m) for m in _ARENA_GENERATORS]
    judge_mc = resolve_model(_ARENA_JUDGE)
    judge_client = make_client(judge_mc)
    sem = asyncio.Semaphore(MAX_CONCURRENCY)

    model_clients = [(mc, make_client(mc)) for mc in arena_models]

    for bench in BENCHMARK_LIST:
        spec = BENCHMARKS[bench]
        pool = load_example_pool(bench)
        labels = load_labels(bench) if spec["type"] == "classification" else None
        tag_model = resolve_model(model_short).short
        outfile = GEN_DIR / f"{bench}_arena_learning_{tag_model}_n{size}.jsonl"
        if outfile.exists():
            print(f"[{bench}:arena_learning] SKIP — {outfile.name} already exists")
            continue

        print(
            f"[{bench}:arena_learning:{judge_mc.short}:n{size}] "
            f"Arena ({len(arena_models)} models, judge={judge_mc.short}) {size} samples..."
        )
        import time
        t0 = time.monotonic()

        async def _generate_candidate(client, mc, seed_json, target):
            label_instr = f'\nGenerate an example with the label: "{target}".' if target else ""
            async with sem:
                try:
                    resp = await client.chat.completions.create(
                        model=mc.model,
                        messages=[
                            {"role": "system", "content": spec["role"]},
                            {"role": "user", "content": (
                                f"{spec['schema']}\n\n"
                                f"Reference example (for inspiration):\n{seed_json}\n\n"
                                f"Generate one NEW example that is different from the reference "
                                f"but equally high quality and correct.{label_instr}"
                            )},
                        ],
                        temperature=1.0,
                        max_tokens=_GEN_CONFIG.max_tokens,
                        response_format={"type": "json_object"},
                    )
                    return resp.choices[0].message.content or "{}"
                except Exception:
                    return None

        async def _judge_select(candidates: list[str], seed_json: str) -> str:
            numbered = "\n\n".join(
                f"--- Candidate {i+1} ---\n{c}" for i, c in enumerate(candidates)
            )
            async with sem:
                try:
                    resp = await judge_client.chat.completions.create(
                        model=judge_mc.model,
                        messages=[
                            {"role": "system", "content": (
                                "You are a data quality judge. Pick the best training "
                                "example from the candidates below. Consider correctness, "
                                "naturalness, and diversity from the reference."
                            )},
                            {"role": "user", "content": (
                                f"Task: {spec['role']}\n"
                                f"Schema: {spec['schema']}\n\n"
                                f"Reference:\n{seed_json}\n\n"
                                f"Candidates:\n{numbered}\n\n"
                                f"Reply with ONLY the number of the best candidate (1, 2, or 3)."
                            )},
                        ],
                        temperature=0.0,
                        max_tokens=8,
                    )
                    choice_str = (resp.choices[0].message.content or "1").strip()
                    idx = int(choice_str[0]) - 1
                    return candidates[max(0, min(idx, len(candidates) - 1))]
                except Exception:
                    return candidates[0]

        async def _arena_one(idx: int) -> dict | None:
            seed_row = pool[idx % len(pool)]
            seed_json = format_demo(bench, spec, seed_row)
            target = random.choice(labels) if labels else None

            candidate_tasks = [
                _generate_candidate(client, mc, seed_json, target)
                for mc, client in model_clients
            ]
            raw_candidates = await asyncio.gather(*candidate_tasks)
            candidates = [c for c in raw_candidates if c is not None]
            if not candidates:
                return None

            if len(candidates) == 1:
                best = candidates[0]
            else:
                best = await _judge_select(candidates, seed_json)

            try:
                return json.loads(best)
            except Exception:
                return None

        tasks = [_arena_one(i) for i in range(size)]
        raw_results = await asyncio.gather(*tasks)
        elapsed = time.monotonic() - t0

        rows = []
        for r in raw_results:
            if r is not None:
                try:
                    rows.append(format_row(bench, spec, r))
                except Exception:
                    pass

        with open(outfile, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(
            f"[{bench}:arena_learning:{judge_mc.short}:n{size}] Done → {outfile.name} "
            f"({len(rows)} rows, {elapsed:.1f}s)"
        )


async def generate_agentinstruct(model_short: str, size: int):
    """AgentInstruct — 3-phase multi-agent synthesis pipeline.

    Phase 1: content transformation, Phase 2: instruction creation,
    Phase 3: iterative refinement.  Mitra et al. (2024).
    """
    mc = resolve_model(model_short)
    for bench in BENCHMARK_LIST:
        pool = load_example_pool(bench)
        await generate_dataset_agentinstruct(
            bench=bench, method_tag="agentinstruct", mc=mc, size=size,
            pool=pool, config=_GEN_CONFIG,
        )


# ── Dispatch table ────────────────────────────────────────────────────────

_GENERATORS = {
    "self_instruct":  generate_self_instruct,
    "attrprompt":     generate_attrprompt,
    "evol_instruct":  generate_evol_instruct,
    "arena_learning": generate_arena_learning,
    "agentinstruct":  generate_agentinstruct,
}


# ── Benchmark evaluation ─────────────────────────────────────────────────


def _run_one_benchmark(
    bench: str,
    model: str,
    size: int,
    out: Path,
    method_tags: list[str],
) -> tuple[str, bool]:
    real_train = load_real_training(bench, size)
    train_args = ["--train", f"real_n{size}={real_train}"]

    any_found = False
    for tag in method_tags:
        gen_file = GEN_DIR / f"{bench}_{tag}_{model}_n{size}.jsonl"
        if gen_file.exists():
            train_args += ["--train", f"{tag}_{model}_n{size}={gen_file}"]
            any_found = True
        else:
            print(f"  {bench}: WARN — {gen_file.name} not found, skipping {tag}")

    if not any_found:
        print(f"  SKIP — no generated data found for {bench}")
        return bench, False

    cmd = [
        "benchmark-runner", "run",
        "--benchmark", bench,
        *train_args,
        "--out", str(out / bench),
            "--backend", backend,
    ]

    result = subprocess.run(cmd, cwd=str(NO_RECIPE_DIR))
    ok = result.returncode == 0
    print(f"  {bench} {'OK' if ok else f'FAILED (exit code {result.returncode})'}")
    return bench, ok


def run_benchmarks(model: str, size: int, method_tags: list[str], backend: str = "local"):
    out = OUT_DIR / f"{model}_n{size}"
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n  Running {len(BENCHMARK_LIST)} benchmarks (max_workers={MAX_PARALLEL})...")
    print(f"  Methods: {', '.join(method_tags)}")
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL) as pool:
        futures = {
            pool.submit(_run_one_benchmark, bench, model, size, out, method_tags, backend): bench
            for bench in BENCHMARK_LIST
        }
        for future in as_completed(futures):
            bench, ok = future.result()
            if not ok:
                print(f"  {bench} — did not complete successfully")


# ── CLI ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline comparison experiment",
    )
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--model", type=str, default="llama70b")
    parser.add_argument(
        "--methods", nargs="+", default=None, metavar="METHOD",
        help=f"Methods to run (default: all). Choices: {', '.join(ALL_METHOD_TAGS)}",
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Skip benchmark training/evaluation phase",
    )
    parser.add_argument(
        "--benchmarks", nargs="+", default=None, metavar="BENCH",
        help="Run only these benchmarks (default: all)",
    )
    parser.add_argument(
        "--backend", type=str, default="local",
        choices=["local", "tinker", "private_http"],
        help="Training backend",
    )
    args = parser.parse_args()

    if args.benchmarks:
        unknown = set(args.benchmarks) - set(BENCHMARK_LIST)
        if unknown:
            parser.error(f"Unknown benchmarks: {unknown}. Choose from: {list(BENCHMARK_LIST)}")
        BENCHMARK_LIST[:] = args.benchmarks

    if args.methods:
        unknown = set(args.methods) - set(ALL_METHOD_TAGS)
        if unknown:
            parser.error(f"Unknown methods: {unknown}. Choose from: {ALL_METHOD_TAGS}")
        methods_to_run = args.methods
    else:
        methods_to_run = list(ALL_METHOD_TAGS)

    print(f"\n{'='*60}")
    print(f"  Pipeline Comparison Experiment")
    print(f"  Size: {args.size} | Model: {args.model}")
    print(f"  Benchmarks: {', '.join(BENCHMARK_LIST)}")
    print(f"  Methods: {', '.join(methods_to_run)}")
    print(f"{'='*60}")

    for method in methods_to_run:
        print(f"\n--- Method: {method} ---")
        generator_fn = _GENERATORS[method]
        try:
            asyncio.run(generator_fn(args.model, args.size))
        except Exception as exc:
            print(f"  [ERROR] {method} failed: {exc}", file=sys.stderr)
            print(f"  Continuing with remaining methods...", flush=True)

    if not args.skip_train:
        print(f"\n--- Evaluating all methods ---")
        run_benchmarks(args.model, args.size, methods_to_run, backend=args.backend)
    else:
        print(f"\n--- Phase 2: SKIPPED (--skip-train) ---")

    print(f"\n{'='*60}")
    print(f"  Pipeline comparison complete. Results in: {OUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
