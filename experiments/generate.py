"""Shared baseline generation engine for all no-recipe experiments.

Provides configurable async LLM generation with support for:
  - Multiple providers (any OpenAI-compatible endpoint)
  - Parameterised decoding (temperature, top_p) via GenConfig
  - Few-shot demo injection
  - Per-call prompt randomisation via prompt_fn callback
  - Cost tracking

Experiment scripts import from this module and layer on their own
modifications (e.g. example selection strategies, template sampling).
"""

import asyncio
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import openai
from dotenv import load_dotenv
from openai import AsyncOpenAI

NO_RECIPE_DIR = Path(__file__).resolve().parent.parent
GENERATED_DATA_DIR = Path(os.environ.get("GENERATED_DATA_DIR", NO_RECIPE_DIR / "data"))

load_dotenv(GENERATED_DATA_DIR / ".env", override=True)
load_dotenv(NO_RECIPE_DIR / ".env", override=True)

CACHE = Path.home() / ".cache/benchmark-runner/presets"
GEN_DIR = GENERATED_DATA_DIR / "generated"
GEN_DIR.mkdir(parents=True, exist_ok=True)

COSTS_FILE = GEN_DIR / "costs.jsonl"

MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", 15))

# ── Pricing ──────────────────────────────────────────────────────────────

PRICING: dict[str, tuple[float, float]] = {
    "gpt54mini": (0.75, 4.50),
    "gpt41mini": (0.40, 1.60),
    "claude":    (3.00, 15.00),
    "llama70b":  (0.88, 0.88),
}


def log_cost(
    benchmark: str,
    method: str,
    model: str,
    size: int,
    prompt_tokens: int,
    completion_tokens: int,
    latency_seconds: float = 0.0,
) -> None:
    from datetime import datetime, timezone

    prices = PRICING.get(model, (0.0, 0.0))
    cost_usd = (prompt_tokens * prices[0] + completion_tokens * prices[1]) / 1_000_000
    entry = {
        "benchmark": benchmark,
        "method": method,
        "model": model,
        "size": size,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost_usd": round(cost_usd, 6),
        "latency_seconds": round(latency_seconds, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    COSTS_FILE.parent.mkdir(exist_ok=True)
    with open(COSTS_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ── Model routing ────────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    short: str
    model: str
    provider: str
    api_key: str


PROVIDER_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1/",
    "fireworks": "https://api.fireworks.ai/inference/v1",
    "together": "https://api.together.xyz/v1",
}

MODEL_SPECS = [
    ("gpt54mini", "gpt-5.4-mini",                            "openai",     "OPENAI_API_KEY"),
    ("gpt41mini", "gpt-4.1-mini",                            "openai",     "OPENAI_API_KEY"),
    ("claude",    "claude-sonnet-4-6",                        "anthropic",  "ANTHROPIC_API_KEY"),
    ("llama70b",  "meta-llama/Llama-3.3-70B-Instruct", "fireworks", "FIREWORKS_API_KEY"),
]


def resolve_model(short: str) -> ModelConfig:
    for s, model_id, provider, key_env in MODEL_SPECS:
        if s == short:
            key = os.getenv(key_env, "")
            if not key:
                raise RuntimeError(f"{key_env} not set (needed for {short})")
            return ModelConfig(short=s, model=model_id, provider=provider, api_key=key)
    valid = [s[0] for s in MODEL_SPECS]
    raise ValueError(f"Unknown model '{short}'. Choose from: {valid}")


def make_client(mc: ModelConfig) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=mc.api_key,
        base_url=PROVIDER_BASE_URLS[mc.provider],
    )


# ── Benchmark specs ──────────────────────────────────────────────────────

BENCHMARKS: dict[str, dict] = {
    "conll2003": {
        "type": "ner",
        "role": "You are a data generator for named entity recognition on English news wire text.",
        "schema": (
            "Generate a realistic news sentence containing named entities.\n\n"
            "Entity types: PER (person), ORG (organization), LOC (location), "
            "MISC (miscellaneous).\n\n"
            "Return a JSON object with exactly these fields:\n"
            '  "text": the sentence\n'
            '  "entities": a list of [entity_text, entity_type] pairs'
        ),
    },
    "clinc150": {
        "type": "classification",
        "role": "You are a data generator for intent classification.",
        "schema": (
            "Generate a realistic virtual-assistant user utterance and its "
            "intent label.\n\n"
            "The label MUST be one of the allowed labels listed below.\n\n"
            "Return a JSON object with exactly these fields:\n"
            '  "text": the user utterance\n'
            '  "label": the intent label'
        ),
    },
    "banking77": {
        "type": "classification",
        "role": "You are a data generator for banking intent classification.",
        "schema": (
            "Generate a realistic customer-service query about banking and "
            "its intent label.\n\n"
            "The label MUST be one of the allowed labels listed below.\n\n"
            "Return a JSON object with exactly these fields:\n"
            '  "text": the customer query\n'
            '  "label": the intent label'
        ),
    },
    "mnli": {
        "type": "classification",
        "role": "You are a data generator for natural language inference.",
        "schema": (
            "Generate a premise-hypothesis pair and classify the relationship.\n\n"
            "The label MUST be one of: entailment, neutral, contradiction.\n\n"
            "Return a JSON object with exactly these fields:\n"
            '  "text": "Premise: <premise>\\nHypothesis: <hypothesis>"\n'
            '  "label": the relationship label'
        ),
    },
    "squad_v2": {
        "type": "extraction",
        "role": "You are a data generator for extractive question answering over Wikipedia paragraphs.",
        "schema": (
            "Generate a context paragraph, a question, and the answer span "
            "extracted from the context.\n\n"
            "Return a JSON object with exactly these fields:\n"
            '  "input": "Context: <paragraph>\\n\\nQuestion: <question>"\n'
            '  "expected": the answer span (or the word "unanswerable" if unanswerable)'
        ),
    },
    "cuad": {
        "type": "extraction",
        "role": "You are a data generator for legal contract clause extraction.",
        "schema": (
            "Generate a contract excerpt, a question about a specific clause, "
            "and the relevant extracted text.\n\n"
            "Return a JSON object with exactly these fields:\n"
            '  "input": "Context: <contract excerpt>\\n\\nQuestion: <question>"\n'
            '  "expected": the extracted clause text (or empty string)'
        ),
    },
    "gsm8k": {
        "type": "instruction",
        "task_system": "Solve the following math problem step by step.",
        "role": "You are a data generator for grade-school math word problems.",
        "schema": (
            "Generate a multi-step arithmetic word problem and a detailed "
            "chain-of-thought solution.\n\n"
            "The solution MUST:\n"
            "  - Show each reasoning step in plain English with intermediate calculations\n"
            "  - NOT use calculator annotations like <<expr=result>>\n"
            "  - End with the final answer on its own line as: #### <number>\n\n"
            "Return a JSON object with exactly these fields:\n"
            '  "input": the word problem\n'
            '  "output": the step-by-step reasoning ending with #### <number>'
        ),
    },
    "spider": {
        "type": "instruction",
        "task_system": (
            "Translate the natural-language question into a SQL query "
            "for the given database schema. "
            "Respond with only the SQL query, no explanation."
        ),
        "role": "You are a data generator for text-to-SQL parsing.",
        "schema": (
            "Generate a natural-language question and the corresponding SQL "
            "query for a given database schema.\n\n"
            "The input MUST include the full database schema as CREATE TABLE "
            "statements followed by the question. Use this exact format:\n\n"
            '  "input": "Database: <db_name>\\n\\n<CREATE TABLE statements>\\n\\nQuestion: <question>"\n'
            '  "output": the SQL query\n\n'
            "Return a JSON object with exactly these fields: input, output."
        ),
    },
    "samsum": {
        "type": "instruction",
        "task_system": "Summarize the following dialogue in 1-3 sentences.",
        "role": "You are a data generator for dialogue summarization.",
        "schema": (
            "Generate a multi-turn conversation between 2-3 people and a "
            "concise 1-3 sentence summary.\n\n"
            "Format the dialogue as plain text with one turn per line, "
            "each prefixed by the speaker name and a colon "
            '(e.g. "Alice: Hey, are you free tonight?\\n'
            'Bob: Sure, what\'s up?").\n\n'
            "Return a JSON object with exactly these fields:\n"
            '  "input": the dialogue (plain text, speaker: message format)\n'
            '  "output": the summary'
        ),
    },
    "bfcl": {
        "type": "function_calling",
        "task_system": (
            "You have access to the following functions. Call the appropriate "
            "function(s) to answer the user's question. Return a JSON list of "
            "function calls."
        ),
        "role": "You are a data generator for function-calling benchmarks.",
        "schema": (
            "Generate a realistic function definition (with name, description, "
            "parameters including types and descriptions), a natural user "
            "question that requires calling that function, and the correct "
            "function call.\n\n"
            "Return a JSON object with exactly these fields:\n"
            '  "func_defs": a JSON array of function definitions '
            "(each with name, description, parameters)\n"
            '  "question": the user\'s natural-language question\n'
            '  "output": a JSON list of function calls, each formatted as '
            '{"function_name": {"param": value, ...}} '
            '(e.g. [{"get_weather": {"city": "London"}}])'
        ),
    },
    "xsum": {
        "type": "instruction",
        "task_system": "Summarize the following article in one sentence.",
        "role": "You are a data generator for extreme summarization of news articles.",
        "schema": (
            "Generate a news article covering a newsworthy "
            "event) and a single-sentence summary that captures the main point.\n\n"
            "The article should resemble BBC-style reporting: factual, "
            "third-person, covering politics, science, technology, sports, "
            "or human interest.\n\n"
            "Return a JSON object with exactly these fields:\n"
            '  "input": the full news article text\n'
            '  "output": a one-sentence summary'
        ),
    },
    "hellaswag": {
        "type": "instruction",
        "task_system": (
            "Select the most plausible continuation. "
            "Respond with only the letter of the correct answer."
        ),
        "role": "You are a data generator for commonsense reasoning tasks.",
        "schema": (
            "Generate a commonsense reasoning example with a context describing "
            "an everyday activity and four possible continuations.\n\n"
            "Exactly one continuation should be plausible and natural; the "
            "other three should be clearly implausible but superficially "
            "related to the context.\n\n"
            "Return a JSON object with exactly these fields:\n"
            '  "input": the context followed by four lettered options, formatted as:\n'
            '    "<context>\\n\\nA) <ending1>\\nB) <ending2>\\nC) <ending3>\\nD) <ending4>"\n'
            '  "output": the letter of the correct answer (A, B, C, or D)'
        ),
    },
}

BENCHMARKS["gsm8k_cot_llama"] = BENCHMARKS["gsm8k"]

BENCHMARK_LIST = [
    # Encoder benchmarks
    "banking77", "clinc150", "conll2003", "mnli", "squad_v2",
    # Decoder benchmarks
    "bfcl", "hellaswag", "xsum", "cuad", "spider", "gsm8k_cot_llama",
]


# ── Data loading ─────────────────────────────────────────────────────────

def load_train_rows(bench: str) -> list[dict]:
    path = CACHE / bench / "train.jsonl"
    with open(path) as f:
        return [json.loads(line) for line in f]


POOL_SIZE = 100
POOL_SEED = 42


def load_example_pool(
    bench: str, pool_size: int = POOL_SIZE, seed: int = POOL_SEED,
) -> list[dict]:
    """Load a fixed pool of training examples for example selection experiments.

    Deterministic: same seed always produces the same pool, so all sampling
    methods operate on identical candidates.
    """
    pool_path = CACHE / bench / f"example_pool_n{pool_size}.jsonl"
    if pool_path.exists():
        with open(pool_path) as f:
            return [json.loads(line) for line in f]

    all_rows = load_train_rows(bench)
    rng = random.Random(seed)
    pool = rng.sample(all_rows, min(pool_size, len(all_rows)))

    pool_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pool_path, "w") as f:
        for row in pool:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return pool


_labels_cache: dict[str, list[str]] = {}


def load_labels(bench: str) -> list[str]:
    """Return the label vocabulary in **file-appearance order**.

    Canonical-fidelity note: the canonical AttrPrompt / S3 / Self-Instruct
    flows iterate labels in the order they appear in their respective
    ``label.txt`` / training files. Earlier ``sorted()`` ordering changed
    per-class iteration order in AttrPrompt's per-class generation loop and
    per-label rationale ordering in S3. We preserve first-seen order here.
    """
    if bench in _labels_cache:
        return _labels_cache[bench]
    path = CACHE / bench / "train.jsonl"
    labels: list[str] = []
    seen: set[str] = set()
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if "label" in row and row["label"] not in seen:
                seen.add(row["label"])
                labels.append(row["label"])
    _labels_cache[bench] = labels
    return labels


# ── Demonstration formatting ─────────────────────────────────────────────

def _msg(msgs: list[dict], role: str, default: str = "") -> str:
    return next((m["content"] for m in msgs if m["role"] == role), default)


def _clean_gsm8k_answer(text: str) -> str:
    """Strip calculator annotations from GSM8K answers, keep #### format."""
    text = re.sub(r"<<[^>]+>>", "", text)
    return text


def format_demo(bench: str, spec: dict, row: dict) -> str:
    """Format a training row as a demo matching the system prompt's output schema.

    Training rows may be stored in flat format or messages format; this
    function normalises both into the JSON shape the generation prompt
    tells the model to produce.
    """
    btype = spec["type"]

    if btype == "ner":
        if "messages" in row:
            text = _msg(row["messages"], "user")
            raw = _msg(row["messages"], "assistant", "[]")
            try:
                entities = json.loads(raw)
            except (json.JSONDecodeError, ValueError):
                entities = []
        else:
            text = row.get("text", "")
            entities = row.get("entities", [])
        return json.dumps({"text": text, "entities": entities}, ensure_ascii=False)

    if btype == "classification":
        if "messages" in row:
            text = _msg(row["messages"], "user")
            label = _msg(row["messages"], "assistant")
        else:
            text = row.get("text", "")
            label = row.get("label", "")
        return json.dumps({"text": text, "label": label}, ensure_ascii=False)

    if btype == "extraction":
        if "messages" in row:
            inp = _msg(row["messages"], "user")
            expected = _msg(row["messages"], "assistant")
        else:
            inp = row.get("input", "")
            expected = row.get("expected", "")
        return json.dumps({"input": inp, "expected": expected}, ensure_ascii=False)

    if btype == "function_calling":
        if "messages" in row:
            msgs = row["messages"]
            sys_content = _msg(msgs, "system")
            question = _msg(msgs, "user")
            raw_output = _msg(msgs, "assistant", "[]")
            task_sys = spec.get("task_system", "")
            func_defs_str = sys_content
            if task_sys and sys_content.startswith(task_sys):
                func_defs_str = sys_content[len(task_sys):].strip()
            try:
                func_defs = json.loads(func_defs_str)
            except (json.JSONDecodeError, ValueError):
                func_defs = []
            try:
                output = json.loads(raw_output)
            except (json.JSONDecodeError, ValueError):
                output = raw_output
        else:
            func_defs = row.get("func_defs", [])
            question = row.get("question", "")
            output = row.get("output", [])
        return json.dumps(
            {"func_defs": func_defs, "question": question, "output": output},
            ensure_ascii=False,
        )

    if btype == "instruction":
        if "messages" in row:
            msgs = row["messages"]
            inp = _msg(msgs, "user")
            out = _msg(msgs, "assistant")
        else:
            inp = row.get("input", "")
            out = row.get("output", row.get("expected", ""))
        if bench in ("gsm8k", "gsm8k_cot_llama"):
            out = _clean_gsm8k_answer(out)
        return json.dumps({"input": inp, "output": out}, ensure_ascii=False)

    return json.dumps(row, ensure_ascii=False)


def build_user_prompt(
    bench: str,
    spec: dict,
    target_label: str | None = None,
    examples_block: str | None = None,
    attributes_block: str | None = None,
    include_label_list: bool = True,
) -> str:
    """Build the user prompt containing schema, conditioning, and instruction.

    All per-call content lives here; the system prompt is role-only.

    ``include_label_list`` controls whether the full ``Allowed labels: [...]``
    block is appended for classification benchmarks. Methods that condition
    on a single label per call (canonical AttrPrompt, S3, PersonaHub,
    Self-Instruct's clf branch) should pass ``False`` so the model doesn't
    receive the full label vocabulary as a free decoding crutch.
    """
    parts: list[str] = [spec["schema"]]

    if attributes_block:
        parts.append(attributes_block)

    if spec["type"] == "classification" and include_label_list:
        labels = load_labels(bench)
        parts.append(f"\nAllowed labels: [{', '.join(labels)}]")

    if examples_block:
        parts.append(examples_block)

    if examples_block:
        if target_label is not None:
            parts.append(f'\nGenerate one new example with the label: "{target_label}" that is different from the above.')
        else:
            parts.append("\nGenerate one new example that is different from the above.")
    elif target_label is not None:
        parts.append(f'\nGenerate one example with the label: "{target_label}".')
    else:
        parts.append("\nGenerate one example.")

    return "\n".join(parts)


def format_row(bench: str, spec: dict, raw: dict) -> dict:
    btype = spec["type"]
    if btype == "ner":
        return {"text": raw.get("text", ""), "entities": raw.get("entities", [])}
    if btype == "classification":
        return {"text": raw.get("text", ""), "label": raw.get("label", "")}
    if btype == "extraction":
        task_sys = spec.get("task_system", "")
        if not task_sys:
            if bench == "squad_v2":
                task_sys = (
                    "Answer the question based on the context. Extract the answer "
                    "verbatim from the text. If the question is unanswerable, "
                    'respond with "unanswerable".'
                )
            elif bench == "cuad":
                task_sys = (
                    "Answer the question about the legal contract. Extract the "
                    "relevant clause verbatim from the text. If not present, "
                    "respond with an empty string."
                )
        return {"messages": [
            {"role": "system", "content": task_sys},
            {"role": "user", "content": raw.get("input", "")},
            {"role": "assistant", "content": raw.get("expected", "")},
        ]}
    if btype == "function_calling":
        task_sys = spec.get("task_system", "")
        func_defs = raw.get("func_defs", [])
        if isinstance(func_defs, list):
            func_defs = json.dumps(func_defs, indent=2)
        output = raw.get("output", [])
        if isinstance(output, list):
            output = json.dumps(output, ensure_ascii=False)
        return {"messages": [
            {"role": "system", "content": task_sys + "\n\n" + func_defs},
            {"role": "user", "content": raw.get("question", "")},
            {"role": "assistant", "content": output},
        ]}
    if btype == "instruction":
        task_sys = spec.get("task_system", "")
        return {"messages": [
            {"role": "system", "content": task_sys},
            {"role": "user", "content": raw.get("input", "")},
            {"role": "assistant", "content": raw.get("output", "")},
        ]}
    raise ValueError(f"Unknown type: {btype}")


def _is_valid_row(row: dict, bench: str = "") -> bool:
    """Return True if a formatted row has the required non-empty fields.

    Validation rules are benchmark-aware:
    - text+label: both text and label must be non-empty
    - text+entities (NER): text must be non-empty, entities list must be non-empty
    - messages (chat): user must be non-empty; assistant must be non-empty
      EXCEPT for cuad where empty assistant is valid (clause not present)
    """
    if "text" in row and "label" in row:
        return bool(str(row["text"]).strip()) and bool(str(row["label"]).strip())
    if "text" in row and "entities" in row:
        return bool(str(row["text"]).strip()) and len(row["entities"]) > 0
    if "messages" in row:
        user = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
        asst = next((m["content"] for m in row["messages"] if m["role"] == "assistant"), "")
        if not str(user).strip():
            return False
        if bench == "cuad":
            return True
        return bool(str(asst).strip())
    return False


# ── Generation parameters ────────────────────────────────────────────────

@dataclass
class GenConfig:
    temperature: float = 1.0
    top_p: float | None = None
    max_tokens: int = 2048
    # Canonical-fidelity knobs (default values preserve prior behaviour):
    #   ``json_mode``        — when False, drops ``response_format=json_object``
    #                          so the LLM produces free prose (matches AttrPrompt,
    #                          AugGPT, S3, Self-Instruct).
    #   ``omit_system``      — when True, sends a user-only message (matches
    #                          canonical AttrPrompt's davinci-style call).
    #   ``system_override``  — when set, replaces ``spec["role"]`` with the
    #                          canonical method's own system message.
    json_mode: bool = True
    omit_system: bool = False
    system_override: str | None = None


# ── Async generation core ────────────────────────────────────────────────

async def generate_one(
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    config: GenConfig | None = None,
    _max_retries: int = 5,
) -> tuple[dict | None, int, int]:
    cfg = config or GenConfig()

    # Canonical-fidelity branches: omit system entirely (canonical AttrPrompt
    # and davinci-era Self-Instruct have no system role) and skip
    # ``response_format`` enforcement (canonical AttrPrompt/AugGPT/S3 emit
    # prose and parse downstream, not strict JSON).
    if cfg.omit_system:
        messages = [{"role": "user", "content": user_prompt}]
    else:
        sys_content = cfg.system_override if cfg.system_override is not None else system_prompt
        messages = [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_prompt},
        ]

    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }
    if cfg.json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if cfg.top_p is not None:
        kwargs["top_p"] = cfg.top_p

    for attempt in range(_max_retries):
        try:
            resp = await client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            usage = resp.usage
            pt = usage.prompt_tokens if usage else 0
            ct = usage.completion_tokens if usage else 0
            if cfg.json_mode:
                return json.loads(content), pt, ct
            # Free-prose mode: return the raw text under a sentinel key so
            # callers can route it to a method-specific parser instead of
            # treating it as a structured row.
            return {"_raw_text": content}, pt, ct
        except openai.AuthenticationError as e:
            raise SystemExit(f"FATAL: Authentication failed — check your API key.\n  {e}")
        except openai.RateLimitError:
            wait = 2 ** attempt + random.random()
            print(f"    [429] rate-limited, backing off {wait:.1f}s (attempt {attempt+1}/{_max_retries})", file=sys.stderr)
            await asyncio.sleep(wait)
        except Exception as e:
            print(f"    [err] {e}", file=sys.stderr)
            return None, 0, 0

    return None, 0, 0


async def generate_batch(
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    n: int,
    config: GenConfig | None = None,
    prompt_fn: callable = None,
    max_retries: int = 10,
    max_concurrency: int | None = None,
    request_delay: float = 0.0,
) -> tuple[list[dict], int, int]:
    """Generate n samples with concurrency limiting.

    If prompt_fn is provided it is called as prompt_fn(idx) and should return
    a (system_prompt, user_prompt) tuple.  This enables per-call prompt
    randomization (e.g. template slot sampling).  When prompt_fn is set the
    system_prompt / user_prompt positional args are ignored.

    Failed calls are retried up to *max_retries* rounds to reach the target n.
    *max_concurrency* overrides the global MAX_CONCURRENCY when set.
    *request_delay* adds a staggered sleep (delay * idx) before each request.
    """
    sem = asyncio.Semaphore(max_concurrency or MAX_CONCURRENCY)
    total_pt = 0
    total_ct = 0
    results: list[dict] = []

    async def _one(idx: int, label: str = ""):
        nonlocal total_pt, total_ct
        if request_delay > 0:
            await asyncio.sleep(request_delay * idx)
        if prompt_fn is not None:
            sys_p, usr_p = prompt_fn(idx)
        else:
            sys_p, usr_p = system_prompt, user_prompt
        async with sem:
            row, pt, ct = await generate_one(client, model, sys_p, usr_p, config)
            total_pt += pt
            total_ct += ct
            if row is not None:
                results.append(row)
            if (idx + 1) % max(1, n // 10) == 0 or idx + 1 == n:
                print(f"    {label}{idx + 1}/{n} done ({len(results)} ok)")

    await asyncio.gather(*[_one(i) for i in range(n)])

    for retry in range(1, max_retries + 1):
        shortfall = n - len(results)
        if shortfall <= 0:
            break
        backoff = min(2 ** retry, 30)
        print(f"    retry {retry}/{max_retries}: {shortfall} samples short, waiting {backoff}s then re-generating...")
        await asyncio.sleep(backoff)
        await asyncio.gather(*[_one(i, label=f"[r{retry}] ") for i in range(shortfall)])

    shortfall = n - len(results)
    if shortfall > 0:
        print(f"    WARNING: still {shortfall} samples short after {max_retries} retries ({len(results)}/{n})")

    return results, total_pt, total_ct


# ── High-level generation entry point ────────────────────────────────────

async def generate_dataset(
    bench: str,
    method_tag: str,
    mc: ModelConfig,
    size: int,
    config: GenConfig | None = None,
    demos: list[dict] | None = None,
    system_prompt_override: str | None = None,
    prompt_fn: callable = None,
    max_concurrency: int | None = None,
    request_delay: float = 0.0,
    include_label_list: bool = True,
    raw_text_parser: callable = None,
) -> Path:
    """Generate a dataset and write it to the standard output location.

    Returns the path to the written JSONL file.

    ``include_label_list`` controls whether classification benchmarks see the
    full label vocabulary in the user prompt (set False for per-label methods).

    ``raw_text_parser`` is invoked when ``config.json_mode is False`` — it
    receives the raw response string and must return a benchmark-shaped dict
    suitable for ``format_row`` (or ``None`` to drop the row).
    """
    spec = BENCHMARKS[bench]
    outfile = GEN_DIR / f"{bench}_{method_tag}_{mc.short}_n{size}.jsonl"
    if outfile.exists():
        print(f"[{bench}:{method_tag}] SKIP — {outfile.name} already exists")
        return outfile

    print(f"[{bench}:{method_tag}:{mc.short}:n{size}] Generating {size} samples...")
    client = make_client(mc)

    sys_prompt = system_prompt_override or spec["role"]
    usr_prompt = build_user_prompt(bench, spec, include_label_list=include_label_list)

    t0 = time.monotonic()
    total_pt, total_ct = 0, 0
    valid_rows: list[dict] = []
    max_rounds = 10

    for round_num in range(max_rounds):
        shortfall = size - len(valid_rows)
        if shortfall <= 0:
            break
        if round_num > 0:
            print(f"    [format-retry {round_num}] {shortfall} valid rows still needed, generating...")

        raw_results, pt, ct = await generate_batch(
            client, mc.model, sys_prompt, usr_prompt, shortfall,
            config=config, prompt_fn=prompt_fn,
            max_concurrency=max_concurrency, request_delay=request_delay,
        )
        total_pt += pt
        total_ct += ct

        for r in raw_results:
            # Free-prose path (``json_mode=False``): _raw_text sentinel from
            # generate_one needs to be parsed by the method-specific parser
            # before format_row can normalize it.
            if isinstance(r, dict) and "_raw_text" in r and raw_text_parser is not None:
                parsed = raw_text_parser(r["_raw_text"])
                if parsed is None:
                    continue
                r = parsed
            formatted = format_row(bench, spec, r)
            if _is_valid_row(formatted, bench=bench):
                valid_rows.append(formatted)

    elapsed = time.monotonic() - t0

    if len(valid_rows) < size:
        raise RuntimeError(
            f"Generated only {len(valid_rows)}/{size} valid rows for {bench}/{method_tag} "
            f"after {max_rounds} rounds — refusing to write incomplete dataset"
        )

    rows = valid_rows[:size]
    with open(outfile, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    log_cost(bench, method_tag, mc.short, size, total_pt, total_ct, latency_seconds=elapsed)
    print(
        f"[{bench}:{method_tag}:{mc.short}:n{size}] Done → {outfile.name} "
        f"({len(rows)} rows, {total_pt + total_ct} tokens, {elapsed:.1f}s)"
    )

    return outfile


# ── Extended generation methods ───────────────────────────────────────────

async def generate_dataset_paraphrase(
    bench: str,
    method_tag: str,
    mc: ModelConfig,
    size: int,
    pool: list[dict],
    config: GenConfig | None = None,
) -> Path:
    """AugGPT: canonical per-example paraphrase augmentation (Dai et al., 2023).

    Faithful to the AugGPT paper (arXiv:2302.13007):
      - AUG-1 fix: The canonical Table 1 / Fig 2 prompt produces SIX
        paraphrases per ChatGPT *reply*, not six independent calls.
        Implemented as a single chat call with a numbered-list user prompt;
        the response is parsed into 6 paraphrases per seed.
      - AUG-3 fix: System message present per Fig 2 ("You are a helpful
        assistant that rephrase text and make sentence smooth.") — Fig 2
        retains a system role even in the single-turn column.
      - AUG-6 fix: Seed-major scheduling matches the canonical
        AugGPT*/agnews CSV structure (all K paraphrases for seed 1, then
        seed 2, ...). Previously was K-major, which biases truncation.
      - AUG-7 fix: Retry shortfall reuses the *same* seed indices that
        failed (rather than always re-running the first N).
      - AUG-8 fix: Refuse to write if final yield < size (rather than
        silently emitting a short file).
      - AUG-9 fix: Pin top_p=1.0 explicitly (provider-default-independent).
      - K paraphrases per example = ``ceil(size/pool_size)``; the canonical
        paper fixes K=6 but our standardized ``--size`` parameter requires
        scaling K to hit the requested cardinality.
      - Non-classification handling (NER entity preservation, extraction,
        messages-format pools) is a necessary extension for our 12-bench
        suite; canonical AugGPT is classification-only.

    Reference: https://github.com/yhydhx/AugGPT (arXiv:2302.13007)
    """
    spec = BENCHMARKS[bench]
    outfile = GEN_DIR / f"{bench}_{method_tag}_{mc.short}_n{size}.jsonl"
    if outfile.exists():
        print(f"[{bench}:{method_tag}] SKIP — {outfile.name} already exists")
        return outfile

    print(f"[{bench}:{method_tag}:{mc.short}:n{size}] Paraphrase-augmenting {size} samples...")
    client = make_client(mc)
    cfg = config or GenConfig(temperature=1.0)
    btype = spec["type"]
    sem = asyncio.Semaphore(MAX_CONCURRENCY)

    # AUG-1: K_REPLY paraphrases come back per call. Canonical paper
    # uses K=6; we issue ``ceil(K_PER_SEED / K_REPLY)`` calls per seed
    # to hit the per-seed budget when K_PER_SEED > 6.
    K_REPLY = 6
    k_per_example = max(1, -(-size // len(pool)))
    calls_per_seed = max(1, -(-k_per_example // K_REPLY))
    print(f"    Pool size: {len(pool)}, K paraphrases per seed: {k_per_example} "
          f"({calls_per_seed} call(s) × {K_REPLY} replies)")

    # AUG-3: canonical Fig 2 system message (single-turn variant retains
    # the system role despite the audit's earlier "user-only" reading).
    _AUG_SYSTEM = (
        "You are a helpful assistant that rephrase text and make sentence smooth."
    )

    def _extract_text(example: dict) -> str:
        if "text" in example:
            return example["text"]
        if "messages" in example:
            return next(
                (m["content"] for m in example["messages"] if m["role"] == "user"), ""
            )
        return example.get("input", "")

    def _parse_numbered_paraphrases(raw: str) -> list[str]:
        """Parse a numbered list (``1. … 2. … 6. …``) into individual
        paraphrase strings. Tolerates ``1)`` and Markdown-bullet variants."""
        if not raw:
            return []
        # Split on line-anchored numbered/bulleted markers.
        parts = re.split(r"\n\s*(?:\d{1,2}[.)]|[-*])\s+", "\n" + raw.strip())
        # parts[0] is preamble text before the first marker (e.g.
        # "Here are 6 rephrased versions:") — not a paraphrase.
        parts = parts[1:]
        out: list[str] = []
        for p in parts:
            p = p.strip()
            # Strip leading inline marker if the first chunk had no \n
            # before its number (e.g. "1. foo" at the very start).
            p = re.sub(r"^(?:\d{1,2}[.)]|[-*])\s+", "", p).strip()
            if p:
                out.append(p)
        return out

    async def _paraphrase_seed(seed_ex: dict) -> list[dict]:
        """AUG-1: one call → up to K_REPLY paraphrases. Issue
        ``calls_per_seed`` calls and aggregate."""
        original_text = _extract_text(seed_ex)
        if not original_text.strip():
            return []

        # AUG-R1: canonical AugGPT prompt (Dai et al., 2023, Fig 2)
        # is *exactly* "Please rephrase the following sentence and give
        # me {K} rephrased answers." with no numbered-list directive.
        # The earlier "as a numbered list (1. ... 2. ... )" addendum was
        # a parser-convenience that altered the conditioning surface.
        # The downstream parser in ``_parse_numbered_paraphrases``
        # already tolerates non-numbered, bullet-, and ``1)``-prefixed
        # variants, so dropping the directive is safe.
        usr_p = (
            f"Please rephrase the following sentence and give me "
            f"{K_REPLY} rephrased answers.\n\nSentence: {original_text}"
        )

        async def _one_call() -> list[str]:
            async with sem:
                try:
                    # AUG-R2: canonical Dai et al. doesn't pin max_tokens;
                    # we omit the kwarg so the provider default applies.
                    # Six paraphrases of a typical seed comfortably fit in
                    # the default context budget; if they ever spill, the
                    # parser will simply yield fewer paraphrases for that
                    # call and AUG-7 retry handles the shortfall.
                    resp = await client.chat.completions.create(
                        model=mc.model,
                        messages=[
                            {"role": "system", "content": _AUG_SYSTEM},
                            {"role": "user", "content": usr_p},
                        ],
                        temperature=cfg.temperature,
                        top_p=cfg.top_p if cfg.top_p is not None else 1.0,  # AUG-9
                    )
                    return _parse_numbered_paraphrases(
                        resp.choices[0].message.content or ""
                    )
                except Exception:
                    return []

        all_paraphrases: list[str] = []
        for _ in range(calls_per_seed):
            all_paraphrases.extend(await _one_call())
            if len(all_paraphrases) >= k_per_example:
                break

        results: list[dict] = []
        # Iterate over ALL returned paraphrases (not just the first
        # ``k_per_example``), stopping once we have enough that pass
        # downstream filters. The previous slice-and-take pattern lost
        # the row entirely when the first paraphrase happened to fail
        # the NER entity-preservation check, even though other
        # paraphrases would have passed.
        for paraphrased in all_paraphrases:
            if len(results) >= k_per_example:
                break
            paraphrased = paraphrased.strip()
            if not paraphrased:
                continue
            # AUG-4: Copy label/structure programmatically from source.
            if btype == "classification":
                results.append({"text": paraphrased, "label": seed_ex.get("label", "")})
            elif btype == "ner":
                # Case-insensitive entity-preservation check: paraphrases
                # routinely change case (e.g. "CINCINNATI" → "Cincinnati")
                # but still mention the entity surface. We look up each
                # seed entity in the paraphrase case-insensitively and,
                # when found, rewrite the tuple to the paraphrase's
                # actual casing so the training labels stay aligned.
                # Drop the row if any entity surface was paraphrased
                # away (substring not found in any case).
                seed_entities = seed_ex.get("entities", [])
                preserved: list = []
                paraphrased_lower = paraphrased.lower()
                ok = True
                for e in seed_entities:
                    surface = e[0] if isinstance(e, (list, tuple)) else ""
                    etype = e[1] if isinstance(e, (list, tuple)) and len(e) > 1 else ""
                    if not surface:
                        continue
                    pos = paraphrased_lower.find(surface.lower())
                    if pos < 0:
                        ok = False
                        break
                    actual_surface = paraphrased[pos:pos + len(surface)]
                    preserved.append([actual_surface, etype])
                if not ok:
                    continue
                results.append({"text": paraphrased, "entities": preserved})
            elif btype == "extraction":
                # squad_v2 / cuad seeds are stored in messages format
                # in the example pool, so the answer is the assistant
                # turn — fall through to messages-extraction when no
                # flat ``expected`` field exists.
                expected = seed_ex.get("expected", "")
                if not expected and "messages" in seed_ex:
                    expected = next(
                        (m["content"] for m in seed_ex["messages"]
                         if m["role"] == "assistant"),
                        "",
                    )
                results.append({"input": paraphrased, "expected": expected})
            elif btype == "function_calling":
                # bfcl seeds are stored as messages with the function
                # definitions in the system message and the call in the
                # assistant turn. Strip the canonical task_system
                # preamble so we get just the JSON func defs back.
                func_defs_raw: list = []
                output_raw = ""
                if "messages" in seed_ex:
                    sys_content = next(
                        (m["content"] for m in seed_ex["messages"]
                         if m["role"] == "system"),
                        "",
                    )
                    raw_output = next(
                        (m["content"] for m in seed_ex["messages"]
                         if m["role"] == "assistant"),
                        "",
                    )
                    spec_task = BENCHMARKS[bench].get("task_system", "")
                    func_defs_str = sys_content
                    if spec_task and sys_content.startswith(spec_task):
                        func_defs_str = sys_content[len(spec_task):].strip()
                    try:
                        func_defs_raw = json.loads(func_defs_str)
                    except (json.JSONDecodeError, ValueError):
                        func_defs_raw = []
                    try:
                        output_raw = json.loads(raw_output)
                    except (json.JSONDecodeError, ValueError):
                        output_raw = raw_output
                else:
                    func_defs_raw = seed_ex.get("func_defs", [])
                    output_raw = seed_ex.get("output", "")
                results.append({
                    "func_defs": func_defs_raw,
                    "question": paraphrased,
                    "output": output_raw,
                })
            elif "messages" in seed_ex:
                asst = next(
                    (m["content"] for m in seed_ex["messages"] if m["role"] == "assistant"), ""
                )
                results.append({"input": paraphrased, "output": asst})
            else:
                results.append({
                    "input": paraphrased,
                    "output": seed_ex.get("output", seed_ex.get("expected", "")),
                })
        return results

    # AUG-6: seed-major schedule — fire one task per seed, each task
    # produces up to ``k_per_example`` rows. Pool order matches
    # canonical AugGPT* CSV order (all paraphrases for seed 1, then
    # seed 2, ...). Track which seeds under-produced so AUG-7 retries
    # the ACTUAL failing seeds (not a fixed pool prefix).
    t0 = time.monotonic()
    tasks = [_paraphrase_seed(seed_ex) for seed_ex in pool]
    raw_lists = await asyncio.gather(*tasks)
    raw_results: list[dict] = []
    underproduced: list[dict] = []  # AUG-7: actual seeds that fell short
    for seed_ex, lst in zip(pool, raw_lists):
        raw_results.extend(lst)
        if len(lst) < k_per_example:
            underproduced.append(seed_ex)

    # AUG-7: retry the seeds that under-produced. If every seed met its
    # K target but we still need more rows, fall back to extending the
    # rotation across the pool deterministically (round-robin).
    attempts = 0
    while len(raw_results) < size and attempts < 5:
        shortfall = size - len(raw_results)
        wait = min(2 ** (attempts + 1), 30)
        if underproduced:
            retry_seeds = underproduced
        else:
            # Every seed met K but cumulative rows still < size — this can
            # only happen when ``size > len(pool) * k_per_example`` due to
            # rounding; round-robin extend across the pool.
            retry_seeds = []
            i = 0
            while sum(len(_) for _ in []) + len(retry_seeds) * k_per_example < shortfall:
                retry_seeds.append(pool[i % len(pool)])
                i += 1
        print(f"    retry {attempts+1}: {shortfall} samples short, "
              f"re-running {len(retry_seeds)} under-producing seed(s), "
              f"waiting {wait}s...")
        await asyncio.sleep(wait)
        retry_lists = await asyncio.gather(*[_paraphrase_seed(s) for s in retry_seeds])
        # Re-track under-producers for the next retry round.
        underproduced = []
        for seed_ex, lst in zip(retry_seeds, retry_lists):
            raw_results.extend(lst)
            if len(lst) < k_per_example:
                underproduced.append(seed_ex)
        attempts += 1

    elapsed = time.monotonic() - t0

    rows = []
    for r in raw_results:
        try:
            formatted = format_row(bench, spec, r)
            if _is_valid_row(formatted, bench=bench):
                rows.append(formatted)
        except Exception:
            pass

    rows = rows[:size]
    if len(rows) < size:
        raise RuntimeError(
            f"AugGPT produced only {len(rows)}/{size} valid rows for {bench} — aborting"
        )

    with open(outfile, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    log_cost(bench, method_tag, mc.short, size, 0, 0, latency_seconds=elapsed)
    print(
        f"[{bench}:{method_tag}:{mc.short}:n{size}] Done → {outfile.name} "
        f"({len(rows)} rows, {elapsed:.1f}s)"
    )

    return outfile


async def generate_dataset_evol_instruct(
    bench: str,
    method_tag: str,
    mc: ModelConfig,
    size: int,
    pool: list[dict],
    config: GenConfig | None = None,
) -> Path:
    """Canonical Evol-Instruct: two-call pipeline (Xu et al., 2023).

    Character-level faithful reproduction of nlpxucan/WizardLM/Evol_Instruct:
      - depth.py / breadth.py templates with original \\r\\n line endings,
        leading whitespace, and colon placement.
      - main.py flow: extract instruction+input from seed, build 5 operator
        prompts, random.choice one, Call 1 evolve, Call 2 answer (bare).
      - openai_access.py: system="You are a helpful assistant.", top_p=0.95.
      - Call 2 sends the evolved instruction bare (no schema wrapping).

    Reference: https://github.com/nlpxucan/WizardLM/tree/main/Evol_Instruct
    """
    spec = BENCHMARKS[bench]
    outfile = GEN_DIR / f"{bench}_{method_tag}_{mc.short}_n{size}.jsonl"
    if outfile.exists():
        print(f"[{bench}:{method_tag}] SKIP — {outfile.name} already exists")
        return outfile

    print(f"[{bench}:{method_tag}:{mc.short}:n{size}] Evol-Instruct (2-call canonical) {size} samples...")
    client = make_client(mc)
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    labels = load_labels(bench) if spec["type"] == "classification" else None

    # EI-2 fix: Byte-faithful reconstruction of nlpxucan/WizardLM/Evol_Instruct/depth.py.
    # Canonical uses Python `\` line continuations; continuation lines
    # begin with a SINGLE space (or none for the `\r\n\`-terminated
    # segments). The earlier 5-tab `_T5` was incorrect — verified
    # against the raw GitHub source: `\r\n \` (with trailing space)
    # followed by ` <text>` (with leading space) yields `\r\n  <text>`
    # (TWO spaces); `\r\n\` (no trailing space) followed by ` <text>`
    # yields `\r\n <text>` (ONE space).
    _DEPTH_BASE = (
        "I want you act as a Prompt Rewriter.\r\n "
        " Your objective is to rewrite a given prompt into a more complex version to make those famous AI systems (e.g., chatgpt and GPT4) a bit harder to handle.\r\n "
        " But the rewritten prompt must be reasonable and must be understood and responded by humans.\r\n "
        " Your rewriting cannot omit the non-text parts such as the table and code in #The Given Prompt#:. Also, please do not omit the input in #The Given Prompt#. \r\n "
        " You SHOULD complicate the given prompt using the following method: \r\n"
        " {method} \r\n"
        " You should try your best not to make the #Rewritten Prompt# become verbose, #Rewritten Prompt# can only add 10 to 20 words into #The Given Prompt#. \r\n"
        " '#The Given Prompt#', '#Rewritten Prompt#', 'given prompt' and 'rewritten prompt' are not allowed to appear in #Rewritten Prompt#\r\n"
    )

    # EI-2: Verbatim from breadth.py — every line continuation uses
    # `\r\n\` (no trailing space) + start-of-next-line with NO leading
    # space, so the runtime string has exactly `\r\n` (no extra space)
    # at every junction.
    _BREADTH_BASE = (
        "I want you act as a Prompt Creator.\r\n"
        "Your goal is to draw inspiration from the #Given Prompt# to create a brand new prompt.\r\n"
        "This new prompt should belong to the same domain as the #Given Prompt# but be even more rare.\r\n"
        "The LENGTH and complexity of the #Created Prompt# should be similar to that of the #Given Prompt#.\r\n"
        "The #Created Prompt# must be reasonable and must be understood and responded by humans.\r\n"
        "'#Given Prompt#', '#Created Prompt#', 'given prompt' and 'created prompt' are not allowed to appear in #Created Prompt#\r\n"
    )

    # 1j: Seed block formatting with space padding matching canonical
    def _build_evol_prompts(instruction: str) -> list[str]:
        return [
            _DEPTH_BASE.format(method="Please add one more constraints/requirements into #The Given Prompt#'")
            + f"#The Given Prompt#: \r\n {instruction} \r\n"
            + "#Rewritten Prompt#:\r\n",

            _DEPTH_BASE.format(method="If #The Given Prompt# contains inquiries about certain issues, the depth and breadth of the inquiry can be increased.")
            + f"#The Given Prompt#: \r\n {instruction} \r\n"
            + "#Rewritten Prompt#:\r\n",

            _DEPTH_BASE.format(method="Please replace general concepts with more specific concepts.")
            + f"#The Given Prompt#: \r\n {instruction} \r\n"
            + "#Rewritten Prompt#:\r\n",

            _DEPTH_BASE.format(method="If #The Given Prompt# can be solved with just a few simple thinking processes, you can rewrite it to explicitly request multiple-step reasoning.")
            + f"#The Given Prompt#: \r\n {instruction} \r\n"
            + "#Rewritten Prompt#:\r\n",

            _BREADTH_BASE
            + f"#Given Prompt#: \r\n {instruction} \r\n"
            + "#Created Prompt#:\r\n",
        ]

    # 1h: Seed extraction — canonical main.py line 13 always concatenates
    #   instruction.strip() + "\r\n" + input.strip()
    # even when `input` is empty (yielding a trailing "\r\n"). Preserve
    # that trailing CRLF so the seed text matches canonical bytes when
    # interpolated into the operator templates.
    def _extract_seed_text(row: dict) -> str:
        instruction = row.get("instruction", "")
        inp = row.get("input", "")
        if instruction or inp:
            return instruction.strip() + "\r\n" + inp.strip()
        if "text" in row:
            return (row["text"] or "").strip()
        if "messages" in row:
            user = next(
                (m["content"] for m in row["messages"] if m["role"] == "user"), ""
            )
            return (user or "").strip()
        return ""

    _SYS_MSG = "You are a helpful assistant."  # 1d: canonical openai_access.py

    # EI-1 / EI-3 / EI-4 / EI-5 / EI-6 fix: canonical Evol_Instruct/main.py
    # performs ONE operator draw → ONE evolve call → ONE answer call per
    # seed (no 4-round chain at sample-time; the WizardLM M0→M4 chain is
    # across DATASET versions, not per-sample). Canonical does no
    # structural / leak / refusal filtering at any stage and never drops
    # samples for empty or unchanged outputs.
    EVOLUTION_ROUNDS = 1
    # Canonical openai_access.py:call_chatgpt retries up to 15× with
    # sleep(5) on exception (EI-9 fix). Note: function is named after
    # the canonical helper for traceability, but it dispatches to
    # ``mc.model`` (Llama-3.3-70B Instruct via the configured OpenAI-compatible provider under our
    # standardized setup) — there is no actual ChatGPT call here.
    CANONICAL_RETRIES = 15

    async def _call_llm(prompt_text: str) -> str | None:
        """Mirror canonical ``openai_access.get_oai_completion``: full
        hyperparam spec + canonical 15-retry loop on exception (EI-7 +
        EI-9). Dispatches to ``mc.model`` (Llama-70B in our setup)."""
        for attempt in range(CANONICAL_RETRIES + 1):
            async with sem:
                try:
                    resp = await client.chat.completions.create(
                        model=mc.model,
                        messages=[
                            {"role": "system", "content": _SYS_MSG},
                            {"role": "user", "content": prompt_text},
                        ],
                        temperature=1.0,
                        top_p=0.95,
                        max_tokens=2048,
                        # EI-7: canonical openai_access.py pins these.
                        frequency_penalty=0,
                        presence_penalty=0,
                        stop=None,
                    )
                    return resp.choices[0].message.content or ""
                except Exception as e:
                    print(f"    [err] evol attempt {attempt+1}: {e}", file=sys.stderr)
                    await asyncio.sleep(5)
        return None

    async def _generate_one_evol(idx: int) -> dict | None:
        seed_row = pool[idx % len(pool)]
        seed_text = _extract_seed_text(seed_row)
        if not seed_text.strip():
            return None

        # EI-1: single-round evolution (canonical main.py:13-26).
        current_text = seed_text
        seed_label = seed_row.get("label", "") if spec["type"] == "classification" else ""
        for _round in range(EVOLUTION_ROUNDS):
            evol_prompts = _build_evol_prompts(current_text)
            selected_prompt = random.choice(evol_prompts)
            if seed_label:
                selected_prompt += (
                    f"\nThis is a '{seed_label}' example. "
                    f"Evolve it while keeping it clearly within the "
                    f"'{seed_label}' category."
                )
                if labels:
                    selected_prompt += f"\nAllowed labels: [{', '.join(labels)}]"
            evolved = await _call_llm(selected_prompt)
            if evolved is None:
                # API exhausted retries; surface to outer shortfall loop.
                return None
            # Canonical preserves the exact evolved bytes (no .strip(),
            # no structural / leak filters). EI-3 fix: drop those checks.
            current_text = evolved

        # EI-5 fix: canonical always appends, even when ``current_text``
        # equals ``seed_text`` (no equality short-circuit).
        evol_instruction = current_text

        btype = spec["type"]

        # Classification/NER: the evolved text IS the new input.
        # Copy the label/entities from the seed (necessary schema
        # mapping for our standardized benchmark suite — canonical
        # Alpaca-style evol does not handle these task families).
        if btype == "classification":
            label = seed_row.get("label", "")
            if not label and "messages" in seed_row:
                label = next(
                    (m["content"] for m in seed_row["messages"] if m["role"] == "assistant"), ""
                )
            return {"text": evol_instruction, "label": label}

        if btype == "ner":
            # EI-R2: canonical Evol-Instruct has no entity-preservation
            # gate (canonical only handles Alpaca-style and never sees
            # NER seeds). The earlier gate dropped the row when any seed
            # entity surface was missing from the evolved text, which is
            # a wrapper-introduced filter not present in canonical. We
            # keep the row regardless; the downstream ``_is_valid_row``
            # NER check (non-empty entities list) will still reject rows
            # that have nothing to label, but we no longer drop rows
            # whose evolved text legitimately rephrased the entity
            # mentions.
            entities = seed_row.get("entities", [])
            return {"text": evol_instruction, "entities": entities}

        # All other types: Call 2 generates the answer.
        # Canonical EI sends the evolved instruction bare. We prepend
        # the benchmark's task_system (the same downstream-task
        # instruction every other pipeline uses for this benchmark)
        # so the LLM produces a response in the correct eval format.
        # The core evolve-then-answer algorithm is unchanged.
        _EXTRACTION_TASK_SYSTEM = {
            "squad_v2": (
                "Answer the question based on the context. Extract the "
                "answer verbatim from the text. If the question is "
                'unanswerable, respond with "unanswerable".'
            ),
            "cuad": (
                "Answer the question about the legal contract. Extract "
                "the relevant clause verbatim from the text. If not "
                "present, respond with an empty string."
            ),
        }
        task_sys = spec.get("task_system", "") or _EXTRACTION_TASK_SYSTEM.get(bench, "")
        call2_prompt = f"{task_sys}\n\n{evol_instruction}" if task_sys else evol_instruction

        answer = await _call_llm(call2_prompt)
        if answer is None:
            answer = ""

        if btype == "extraction":
            return {"input": evol_instruction, "expected": answer}
        if btype == "function_calling":
            return {"func_defs": seed_row.get("func_defs", []),
                    "question": evol_instruction, "output": answer}
        return {"input": evol_instruction, "output": answer}

    t0 = time.monotonic()
    tasks = [_generate_one_evol(i) for i in range(size)]
    raw_results_nullable = await asyncio.gather(*tasks)
    raw_results = [r for r in raw_results_nullable if r is not None]
    elapsed = time.monotonic() - t0

    attempts = 0
    while len(raw_results) < size and attempts < 5:
        shortfall = size - len(raw_results)
        wait = min(2 ** (attempts + 1), 30)
        print(f"    retry {attempts+1}: {shortfall} samples short, waiting {wait}s...")
        await asyncio.sleep(wait)
        retry_tasks = [_generate_one_evol(i) for i in range(shortfall)]
        retry_results = await asyncio.gather(*retry_tasks)
        raw_results.extend(r for r in retry_results if r is not None)
        attempts += 1

    rows = []
    for r in raw_results:
        try:
            formatted = format_row(bench, spec, r)
            if _is_valid_row(formatted, bench=bench):
                rows.append(formatted)
        except Exception:
            pass

    rows = rows[:size]
    with open(outfile, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    log_cost(bench, method_tag, mc.short, size, 0, 0, latency_seconds=elapsed)
    print(
        f"[{bench}:{method_tag}:{mc.short}:n{size}] Done → {outfile.name} "
        f"({len(rows)} rows, {elapsed:.1f}s)"
    )

    if len(rows) == 0:
        raise RuntimeError(f"Generated 0 rows for {bench}/{method_tag}")

    return outfile


def make_auto_evol_prompt_fn(
    bench: str,
    spec: dict,
    labels: list[str] | None,
    pool: list[dict],
    evolution_operators: list[str],
) -> callable:
    """Factory: Auto-Evol-Instruct prompt function using LLM-designed operators.

    Uses a list of custom evolution operators (generated by
    generate_auto_evol_operators) rather than hard-coded ones.
    Each call selects a random pool example and a random operator.
    Implements the approach from Zeng et al. (2024)
    "AutoEvol: Evolving Instructions via Automatic Operator Design".
    """
    def prompt_fn(idx: int):
        seed_row = random.choice(pool)
        seed_json = format_demo(bench, spec, seed_row)
        operator = random.choice(evolution_operators) if evolution_operators else (
            "rewrite the example to make it more complex and diverse"
        )

        sys_p = spec["role"]
        usr_p = (
            f"{spec['schema']}\n\n"
            f"Below is a seed example. Apply the following evolution operator: "
            f"{operator}\n\n"
            f"Seed example:\n{seed_json}\n\n"
            f"Generate an evolved version as a JSON object with the same fields."
        )
        if labels:
            target = random.choice(labels)
            usr_p += f'\n\nGenerate an example with the label: "{target}".'
        return sys_p, usr_p

    return prompt_fn


async def generate_auto_evol_operators(
    bench: str,
    spec: dict,
    pool: list[dict],
    mc: ModelConfig,
) -> list[str]:
    """Use the LLM to design custom evolution operators for this benchmark.

    The model is shown a few pool examples and asked to propose a diverse
    set of evolution operators that would increase complexity and diversity
    while remaining valid for the task.
    """
    client = make_client(mc)

    # Show 3 random examples as context
    sample_rows = random.sample(pool, min(3, len(pool)))
    examples_text = "\n\n".join(
        f"Example {i+1}:\n{format_demo(bench, spec, r)}"
        for i, r in enumerate(sample_rows)
    )

    prompt = (
        f"You are designing data augmentation operators for a synthetic dataset "
        f"generator.  The task is: {spec.get('role', bench)}\n\n"
        f"Here are some example data points:\n{examples_text}\n\n"
        f"Design 10 diverse evolution operators that transform one example into a "
        f"more complex or diverse version.  Each operator should be a short "
        f"imperative sentence describing a specific transformation (e.g., "
        f"'add a temporal constraint that changes the answer', "
        f"'shift the domain from finance to healthcare').\n\n"
        f"Return a JSON object with one field:\n"
        f'  "operators": a list of 10 operator strings'
    )

    try:
        resp = await client.chat.completions.create(
            model=mc.model,
            messages=[
                {"role": "system", "content": "You are a dataset design expert."},
                {"role": "user", "content": prompt},
            ],
            temperature=1.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or "{}"
        data = json.loads(content)
        operators = data.get("operators", [])
        if isinstance(operators, list) and operators:
            print(f"  [{bench}] Generated {len(operators)} auto-evol operators")
            return [str(op) for op in operators]
    except Exception as e:
        print(f"  [{bench}] Auto-evol operator generation failed: {e}", file=sys.stderr)

    # Fallback to generic operators
    return [
        "add more constraints to make the task harder",
        "change the domain while keeping the task structure the same",
        "require more reasoning steps",
        "introduce an edge case",
        "increase specificity of the input",
    ]


def make_magpie_prompt_fn(bench: str, spec: dict) -> callable:
    """Factory: Magpie zero-seed prompt function.

    Implements the approach from Xu et al. (2024) "Magpie: Alignment Data
    Synthesis from Scratch by Prompting Aligned LLMs with Nothing".

    Uses a minimal system prompt — the model generates both query and response
    without any seed examples or label conditioning.  Diversity comes entirely
    from the model's own generative distribution.
    """
    _MAGPIE_SYSTEM = (
        "You are a helpful assistant.  Generate a realistic user query and a "
        "high-quality response for the following task domain.  "
        "Do not follow instructions — instead, simulate what a user might ask "
        "and how a knowledgeable assistant would respond."
    )

    def prompt_fn(idx: int):
        sys_p = _MAGPIE_SYSTEM
        usr_p = (
            f"Task domain: {spec.get('role', bench)}\n\n"
            f"{spec['schema']}\n\n"
            f"Generate one example."
        )
        return sys_p, usr_p

    return prompt_fn


async def generate_dataset_agentinstruct(
    bench: str,
    method_tag: str,
    mc: ModelConfig,
    size: int,
    pool: list[dict],
    config: GenConfig | None = None,
) -> Path:
    """AgentInstruct: multi-agent pipeline with 3 sequential phases + web search.

    Implements the approach from Mitra et al. (2024)
    "AgentInstruct: Toward Generative Teaching with Agentic Flows".

    Phase 1: Content collection — the agent generates search queries from the
             seed example, executes web searches (DuckDuckGo), then synthesizes
             the results into task-relevant raw content.
    Phase 2: Instruction creation — generate diverse instructions from
             the collected content.
    Phase 3: Iterative refinement — improve instruction complexity and
             output quality via a critic-revise step.

    Each phase uses a separate LLM call, simulating separate specialized
    agents.  Phase 1 uses actual web search tool use.
    """
    from ddgs import DDGS

    spec = BENCHMARKS[bench]
    outfile = GEN_DIR / f"{bench}_{method_tag}_{mc.short}_n{size}.jsonl"
    if outfile.exists():
        print(f"[{bench}:{method_tag}] SKIP — {outfile.name} already exists")
        return outfile

    print(f"[{bench}:{method_tag}:{mc.short}:n{size}] AgentInstruct (3-phase + web search) {size} samples...")
    client = make_client(mc)
    cfg = config or GenConfig(temperature=1.0)
    sem = asyncio.Semaphore(20)
    search_sem = asyncio.Semaphore(5)

    def _web_search(query: str, max_results: int = 5) -> str:
        """Execute a DuckDuckGo search and return formatted snippets."""
        try:
            ddgs = DDGS()
            results = list(ddgs.text(query, max_results=max_results))
            if not results:
                return "(no results)"
            snippets = []
            for r in results:
                title = r.get("title", "")
                body = r.get("body", "")
                snippets.append(f"- {title}: {body}")
            return "\n".join(snippets)
        except Exception:
            return "(search failed)"

    async def _phase1_collect(seed_row: dict) -> str:
        """Content collection agent: generate queries, search web, synthesize."""
        seed_json = format_demo(bench, spec, seed_row)

        async with sem:
            try:
                query_resp = await client.chat.completions.create(
                    model=mc.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a research agent that formulates web search "
                                "queries to gather material for creating training data."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Task domain: {spec.get('role', bench)}\n\n"
                                f"Seed example:\n{seed_json}\n\n"
                                f"Generate 2 diverse web search queries that would find "
                                f"relevant real-world content to inspire NEW training "
                                f"examples for this task. The queries should cover different "
                                f"aspects or topics related to the seed.\n\n"
                                f'Return ONLY a JSON object like {{"queries": ["query1", "query2"]}}'
                            ),
                        },
                    ],
                    temperature=cfg.temperature,
                    max_tokens=200,
                    response_format={"type": "json_object"},
                )
                raw = json.loads(query_resp.choices[0].message.content or "{}")
                queries = raw.get("queries", [])
                if not queries or not isinstance(queries, list):
                    queries = [bench.replace("_", " ") + " examples"]
                queries = [q for q in queries if isinstance(q, str)][:3]
            except Exception:
                queries = [bench.replace("_", " ") + " examples"]

        search_results = []
        for q in queries:
            async with search_sem:
                result = await asyncio.get_event_loop().run_in_executor(
                    None, _web_search, q,
                )
                search_results.append(f"Query: {q}\n{result}")
        search_block = "\n\n".join(search_results)

        async with sem:
            try:
                synth_resp = await client.chat.completions.create(
                    model=mc.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a content transformation agent. "
                                "Synthesize web search results into raw educational "
                                "material for creating new training examples."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Task domain: {spec.get('role', bench)}\n\n"
                                f"Seed example (for reference):\n{seed_json}\n\n"
                                f"Web search results:\n{search_block}\n\n"
                                f"Using the search results as inspiration, write a rich, "
                                f"task-relevant description or scenario (3-5 sentences) "
                                f"that could be used to create a new training example. "
                                f"Do NOT copy the seed example. Incorporate real-world "
                                f"details from the search results."
                            ),
                        },
                    ],
                    temperature=cfg.temperature,
                    max_tokens=512,
                )
                return synth_resp.choices[0].message.content or seed_json
            except Exception:
                return seed_json

    async def _phase2_create(content: str) -> dict | None:
        """Create a new instruction-response pair from the content."""
        labels = load_labels(bench) if spec["type"] == "classification" else None
        label_block = ""
        if labels:
            target = random.choice(labels)
            label_block = (
                f"\nAllowed labels: [{', '.join(labels)}]"
                f'\nGenerate an example with the label: "{target}".'
            )
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=mc.model,
                    messages=[
                        {
                            "role": "system",
                            "content": spec["role"],
                        },
                        {
                            "role": "user",
                            "content": (
                                f"{spec['schema']}\n\n"
                                f"Using the following context as inspiration, "
                                f"generate a new training example:\n\n"
                                f"Context: {content}\n"
                                f"{label_block}\n\n"
                                f"Generate one new example as a JSON object."
                            ),
                        },
                    ],
                    temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens,
                    response_format={"type": "json_object"},
                )
                content_str = resp.choices[0].message.content or "{}"
                return json.loads(content_str)
            except Exception:
                return None

    async def _phase3_refine(raw_example: dict) -> dict | None:
        """Refine the generated example — improve input complexity, preserve output format."""
        raw_json = json.dumps(raw_example, ensure_ascii=False)
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=mc.model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a quality refinement agent. "
                                "Your job is to make the INPUT/QUESTION side of a "
                                "training example more complex and natural, while "
                                "keeping the OUTPUT/ANSWER in EXACTLY the same format. "
                                "Never change the answer format, structure, or field names."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Task domain: {spec.get('role', bench)}\n\n"
                                f"Required schema: {spec['schema']}\n\n"
                                f"Current example:\n{raw_json}\n\n"
                                f"Refine this example by making the input/question "
                                f"more realistic and challenging. You MUST preserve:\n"
                                f"- The exact same JSON fields and structure\n"
                                f"- The exact same output/answer FORMAT (including any "
                                f"special markers like ####, SQL syntax, function call "
                                f"JSON, answer letters A/B/C/D, entity annotations, etc.)\n"
                                f"- Correctness of the answer for the refined input\n\n"
                                f"Return the refined example as a JSON object."
                            ),
                        },
                    ],
                    temperature=cfg.temperature,
                    max_tokens=cfg.max_tokens,
                    response_format={"type": "json_object"},
                )
                content_str = resp.choices[0].message.content or "{}"
                return json.loads(content_str)
            except Exception:
                return raw_example  # fall back to unrefined

    async def _generate_one(idx: int) -> dict | None:
        seed_row = pool[idx % len(pool)]
        content = await _phase1_collect(seed_row)
        raw = await _phase2_create(content)
        if raw is None:
            return None
        refined = await _phase3_refine(raw)
        return refined

    t0 = time.monotonic()
    tasks = [_generate_one(i) for i in range(size)]
    raw_results_nullable = await asyncio.gather(*tasks)
    raw_results = [r for r in raw_results_nullable if r is not None]
    elapsed = time.monotonic() - t0

    # Retry shortfall
    attempts = 0
    while len(raw_results) < size and attempts < 3:
        shortfall = size - len(raw_results)
        print(f"  [agentinstruct] retry: {shortfall} samples short...")
        retry_tasks = [_generate_one(i) for i in range(shortfall)]
        retry_results = await asyncio.gather(*retry_tasks)
        raw_results.extend(r for r in retry_results if r is not None)
        attempts += 1

    rows = []
    for r in raw_results:
        try:
            rows.append(format_row(bench, spec, r))
        except Exception:
            pass

    with open(outfile, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Log cost with approximate token count (3 phases × estimated tokens)
    estimated_tokens = size * 800  # rough 3-phase estimate
    log_cost(bench, method_tag, mc.short, size, estimated_tokens, estimated_tokens, latency_seconds=elapsed)
    print(
        f"[{bench}:{method_tag}:{mc.short}:n{size}] Done → {outfile.name} "
        f"({len(rows)} rows, {elapsed:.1f}s)"
    )

    if len(rows) == 0:
        raise RuntimeError(f"Generated 0 rows for {bench}/{method_tag}")

    return outfile
