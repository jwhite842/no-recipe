"""Core metrics computation for benchmark evaluation."""

import json
import re
import string
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

# Optional: ROUGE for summarization tasks
try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False

_GSM8K_ANSWER_RE = re.compile(r"####\s*([^\n]+)")
_GSM8K_FINAL_ANSWER_RE = re.compile(r"[Tt]he final answer is\s*\$?([-+]?\d[\d,]*\.?\d*)")
_GSM8K_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")
_HELLASWAG_LABEL_RE = re.compile(r"\b([ABCD])\b", re.IGNORECASE)
_DB_ID_RE = re.compile(r"Database:\s*(\S+)")


@dataclass
class MetricResult:
    """Result of a single metric computation."""

    name: str
    value: float
    count: int = 0
    std: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "count": self.count,
            "std": self.std,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "details": self.details,
        }


def exact_match(outputs: list[str], expected: list[str]) -> MetricResult:
    """
    Compute exact match rate between outputs and expected.

    Normalizes whitespace before comparison.
    """
    if len(outputs) != len(expected):
        raise ValueError("outputs and expected must have same length")

    def normalize(s: str) -> str:
        return " ".join(s.strip().split())

    matches = [
        1 if normalize(o) == normalize(e) else 0
        for o, e in zip(outputs, expected)
    ]

    rate = sum(matches) / len(matches) if matches else 0.0

    return MetricResult(
        name="exact_match",
        value=rate,
        count=len(matches),
        details={"n_matches": sum(matches)},
    )


def _normalize_numeric_value(raw: str) -> str:
    """Normalize a numeric answer string for robust GSM8K matching."""
    value = raw.replace(",", "").strip()
    if value.endswith(".0"):
        value = value[:-2]
    try:
        numeric = float(value)
        if numeric.is_integer():
            return str(int(numeric))
        return str(numeric)
    except ValueError:
        return value


def extract_gsm8k_answer(text: str | None) -> str | None:
    """Extract final GSM8K numeric answer from model output.

    Handles both "#### NUMBER" and "The final answer is NUMBER" formats.
    """
    if not text:
        return None

    match = _GSM8K_ANSWER_RE.search(text)
    if match:
        return _normalize_numeric_value(match.group(1))

    match = _GSM8K_FINAL_ANSWER_RE.search(text)
    if match:
        return _normalize_numeric_value(match.group(1))

    matches = _GSM8K_NUMBER_RE.findall(text)
    if not matches:
        return None
    return _normalize_numeric_value(matches[-1])


def gsm8k_exact_match(outputs: list[str], expected: list[str]) -> MetricResult:
    """Exact match for GSM8K answers with numeric extraction."""
    if len(outputs) != len(expected):
        raise ValueError("outputs and expected must have same length")

    matches = []
    parse_failures_output = 0
    parse_failures_expected = 0

    for output, expected_value in zip(outputs, expected):
        pred = extract_gsm8k_answer(output)
        ref = extract_gsm8k_answer(expected_value)

        if pred is None:
            parse_failures_output += 1
        if ref is None:
            parse_failures_expected += 1

        matches.append(1 if pred is not None and pred == ref else 0)

    rate = sum(matches) / len(matches) if matches else 0.0

    return MetricResult(
        name="exact_match",
        value=rate,
        count=len(matches),
        details={
            "n_matches": sum(matches),
            "n_parse_failures_output": parse_failures_output,
            "n_parse_failures_expected": parse_failures_expected,
        },
    )


def extract_hellaswag_answer(text: str | None) -> str | None:
    """Extract a single option label from a HellaSwag prediction."""
    if not text:
        return None
    stripped = text.strip().upper()
    if stripped[:1] in {"A", "B", "C", "D"}:
        return stripped[:1]
    match = _HELLASWAG_LABEL_RE.search(stripped)
    return match.group(1).upper() if match else None


def hellaswag_exact_match(outputs: list[str], expected: list[str]) -> MetricResult:
    """Exact match for HellaSwag labels."""
    if len(outputs) != len(expected):
        raise ValueError("outputs and expected must have same length")

    matches = []
    for output, expected_value in zip(outputs, expected):
        pred = extract_hellaswag_answer(output)
        ref = extract_hellaswag_answer(expected_value)
        matches.append(1 if pred is not None and pred == ref else 0)

    rate = sum(matches) / len(matches) if matches else 0.0
    return MetricResult(
        name="exact_match",
        value=rate,
        count=len(matches),
        details={"n_matches": sum(matches)},
    )


def _extract_db_id(text: str | None) -> str | None:
    """Extract Spider db_id from prompt text."""
    if not text:
        return None
    match = _DB_ID_RE.search(text)
    return match.group(1) if match else None


def _extract_sql(text: str | None) -> str:
    """Extract SQL from a model output or reference string."""
    if not text:
        return ""
    code_block = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if code_block:
        return code_block.group(1).strip()
    lines = text.strip().splitlines()
    sql_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and (
            stripped.upper().startswith(("SELECT", "INSERT", "UPDATE", "DELETE", "WITH", "CREATE", "DROP", "ALTER"))
            or sql_lines
        ):
            sql_lines.append(stripped)
    if sql_lines:
        return " ".join(sql_lines)
    return text.strip()


def spider_exec_accuracy(
    inputs: list[str],
    outputs: list[str],
    expected: list[str],
) -> MetricResult:
    """Compute Spider execution accuracy by running SQL against the real DBs."""
    if len(inputs) != len(outputs) or len(outputs) != len(expected):
        raise ValueError("inputs, outputs, and expected must have same length")

    from .spider_db import ensure_databases, execute_sql, get_db_path

    ensure_databases()

    correct = 0
    exec_failures = 0
    missing_db = 0

    for input_text, output_text, expected_text in zip(inputs, outputs, expected):
        db_path = get_db_path(_extract_db_id(input_text))
        if db_path is None:
            missing_db += 1
            continue

        gold_result = execute_sql(db_path, _extract_sql(expected_text))
        pred_result = execute_sql(db_path, _extract_sql(output_text))
        if gold_result is not None and pred_result is not None and gold_result == pred_result:
            correct += 1
        elif gold_result is not None and pred_result is None:
            exec_failures += 1

    total = len(outputs)
    if missing_db > total * 0.5:
        raise RuntimeError(
            f"Spider exec accuracy: {missing_db}/{total} examples had no database. "
            "Run `python -m benchmark_runner.eval.spider_db` dependencies/setup first."
        )

    return MetricResult(
        name="exec_accuracy",
        value=(correct / total) if total else 0.0,
        count=total,
        details={
            "n_correct": correct,
            "exec_failures": exec_failures,
            "no_db_found": missing_db,
        },
    )


def _flatten_text(value: Any) -> str:
    """Flatten nested text/list values into a single string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(part for item in value if (part := _flatten_text(item)))
    return str(value)


def _normalize_token_f1_text(value: Any) -> str:
    """Normalize text for token-overlap F1."""
    text = _flatten_text(value).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _token_f1(prediction: Any, ground_truth: Any) -> float:
    """SQuAD-style token overlap F1."""
    pred_tokens = _normalize_token_f1_text(prediction).split()
    gold_tokens = _normalize_token_f1_text(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def cuad_f1(outputs: list[str], expected: list[Any]) -> MetricResult:
    """Compute simple CUAD-style max-over-gold token F1."""
    if len(outputs) != len(expected):
        raise ValueError("outputs and expected must have same length")

    scores: list[float] = []
    for output, gold_answers in zip(outputs, expected):
        if isinstance(gold_answers, dict) and "text" in gold_answers:
            golds = gold_answers["text"]
        elif isinstance(gold_answers, list):
            golds = gold_answers
        elif gold_answers is None:
            golds = []
        else:
            golds = [gold_answers]

        best = max((_token_f1(output, gold) for gold in golds), default=(1.0 if not output.strip() else 0.0))
        scores.append(best)

    value = float(np.mean(scores)) if scores else 0.0
    return MetricResult(
        name="f1",
        value=value,
        count=len(scores),
        std=float(np.std(scores)) if scores else None,
        details={
            "mean": value,
            "min": float(min(scores)) if scores else 0.0,
            "max": float(max(scores)) if scores else 0.0,
            "n_nonzero": sum(1 for score in scores if score > 0),
        },
    )


def json_valid_rate(outputs: list[str]) -> MetricResult:
    """Compute rate of outputs that are valid JSON."""

    def is_valid_json(s: str) -> bool:
        # Try to extract JSON from the output
        s = s.strip()

        # Try direct parse
        try:
            json.loads(s)
            return True
        except json.JSONDecodeError:
            pass

        # Try to find JSON in markdown code blocks
        json_pattern = r"```(?:json)?\s*([\s\S]*?)```"
        matches = re.findall(json_pattern, s)
        for match in matches:
            try:
                json.loads(match.strip())
                return True
            except json.JSONDecodeError:
                continue

        # Try to find JSON object/array patterns
        for pattern in [r"\{[\s\S]*\}", r"\[[\s\S]*\]"]:
            matches = re.findall(pattern, s)
            for match in matches:
                try:
                    json.loads(match)
                    return True
                except json.JSONDecodeError:
                    continue

        return False

    valid = [1 if is_valid_json(o) else 0 for o in outputs]
    rate = sum(valid) / len(valid) if valid else 0.0

    return MetricResult(
        name="json_valid_rate",
        value=rate,
        count=len(valid),
        details={"n_valid": sum(valid)},
    )


def extract_json(text: str) -> dict | list | None:
    """Extract JSON from text, handling markdown code blocks."""
    text = text.strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try markdown code blocks
    json_pattern = r"```(?:json)?\s*([\s\S]*?)```"
    matches = re.findall(json_pattern, text)
    for match in matches:
        try:
            return json.loads(match.strip())
        except json.JSONDecodeError:
            continue

    # Try to find JSON object/array
    for pattern in [r"\{[\s\S]*\}", r"\[[\s\S]*\]"]:
        matches = re.findall(pattern, text)
        for match in matches:
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue

    return None


def _canonicalize_json(value: Any) -> Any:
    """Recursively canonicalize JSON-like values for stable comparison."""
    if isinstance(value, dict):
        return {key: _canonicalize_json(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_canonicalize_json(item) for item in value]
    return value


def bfcl_exact_match(outputs: list[str], expected: list[str]) -> MetricResult:
    """Exact structural match for BFCL JSON function-call outputs."""
    if len(outputs) != len(expected):
        raise ValueError("outputs and expected must have same length")

    matches = []
    parse_failures_output = 0
    parse_failures_expected = 0

    for output, expected_value in zip(outputs, expected):
        pred = extract_json(output)
        ref = extract_json(expected_value)
        if pred is None:
            parse_failures_output += 1
        if ref is None:
            parse_failures_expected += 1
        matches.append(1 if pred is not None and ref is not None and _canonicalize_json(pred) == _canonicalize_json(ref) else 0)

    rate = sum(matches) / len(matches) if matches else 0.0
    return MetricResult(
        name="exact_match",
        value=rate,
        count=len(matches),
        details={
            "n_matches": sum(matches),
            "n_parse_failures_output": parse_failures_output,
            "n_parse_failures_expected": parse_failures_expected,
        },
    )


def contains_required_fields_rate(
    outputs: list[str],
    required_fields: list[str],
) -> MetricResult:
    """Check if outputs contain all required fields when parsed as JSON."""

    def has_fields(output: str) -> bool:
        data = extract_json(output)
        if not isinstance(data, dict):
            return False
        return all(field in data for field in required_fields)

    has = [1 if has_fields(o) else 0 for o in outputs]
    rate = sum(has) / len(has) if has else 0.0

    return MetricResult(
        name="contains_required_fields_rate",
        value=rate,
        count=len(has),
        details={"n_with_fields": sum(has), "required_fields": required_fields},
    )


def format_adherence_rate(outputs: list[str], pattern: str) -> MetricResult:
    """Check if outputs match a regex pattern."""

    regex = re.compile(pattern, re.DOTALL)
    matches = [1 if regex.search(o) else 0 for o in outputs]
    rate = sum(matches) / len(matches) if matches else 0.0

    return MetricResult(
        name="format_adherence_rate",
        value=rate,
        count=len(matches),
        details={"n_adherent": sum(matches), "pattern": pattern},
    )


def length_stats(outputs: list[str]) -> MetricResult:
    """Compute length statistics for outputs."""

    # Character lengths
    char_lengths = [len(o) for o in outputs]

    # Approximate token lengths (rough: ~4 chars per token)
    approx_tokens = [len(o) / 4 for o in outputs]

    return MetricResult(
        name="length_stats",
        value=np.mean(char_lengths) if char_lengths else 0.0,
        count=len(outputs),
        details={
            "char_mean": np.mean(char_lengths) if char_lengths else 0,
            "char_std": np.std(char_lengths) if char_lengths else 0,
            "char_min": min(char_lengths) if char_lengths else 0,
            "char_max": max(char_lengths) if char_lengths else 0,
            "approx_token_mean": np.mean(approx_tokens) if approx_tokens else 0,
        },
    )


def rouge_scores(outputs: list[str], expected: list[str]) -> dict[str, MetricResult]:
    """
    Compute ROUGE scores for summarization/generation tasks.

    Returns ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.
    Requires: pip install rouge-score
    """
    if not ROUGE_AVAILABLE:
        return {}

    if len(outputs) != len(expected):
        raise ValueError("outputs and expected must have same length")

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []

    for output, exp in zip(outputs, expected):
        scores = scorer.score(exp, output)
        rouge1_scores.append(scores['rouge1'].fmeasure)
        rouge2_scores.append(scores['rouge2'].fmeasure)
        rougeL_scores.append(scores['rougeL'].fmeasure)

    results = {}

    results['rouge1'] = MetricResult(
        name='rouge1',
        value=float(np.mean(rouge1_scores)) if rouge1_scores else 0.0,
        count=len(rouge1_scores),
        std=float(np.std(rouge1_scores)) if rouge1_scores else None,
        details={
            'mean': float(np.mean(rouge1_scores)) if rouge1_scores else 0.0,
            'min': float(min(rouge1_scores)) if rouge1_scores else 0.0,
            'max': float(max(rouge1_scores)) if rouge1_scores else 0.0,
        }
    )

    results['rouge2'] = MetricResult(
        name='rouge2',
        value=float(np.mean(rouge2_scores)) if rouge2_scores else 0.0,
        count=len(rouge2_scores),
        std=float(np.std(rouge2_scores)) if rouge2_scores else None,
        details={
            'mean': float(np.mean(rouge2_scores)) if rouge2_scores else 0.0,
            'min': float(min(rouge2_scores)) if rouge2_scores else 0.0,
            'max': float(max(rouge2_scores)) if rouge2_scores else 0.0,
        }
    )

    results['rougeL'] = MetricResult(
        name='rougeL',
        value=float(np.mean(rougeL_scores)) if rougeL_scores else 0.0,
        count=len(rougeL_scores),
        std=float(np.std(rougeL_scores)) if rougeL_scores else None,
        details={
            'mean': float(np.mean(rougeL_scores)) if rougeL_scores else 0.0,
            'min': float(min(rougeL_scores)) if rougeL_scores else 0.0,
            'max': float(max(rougeL_scores)) if rougeL_scores else 0.0,
        }
    )

    return results


def latency_stats(latencies_ms: list[float]) -> MetricResult:
    """Compute latency statistics."""

    if not latencies_ms:
        return MetricResult(name="latency_stats", value=0.0, count=0)

    latencies = np.array(latencies_ms)

    return MetricResult(
        name="latency_stats",
        value=np.mean(latencies),
        count=len(latencies),
        details={
            "mean_ms": float(np.mean(latencies)),
            "std_ms": float(np.std(latencies)),
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
            "min_ms": float(np.min(latencies)),
            "max_ms": float(np.max(latencies)),
        },
    )


def bootstrap_confidence_interval(
    values: list[float],
    n_samples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute bootstrap confidence interval for the mean."""

    if not values:
        return (0.0, 0.0)

    rng = np.random.default_rng(seed)
    arr = np.array(values)

    # Bootstrap resampling
    bootstrap_means = []
    for _ in range(n_samples):
        sample = rng.choice(arr, size=len(arr), replace=True)
        bootstrap_means.append(np.mean(sample))

    # Percentile method
    alpha = 1 - confidence
    lower = np.percentile(bootstrap_means, 100 * alpha / 2)
    upper = np.percentile(bootstrap_means, 100 * (1 - alpha / 2))

    return (float(lower), float(upper))


def wilson_score_interval(
    successes: int,
    n: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (more stable than normal approx.)."""
    if n <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > n:
        raise ValueError(f"Invalid successes={successes} for n={n}")

    z = float(stats.norm.ppf((1 + confidence) / 2))
    p = successes / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def attach_ci_to_benchmark_metric(
    metric: MetricResult,
    *,
    enable_bootstrap: bool = True,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> None:
    """Attach uncertainty intervals to the headline ``MetricResult`` from ``benchmark_metrics``.

    - Binomial metrics (details contain integer ``n_correct``): Wilson score interval on p=k/n.
    - Mean-of-scores metrics (details contain ``per_example_scores``): bootstrap CI on the mean.

    Strips ``per_example_scores`` from ``details`` after use so exports stay compact.
    Removes internal one-hot lists used only for bootstrap when present.
    """
    if not enable_bootstrap:
        return
    if metric.ci_lower is not None and metric.ci_upper is not None:
        return

    scores = metric.details.pop("per_example_scores", None)
    if isinstance(scores, list) and scores and all(isinstance(x, (int, float)) for x in scores):
        ci_lower, ci_upper = bootstrap_confidence_interval(
            [float(x) for x in scores],
            bootstrap_samples,
            seed=seed,
        )
        metric.ci_lower = ci_lower
        metric.ci_upper = ci_upper
        return

    k = metric.details.get("n_correct")
    if isinstance(k, int) and metric.count > 0 and 0 <= k <= metric.count:
        ci_lower, ci_upper = wilson_score_interval(k, metric.count)
        metric.ci_lower = ci_lower
        metric.ci_upper = ci_upper


def compute_metrics(
    inputs: list[str] | None,
    outputs: list[str],
    expected: list[Any | None],
    raw_outputs: list[str] | None = None,
    metric_name: str | None = None,
    latencies_ms: list[float] | None = None,
    required_fields: list[str] | None = None,
    format_regex: str | None = None,
    enable_bootstrap: bool = True,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> dict[str, MetricResult]:
    """
    Compute all configured metrics.

    Returns a dict mapping metric name to MetricResult.
    """
    results = {}
    if raw_outputs is None:
        raw_outputs = outputs

    expected_values = [value if value is not None else "" for value in expected]

    # Exact match (only if we have expected values)
    if metric_name == "gsm8k":
        em = gsm8k_exact_match(outputs, expected_values)
        if enable_bootstrap:
            matches = [
                1 if extract_gsm8k_answer(o) is not None and extract_gsm8k_answer(o) == extract_gsm8k_answer(e) else 0
                for o, e in zip(outputs, expected_values)
            ]
            ci_lower, ci_upper = bootstrap_confidence_interval(
                matches, bootstrap_samples, seed=seed
            )
            em.ci_lower = ci_lower
            em.ci_upper = ci_upper
        results["exact_match"] = em
    elif metric_name in {"samsum", "xsum"}:
        paired = [(o, e) for o, e in zip(outputs, expected) if e is not None]
        if paired and ROUGE_AVAILABLE:
            paired_outputs, paired_expected = zip(*paired)
            rouge_results = rouge_scores(list(paired_outputs), list(paired_expected))
            for rouge_name, rouge_result in rouge_results.items():
                if enable_bootstrap:
                    scorer = rouge_scorer.RougeScorer(
                        [rouge_name.replace("L", "Lsum") if rouge_name == "rougeL" else rouge_name],
                        use_stemmer=True,
                    )
                    rouge_vals = []
                    for o, e in paired:
                        key = "rougeLsum" if rouge_name == "rougeL" else rouge_name
                        try:
                            s = scorer.score(e, o)
                            rouge_vals.append(s[key].fmeasure if key in s else s[rouge_name].fmeasure)
                        except Exception:
                            rouge_vals.append(rouge_result.value)
                    ci_lower, ci_upper = bootstrap_confidence_interval(
                        rouge_vals, bootstrap_samples, seed=seed
                    )
                    rouge_result.ci_lower = ci_lower
                    rouge_result.ci_upper = ci_upper
                results[rouge_name] = rouge_result
    elif metric_name == "cuad":
        f1 = cuad_f1(outputs, expected)
        if enable_bootstrap:
            values = []
            for output, gold_answers in zip(outputs, expected):
                if isinstance(gold_answers, dict) and "text" in gold_answers:
                    golds = gold_answers["text"]
                elif isinstance(gold_answers, list):
                    golds = gold_answers
                elif gold_answers is None:
                    golds = []
                else:
                    golds = [gold_answers]
                values.append(
                    max(
                        (_token_f1(output, gold) for gold in golds),
                        default=(1.0 if not output.strip() else 0.0),
                    )
                )
            ci_lower, ci_upper = bootstrap_confidence_interval(values, bootstrap_samples, seed=seed)
            f1.ci_lower = ci_lower
            f1.ci_upper = ci_upper
        results["f1"] = f1
    elif metric_name == "hellaswag":
        em = hellaswag_exact_match(outputs, expected_values)
        if enable_bootstrap:
            matches = [
                1 if extract_hellaswag_answer(o) is not None and extract_hellaswag_answer(o) == extract_hellaswag_answer(e) else 0
                for o, e in zip(outputs, expected_values)
            ]
            ci_lower, ci_upper = bootstrap_confidence_interval(matches, bootstrap_samples, seed=seed)
            em.ci_lower = ci_lower
            em.ci_upper = ci_upper
        results["exact_match"] = em
    elif metric_name == "bfcl":
        em = bfcl_exact_match(outputs, expected_values)
        if enable_bootstrap:
            matches = []
            for output, expected_value in zip(outputs, expected_values):
                pred = extract_json(output)
                ref = extract_json(expected_value)
                matches.append(1 if pred is not None and ref is not None and _canonicalize_json(pred) == _canonicalize_json(ref) else 0)
            ci_lower, ci_upper = bootstrap_confidence_interval(matches, bootstrap_samples, seed=seed)
            em.ci_lower = ci_lower
            em.ci_upper = ci_upper
        results["exact_match"] = em
    elif metric_name == "spider":
        if inputs is None:
            raise ValueError("inputs are required for Spider execution accuracy")
        exec_metric = spider_exec_accuracy(inputs, outputs, expected_values)
        if enable_bootstrap:
            values = []
            from .spider_db import ensure_databases, execute_sql, get_db_path

            ensure_databases()
            for input_text, output_text, expected_text in zip(inputs, outputs, expected_values):
                db_path = get_db_path(_extract_db_id(input_text))
                if db_path is None:
                    values.append(0.0)
                    continue
                gold_result = execute_sql(db_path, _extract_sql(expected_text))
                pred_result = execute_sql(db_path, _extract_sql(output_text))
                values.append(1.0 if gold_result is not None and pred_result is not None and gold_result == pred_result else 0.0)
            ci_lower, ci_upper = bootstrap_confidence_interval(values, bootstrap_samples, seed=seed)
            exec_metric.ci_lower = ci_lower
            exec_metric.ci_upper = ci_upper
        results["exec_accuracy"] = exec_metric
    else:
        # Filter out None expected values for generic exact match
        paired = [(o, e) for o, e in zip(outputs, expected) if e is not None]

        # Exact match for generic text tasks
        if paired:
            paired_outputs, paired_expected = zip(*paired)
            em = exact_match(list(paired_outputs), list(paired_expected))
            if enable_bootstrap:
                matches = [1 if o.strip() == e.strip() else 0 for o, e in paired]
                ci_lower, ci_upper = bootstrap_confidence_interval(
                    matches, bootstrap_samples, seed=seed
                )
                em.ci_lower = ci_lower
                em.ci_upper = ci_upper
            results["exact_match"] = em

            # ROUGE scores for generative tasks (summarization, etc.)
            if ROUGE_AVAILABLE:
                rouge_results = rouge_scores(list(paired_outputs), list(paired_expected))
                for rouge_name, rouge_result in rouge_results.items():
                    if enable_bootstrap:
                        # Bootstrap CI for ROUGE
                        scorer = rouge_scorer.RougeScorer([rouge_name.replace('L', 'Lsum') if rouge_name == 'rougeL' else rouge_name], use_stemmer=True)
                        rouge_vals = []
                        for o, e in paired:
                            key = 'rougeLsum' if rouge_name == 'rougeL' else rouge_name
                            try:
                                s = scorer.score(e, o)
                                rouge_vals.append(s[key].fmeasure if key in s else s[rouge_name].fmeasure)
                            except Exception:
                                rouge_vals.append(rouge_result.value)
                        ci_lower, ci_upper = bootstrap_confidence_interval(
                            rouge_vals, bootstrap_samples, seed=seed
                        )
                        rouge_result.ci_lower = ci_lower
                        rouge_result.ci_upper = ci_upper
                    results[rouge_name] = rouge_result
    
    # JSON valid rate
    if metric_name not in {"samsum", "xsum", "cuad", "spider"}:
        jv = json_valid_rate(raw_outputs)
        if enable_bootstrap:
            valid_flags = [1 if extract_json(o) is not None else 0 for o in raw_outputs]
            ci_lower, ci_upper = bootstrap_confidence_interval(
                valid_flags, bootstrap_samples, seed=seed
            )
            jv.ci_lower = ci_lower
            jv.ci_upper = ci_upper
        results["json_valid_rate"] = jv

    # Contains required fields
    if required_fields:
        crf = contains_required_fields_rate(raw_outputs, required_fields)
        results["contains_required_fields_rate"] = crf

    # Format adherence
    if format_regex:
        fa = format_adherence_rate(raw_outputs, format_regex)
        results["format_adherence_rate"] = fa

    # Length stats
    results["length_stats"] = length_stats(outputs)

    # Latency stats
    if latencies_ms:
        results["latency_stats"] = latency_stats(latencies_ms)

    return results


def compute_overall_score(
    metrics: dict[str, MetricResult],
    weights: dict[str, float] | None = None,
    task_type: str = "generic",
    eval_profile: str | None = None,
) -> float:
    """
    Compute weighted overall score from metrics.
    Uses benchmark-specific headline metrics when an eval profile is known.
    """
    metric_name = eval_profile
    has_rouge = any(k in metrics for k in ["rouge1", "rouge2", "rougeL", "rouge_l"])

    if metric_name == "gsm8k":
        default_weights = {"exact_match": 1.0}
    elif metric_name in {"samsum", "xsum"}:
        default_weights = {
            "rougeL": 0.5,
            "rouge1": 0.3,
            "rouge2": 0.2,
        }
    elif metric_name == "cuad":
        default_weights = {"f1": 1.0}
    elif metric_name == "spider":
        default_weights = {"exec_accuracy": 1.0}
    elif metric_name == "hellaswag":
        default_weights = {"exact_match": 1.0}
    elif metric_name == "bfcl":
        default_weights = {"exact_match": 1.0}
    elif has_rouge:
        default_weights = {
            "rougeL": 0.35,
            "rouge_l": 0.35,
            "rouge1": 0.25,
            "rouge2": 0.15,
            "json_valid_rate": 0.15,
            "exact_match": 0.10,
        }
    else:
        default_weights = {
            "exact_match": 0.5,
            "json_valid_rate": 0.2,
            "contains_required_fields_rate": 0.2,
            "format_adherence_rate": 0.1,
        }

    weights = weights or default_weights

    total_weight = 0.0
    weighted_sum = 0.0

    for metric_name, weight in weights.items():
        if metric_name in metrics:
            weighted_sum += metrics[metric_name].value * weight
            total_weight += weight

    return weighted_sum / total_weight if total_weight > 0 else 0.0


def compute_win_rate(
    dataset_metrics: dict[str, dict[str, MetricResult]],
    baseline_name: str,
    metric_name: str = "exact_match",
) -> dict[str, float]:
    """
    Compute win rate of each dataset vs baseline on a specific metric.

    Returns dict mapping dataset name to win rate (0-1).
    """
    if baseline_name not in dataset_metrics:
        raise ValueError(f"Baseline dataset '{baseline_name}' not found")

    baseline_value = dataset_metrics[baseline_name].get(metric_name)
    if baseline_value is None:
        return {}

    win_rates = {}
    for name, metrics in dataset_metrics.items():
        if name == baseline_name:
            win_rates[name] = 0.5  # Tie with self
            continue

        if metric_name in metrics:
            # Win = better than baseline
            if metrics[metric_name].value > baseline_value.value:
                win_rates[name] = 1.0
            elif metrics[metric_name].value < baseline_value.value:
                win_rates[name] = 0.0
            else:
                win_rates[name] = 0.5

    return win_rates


def expected_calibration_error(
    confidences: list[float],
    correctness: list[float],
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE).

    Partitions predictions into *n_bins* equal-width confidence bins and
    computes the weighted average of |accuracy - confidence| per bin.

    Args:
        confidences: Predicted probability of the chosen label (softmax).
        correctness: 1.0 if prediction is correct, 0.0 otherwise.
        n_bins: Number of equal-width bins (default 15, following Guo et al.).

    Returns:
        ECE in [0, 1]. Lower is better-calibrated.
    """
    if not confidences:
        return 0.0

    conf = np.array(confidences)
    acc = np.array(correctness)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        count = mask.sum()
        if count == 0:
            continue
        avg_conf = conf[mask].mean()
        avg_acc = acc[mask].mean()
        ece += (count / n) * abs(avg_acc - avg_conf)

    return float(ece)
