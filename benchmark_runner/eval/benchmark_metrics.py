"""Benchmark-specific metric computation from server-eval predictions.

All 10 benchmarks compute metrics locally from raw predictions to avoid
backend-side scoring inconsistencies.

Metric per benchmark:
  - CoNLL-03:   Span F1 (entity extraction)
  - CLINC150:   Accuracy (intent classification)
  - Banking77:  Accuracy (intent classification)
  - MNLI:       Accuracy (NLI 3-class)
  - SQuAD v2:   Token F1 (extractive QA)
  - CUAD:       Token F1 (contract extraction)
  - GSM8K:      Exact match on numeric answer
  - Spider:     Execution accuracy via SQLite
  - SAMSum:     ROUGE-L (dialogue summarization)
  - BFCL:       AST match on function calls
"""

import ast
import collections
import json
import re
import string
from pathlib import Path
from typing import Any

from .metrics import MetricResult


def _get_ref_pred(pred: dict) -> tuple[str, str]:
    """Extract (reference, prediction) text from a server-eval prediction row."""
    ref = pred.get("expected_response", pred.get("reference", pred.get("expected", "")))
    raw = pred.get("generated_response", pred.get("prediction", pred.get("output", "")))
    return str(ref or ""), str(raw or "")


# ── Classification accuracy (CLINC150, Banking77, MNLI) ──────────────────

def _classification_accuracy(predictions: list[dict], name: str) -> MetricResult:
    """Exact-match accuracy after lowercasing, stripping, and normalizing underscores."""
    correct = 0
    total = 0
    mismatches: list[dict] = []

    def _norm(s: str) -> str:
        return s.strip().lower().replace("_", " ")

    for pred in predictions:
        ref, generated = _get_ref_pred(pred)
        total += 1
        ref_norm = _norm(ref)
        gen_norm = _norm(generated)
        if ref_norm == gen_norm:
            correct += 1
        elif len(mismatches) < 20:
            mismatches.append({"expected": ref, "got": generated[:200]})

    rate = correct / total if total > 0 else 0.0
    return MetricResult(
        name=name,
        value=rate,
        count=total,
        details={"n_correct": correct, "mismatches": mismatches},
    )


def clinc150_accuracy(predictions: list[dict]) -> MetricResult:
    return _classification_accuracy(predictions, "clinc150_accuracy")


def banking77_accuracy(predictions: list[dict]) -> MetricResult:
    return _classification_accuracy(predictions, "banking77_accuracy")


def mnli_accuracy(predictions: list[dict]) -> MetricResult:
    return _classification_accuracy(predictions, "mnli_accuracy")


# ── CoNLL-03: Span F1 (NER) ─────────────────────────────────────────────

_ENTITY_TYPE_MAP: dict[str, str] = {
    "PERSON": "PER",
    "ORGANIZATION": "ORG", "ORGANISATION": "ORG",
    "LOCATION": "LOC",
    "MISCELLANEOUS": "MISC",
}


def _normalize_entity_type(t: str) -> str:
    t = t.upper().strip()
    return _ENTITY_TYPE_MAP.get(t, t)


def _parse_entity_spans(text: str) -> list[tuple[str, str]]:
    """Parse NER entity list from model output. Expects JSON [[entity, type], ...]."""
    text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [(str(e[0]).lower().strip(), _normalize_entity_type(str(e[1])))
                    for e in parsed if isinstance(e, (list, tuple)) and len(e) >= 2]
    except (json.JSONDecodeError, IndexError):
        pass
    code_block = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if code_block:
        try:
            parsed = json.loads(code_block.group(1).strip())
            if isinstance(parsed, list):
                return [(str(e[0]).lower().strip(), _normalize_entity_type(str(e[1])))
                        for e in parsed if isinstance(e, (list, tuple)) and len(e) >= 2]
        except (json.JSONDecodeError, IndexError):
            pass
    return []


def conll2003_span_f1(predictions: list[dict]) -> MetricResult:
    """Compute micro-averaged span-level F1 for NER."""
    tp = 0
    fp = 0
    fn = 0
    parse_failures = 0

    for pred in predictions:
        ref, generated = _get_ref_pred(pred)
        gold_spans = set(_parse_entity_spans(ref))
        pred_spans = set(_parse_entity_spans(generated))

        if not pred_spans and generated.strip():
            parse_failures += 1

        tp += len(gold_spans & pred_spans)
        fp += len(pred_spans - gold_spans)
        fn += len(gold_spans - pred_spans)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return MetricResult(
        name="conll2003_span_f1",
        value=f1,
        count=tp + fp + fn,
        details={
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "tp": tp, "fp": fp, "fn": fn,
            "parse_failures": parse_failures,
        },
    )


# ── Token F1 / EM (SQuAD v2, CUAD) ──────────────────────────────────────

def _normalize_answer(s: str) -> str:
    """Lower text, remove punctuation, articles, and extra whitespace."""
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())


def _token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize_answer(prediction).split()
    gold_tokens = _normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0
    precision = n_common / len(pred_tokens)
    recall = n_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _qa_token_f1(predictions: list[dict], name: str) -> MetricResult:
    """Compute average token-level F1 for QA tasks."""
    scores: list[float] = []
    em_correct = 0

    for pred in predictions:
        ref, generated = _get_ref_pred(pred)
        f1 = _token_f1(generated, ref)
        scores.append(f1)
        if _normalize_answer(generated) == _normalize_answer(ref):
            em_correct += 1

    total = len(scores)
    avg_f1 = sum(scores) / total if total > 0 else 0.0
    em = em_correct / total if total > 0 else 0.0

    return MetricResult(
        name=name,
        value=avg_f1,
        count=total,
        details={
            "avg_f1": round(avg_f1, 4),
            "exact_match": round(em, 4),
            "em_correct": em_correct,
            "per_example_scores": scores,
        },
    )


def squad_v2_f1(predictions: list[dict]) -> MetricResult:
    return _qa_token_f1(predictions, "squad_v2_f1")


_CUAD_NO_ANSWER_PATTERNS = [
    "there are no parts", "there is no", "there are no",
    "no parts of this contract", "no explicit mention",
    "not explicitly mention", "no relevant clause",
    "does not contain", "does not include", "does not explicitly",
    "not present in", "no clause", "not found in", "no mention",
    "contract does not",
]


def _is_cuad_no_answer(text: str) -> bool:
    """Heuristic: does the response decline to extract a clause?"""
    normed = text.strip().lower()
    if not normed:
        return True
    return any(p in normed for p in _CUAD_NO_ANSWER_PATTERNS)


def cuad_f1(predictions: list[dict]) -> MetricResult:
    """Token F1 for CUAD with proper handling of no-answer examples.

    Old cached data may use ``""`` as the expected for no-answer cases;
    new data uses ``"unanswerable"``. Both are handled here.
    """
    scores: list[float] = []
    em_correct = 0

    for pred in predictions:
        ref, generated = _get_ref_pred(pred)
        ref_is_empty = _normalize_answer(ref) in ("", "unanswerable")

        if ref_is_empty:
            if _normalize_answer(generated) == "unanswerable" or _is_cuad_no_answer(generated):
                scores.append(1.0)
                em_correct += 1
            else:
                scores.append(0.0)
        else:
            f1 = _token_f1(generated, ref)
            scores.append(f1)
            if _normalize_answer(generated) == _normalize_answer(ref):
                em_correct += 1

    total = len(scores)
    avg_f1 = sum(scores) / total if total > 0 else 0.0
    em = em_correct / total if total > 0 else 0.0

    return MetricResult(
        name="cuad_f1",
        value=avg_f1,
        count=total,
        details={
            "avg_f1": round(avg_f1, 4),
            "exact_match": round(em, 4),
            "em_correct": em_correct,
            "per_example_scores": scores,
        },
    )


# ── SAMSum: ROUGE-L ──────────────────────────────────────────────────────

def _lcs_length(x: list[str], y: list[str]) -> int:
    """Longest common subsequence length via DP."""
    m, n = len(x), len(y)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[n]


def _rouge_l_score(prediction: str, reference: str) -> float:
    pred_tokens = _normalize_answer(prediction).split()
    ref_tokens = _normalize_answer(reference).split()
    if not ref_tokens or not pred_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens) if pred_tokens else 0.0
    recall = lcs / len(ref_tokens) if ref_tokens else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def samsum_rouge_l(predictions: list[dict]) -> MetricResult:
    """Compute average ROUGE-L F1 for summarization."""
    scores: list[float] = []
    for pred in predictions:
        ref, generated = _get_ref_pred(pred)
        scores.append(_rouge_l_score(generated, ref))

    total = len(scores)
    avg = sum(scores) / total if total > 0 else 0.0
    return MetricResult(
        name="samsum_rouge_l",
        value=avg,
        count=total,
        details={"avg_rouge_l": round(avg, 4), "per_example_scores": scores},
    )


# ── GSM8K: exact match on final numeric answer ───────────────────────────

_GSM8K_ANSWER_RE = re.compile(r"####\s*([^\s]+)")
_GSM8K_FINAL_ANSWER_RE = re.compile(r"[Tt]he final answer is\s*\$?([-+]?\d[\d,]*\.?\d*)")
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def _normalize_numeric(s: str) -> str:
    """Normalize a numeric string: strip commas, trailing .0, whitespace."""
    s = s.replace(",", "").strip().rstrip(".")
    try:
        f = float(s)
        if f == int(f):
            return str(int(f))
        return str(f)
    except ValueError:
        return s


def _extract_gsm8k_answer(text: str) -> str | None:
    """Extract the numeric answer from a GSM8K response.

    Handles both formats:
    - "#### NUMBER" (standard gsm8k)
    - "The final answer is NUMBER" (gsm8k-cot-llama)
    """
    # Try "#### NUMBER" first
    m = _GSM8K_ANSWER_RE.search(text)
    if m:
        return _normalize_numeric(m.group(1))
    # Try "The final answer is NUMBER"
    m = _GSM8K_FINAL_ANSWER_RE.search(text)
    if m:
        return _normalize_numeric(m.group(1))
    # Fallback: last number in text
    nums = _NUMBER_RE.findall(text)
    if nums:
        return _normalize_numeric(nums[-1])
    return None


def gsm8k_exact_match(predictions: list[dict]) -> MetricResult:
    """Compute exact-match accuracy on the extracted numeric answer."""
    correct = 0
    total = 0

    details_samples: list[dict] = []

    for pred in predictions:
        ref_text, pred_text = _get_ref_pred(pred)

        ref_answer = _extract_gsm8k_answer(ref_text)
        pred_answer = _extract_gsm8k_answer(pred_text)

        is_correct = (
            ref_answer is not None
            and pred_answer is not None
            and ref_answer == pred_answer
        )

        total += 1
        if is_correct:
            correct += 1

        if not is_correct and len(details_samples) < 20:
            details_samples.append({
                "ref_answer": ref_answer,
                "pred_answer": pred_answer,
                "pred_text_truncated": pred_text[:200],
            })

    rate = correct / total if total > 0 else 0.0
    return MetricResult(
        name="gsm8k_exact_match",
        value=rate,
        count=total,
        details={"n_correct": correct, "failed_samples": details_samples},
    )


# ── Spider: true execution accuracy via SQLite ───────────────────────────

_DB_ID_RE = re.compile(r"Database:\s*(\S+)")


def _extract_db_id(text: str) -> str | None:
    """Extract db_id from the prompt text (format: 'Database: <db_id>')."""
    m = _DB_ID_RE.search(text)
    return m.group(1) if m else None


def _extract_sql(text: str) -> str:
    """Extract SQL from model output (may be in a code block)."""
    code_block = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if code_block:
        return code_block.group(1).strip()
    lines = text.strip().splitlines()
    sql_lines = []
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


def _normalize_sql(sql: str) -> str:
    """Normalize SQL for string-comparison fallback."""
    sql = sql.strip().rstrip(";").strip()
    sql = re.sub(r"\s+", " ", sql).lower()
    sql = re.sub(r"\s*,\s*", ", ", sql)
    sql = re.sub(r"\s*\(\s*", "(", sql)
    sql = re.sub(r"\s*\)\s*", ")", sql)
    return sql


def _safe_sort_results(rows: list[tuple]) -> list[tuple]:
    """Sort query results, handling None values that can't compare directly."""
    def _sort_key(row: tuple):
        return tuple(
            (0, v) if v is not None else (1, "")
            for v in row
        )
    try:
        return sorted(rows, key=_sort_key)
    except TypeError:
        return rows


def spider_exec_accuracy(predictions: list[dict]) -> MetricResult:
    """Compute execution accuracy by running predicted SQL against Spider databases.

    For each prediction:
    1. Extract ``db_id`` from the input prompt.
    2. Execute both gold and predicted SQL against that database.
    3. Compare sorted result sets.

    Raises if databases are unavailable — no silent fallback to string matching.
    """
    from .spider_db import get_db_path, ensure_databases, execute_sql

    ensure_databases()

    correct = 0
    total = 0
    exec_failures = 0
    gold_failures = 0
    no_db = 0

    for pred in predictions:
        total += 1
        input_text = pred.get("text", pred.get("input", ""))
        ref_text, pred_text = _get_ref_pred(pred)

        ref_sql = _extract_sql(ref_text)
        pred_sql = _extract_sql(pred_text)

        db_id = _extract_db_id(input_text)
        db_path = get_db_path(db_id) if db_id else None

        if db_path is None:
            no_db += 1
            continue

        gold_result = execute_sql(db_path, ref_sql)
        pred_result = execute_sql(db_path, pred_sql)

        if gold_result is None:
            gold_failures += 1
            continue

        if pred_result is None:
            exec_failures += 1
            continue

        if _safe_sort_results(gold_result) == _safe_sort_results(pred_result):
            correct += 1

    if no_db > total * 0.5:
        raise RuntimeError(
            f"Spider exec accuracy: {no_db}/{total} examples had no database. "
            f"Run `python -m benchmark_runner.eval.spider_db` to download databases."
        )

    rate = correct / total if total > 0 else 0.0
    return MetricResult(
        name="spider_exec_accuracy",
        value=rate,
        count=total,
        details={
            "n_correct": correct,
            "exec_failures": exec_failures,
            "gold_failures": gold_failures,
            "no_db_found": no_db,
        },
    )


# ── BFCL: AST match on function calls ───────────────────────────────────

_PYTHON_TAG_RE = re.compile(r"<\|python_tag\|>\s*")


def _parse_python_call_args(source: str) -> dict[str, Any]:
    """Extract keyword arguments from a Python-style function call string."""
    try:
        tree = ast.parse(source, mode="eval")
        if not isinstance(tree.body, ast.Call):
            return {}
        kwargs: dict[str, Any] = {}
        for kw in tree.body.keywords:
            if kw.arg is not None:
                kwargs[kw.arg] = ast.literal_eval(kw.value)
        for i, arg in enumerate(tree.body.args):
            kwargs[f"__pos{i}__"] = ast.literal_eval(arg)
        return kwargs
    except (ValueError, SyntaxError, TypeError):
        return {}


def _parse_python_tag_calls(text: str) -> list[dict] | None:
    """Parse ``<|python_tag|>func(a=1, b='x')`` style Llama output."""
    text = _PYTHON_TAG_RE.sub("", text).strip()
    if not text:
        return None
    calls: list[dict] = []
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        # Multiple semicolon-separated calls
        parts = [p.strip() for p in text.split(";") if p.strip()]
        if len(parts) <= 1:
            parts = [p.strip() for p in text.split("\n") if p.strip()]
        for part in parts:
            try:
                t = ast.parse(part, mode="eval")
                if isinstance(t.body, ast.Call):
                    fn_parts = []
                    node = t.body.func
                    while isinstance(node, ast.Attribute):
                        fn_parts.append(node.attr)
                        node = node.value
                    if isinstance(node, ast.Name):
                        fn_parts.append(node.id)
                    fn_name = ".".join(reversed(fn_parts))
                    args = _parse_python_call_args(part)
                    calls.append({fn_name: args})
            except (SyntaxError, ValueError):
                continue
        return calls if calls else None

    if isinstance(tree.body, ast.Call):
        fn_parts: list[str] = []
        node = tree.body.func
        while isinstance(node, ast.Attribute):
            fn_parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            fn_parts.append(node.id)
        fn_name = ".".join(reversed(fn_parts))
        args = _parse_python_call_args(text)
        calls.append({fn_name: args})
    return calls if calls else None


def _parse_function_calls(text: str) -> list[dict] | None:
    """Parse function call JSON from model output."""
    text = text.strip()

    if "<|python_tag|>" in text or (
        not text.startswith(("{", "["))
        and "(" in text
        and re.search(r"[A-Za-z_]\w*\s*\(", text)
    ):
        result = _parse_python_tag_calls(text)
        if result:
            return result

    for attempt in [text]:
        code_block = re.search(r"```(?:json)?\s*(.*?)```", attempt, re.DOTALL)
        if code_block:
            attempt = code_block.group(1).strip()

        try:
            parsed = json.loads(attempt)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                return [parsed]
        except json.JSONDecodeError:
            pass

    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return [parsed]
    except (ValueError, SyntaxError):
        pass

    return None


def _normalize_call(call: dict | list) -> dict:
    """Normalize a function call for comparison.

    Supports formats:
      - Standard: {"name": "fn", "arguments": {...}}
      - BFCL-native: {"fn_name": {arg_dict}} (single key whose value is a dict)
      - Tuple-style: ["fn_name", {arg_dict}] (list with name string + args dict)
    """
    # Handle ["fn_name", {args}] tuple format
    if isinstance(call, list):
        if len(call) >= 2 and isinstance(call[0], str) and isinstance(call[1], dict):
            return {
                "name": call[0].strip().lower(),
                "arguments": {k.strip().lower(): _normalize_value(v) for k, v in sorted(call[1].items())},
            }
        return {"name": str(call), "arguments": {}}

    if not isinstance(call, dict):
        return {"name": str(call).strip().lower(), "arguments": {}}

    fn_field = call.get("function", {})
    if isinstance(fn_field, str):
        name = call.get("name", "") or fn_field
    else:
        name = (
            call.get("name", "")
            or call.get("function_name", "")
            or (fn_field.get("name", "") if isinstance(fn_field, dict) else "")
        )
    args = call.get("arguments", call.get("parameters", call.get("args", None)))

    if not name:
        # BFCL-native: single key is the function name, value is args dict
        for k, v in call.items():
            if isinstance(v, dict) and k not in ("function", "arguments", "parameters", "args"):
                name = k
                if args is None:
                    args = v
                break

    if args is None:
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}

    normalized = {
        "name": name.strip().lower() if isinstance(name, str) else str(name),
    }
    if isinstance(args, dict):
        normalized["arguments"] = {
            k.strip().lower(): _normalize_value(v) for k, v in sorted(args.items())
        }
    else:
        normalized["arguments"] = {}

    return normalized


_BFCL_STRING_RE = re.compile(r"[ ,.\-/_*^]")


def _standardize_string(s: str) -> str:
    """Match the official BFCL string normalization."""
    import unicodedata
    s = unicodedata.normalize("NFC", s)
    try:
        if "\\u" in s:
            s = s.encode("utf-8").decode("unicode_escape")
            s = unicodedata.normalize("NFC", s)
    except (UnicodeDecodeError, UnicodeEncodeError):
        pass
    return _BFCL_STRING_RE.sub("", s).lower().replace("'", '"')


def _normalize_value(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        if isinstance(v, float) and v == int(v):
            return int(v)
        return v
    if isinstance(v, str):
        s = _standardize_string(v)
        try:
            f = float(s)
            return int(f) if f == int(f) else f
        except (ValueError, OverflowError):
            pass
        if s in ("true", "false"):
            return s == "true"
        return s
    if isinstance(v, list):
        return [_normalize_value(x) for x in v]
    if isinstance(v, dict):
        return {_standardize_string(k): _normalize_value(val) for k, val in sorted(v.items())}
    return v


def _calls_match(ref_normalized: list[dict], pred_normalized: list[dict]) -> bool:
    """Check if predicted calls match reference with BFCL-style leniency.

    All reference arguments must be present and correct in the prediction.
    Extra prediction arguments are tolerated (they may be valid optional params).
    """
    for r, p in zip(ref_normalized, pred_normalized):
        if r["name"] != p["name"]:
            return False
        r_args = r.get("arguments", {})
        p_args = p.get("arguments", {})
        for k, v in r_args.items():
            if k not in p_args:
                return False
            if p_args[k] != v:
                return False
    return True


def bfcl_ast_match(predictions: list[dict]) -> MetricResult:
    """Compute AST match accuracy for function calling predictions.

    Uses the standard BFCL evaluation approach: AST-level comparison of
    function name and arguments with lenient string normalization, type
    coercion, and tolerance for extra optional parameters.
    """
    correct = 0
    total = 0
    parse_failures = 0

    for pred in predictions:
        ref_text, pred_text = _get_ref_pred(pred)

        ref_calls = _parse_function_calls(ref_text)
        pred_calls = _parse_function_calls(pred_text)

        total += 1

        if ref_calls is None or pred_calls is None:
            if pred_calls is None:
                parse_failures += 1
            continue

        if len(ref_calls) != len(pred_calls):
            continue

        ref_normalized = [_normalize_call(c) for c in ref_calls]
        pred_normalized = [_normalize_call(c) for c in pred_calls]

        if _calls_match(ref_normalized, pred_normalized):
            correct += 1

    rate = correct / total if total > 0 else 0.0
    return MetricResult(
        name="bfcl_ast_match",
        value=rate,
        count=total,
        details={"n_correct": correct, "parse_failures": parse_failures},
    )


# ── Dispatch ─────────────────────────────────────────────────────────────

def _extract_boxed(text: str) -> str | None:
    """Extract the content of \\boxed{...} handling nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def math_boxed_accuracy(predictions: list[dict]) -> MetricResult:
    """Compute accuracy by comparing \\boxed{} contents."""
    correct = 0
    total = 0
    for pred in predictions:
        ref, generated = _get_ref_pred(pred)
        total += 1
        ref_answer = _extract_boxed(ref)
        pred_answer = _extract_boxed(generated)
        if ref_answer is not None and pred_answer is not None:
            if _normalize_answer(ref_answer) == _normalize_answer(pred_answer):
                correct += 1
    rate = correct / total if total > 0 else 0.0
    return MetricResult(name="math_boxed_accuracy", value=rate, count=total,
                        details={"n_correct": correct})


def xsum_rouge_l(predictions: list[dict]) -> MetricResult:
    """Compute average ROUGE-L F1 for XSum summarization."""
    scores: list[float] = []
    for pred in predictions:
        ref, generated = _get_ref_pred(pred)
        scores.append(_rouge_l_score(generated, ref))
    total = len(scores)
    avg = sum(scores) / total if total > 0 else 0.0
    return MetricResult(
        name="xsum_rouge_l",
        value=avg,
        count=total,
        details={"avg_rouge_l": round(avg, 4), "per_example_scores": scores},
    )


def arc_challenge_accuracy(predictions: list[dict]) -> MetricResult:
    """Compute accuracy for ARC-Challenge (letter-match)."""
    correct = 0
    total = 0
    for pred in predictions:
        ref, generated = _get_ref_pred(pred)
        total += 1
        if generated.strip().upper()[:1] == ref.strip().upper()[:1]:
            correct += 1
    rate = correct / total if total > 0 else 0.0
    return MetricResult(name="arc_challenge_accuracy", value=rate, count=total,
                        details={"n_correct": correct})


def hellaswag_accuracy(predictions: list[dict]) -> MetricResult:
    """Compute accuracy for HellaSwag (letter-match)."""
    correct = 0
    total = 0
    for pred in predictions:
        ref, generated = _get_ref_pred(pred)
        total += 1
        if generated.strip().upper()[:1] == ref.strip().upper()[:1]:
            correct += 1
    rate = correct / total if total > 0 else 0.0
    return MetricResult(name="hellaswag_accuracy", value=rate, count=total,
                        details={"n_correct": correct})


def drop_f1(predictions: list[dict]) -> MetricResult:
    """Compute token-level F1 for DROP answers."""
    scores: list[float] = []
    for pred in predictions:
        ref, generated = _get_ref_pred(pred)
        ref_tokens = _normalize_answer(ref).split()
        pred_tokens = _normalize_answer(generated).split()
        common = set(ref_tokens) & set(pred_tokens)
        if not common:
            scores.append(0.0)
            continue
        precision = len(common) / len(pred_tokens) if pred_tokens else 0.0
        recall = len(common) / len(ref_tokens) if ref_tokens else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        scores.append(f1)
    total = len(scores)
    avg = sum(scores) / total if total > 0 else 0.0
    return MetricResult(
        name="drop_f1",
        value=avg,
        count=total,
        details={"avg_f1": round(avg, 4), "per_example_scores": scores},
    )


BENCHMARK_METRICS = {
    "conll2003": conll2003_span_f1,
    "clinc150": clinc150_accuracy,
    "banking77": banking77_accuracy,
    "mnli": mnli_accuracy,
    "squad_v2": squad_v2_f1,
    "cuad": cuad_f1,
    "gsm8k": gsm8k_exact_match,
    "gsm8k_cot_llama": gsm8k_exact_match,
    "spider": spider_exec_accuracy,
    "samsum": samsum_rouge_l,
    "bfcl": bfcl_ast_match,
    "math": math_boxed_accuracy,
    "xsum": xsum_rouge_l,
    "arc_challenge": arc_challenge_accuracy,
    "hellaswag": hellaswag_accuracy,
    "drop": drop_f1,
}


def compute_benchmark_metric(
    benchmark: str,
    predictions: list[dict],
) -> MetricResult | None:
    """Compute the benchmark-specific metric if one is registered."""
    fn = BENCHMARK_METRICS.get(benchmark)
    if fn is None:
        return None
    return fn(predictions)
