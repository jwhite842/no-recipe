"""Convert HuggingFace dataset rows into no-recipe JSONL format.

Each converter takes a single HF dataset row (dict) and returns a dict in
the format expected by the benchmark pipeline.  A second family of converters
may accept the HF ``Dataset`` object for tasks that need access to feature
metadata (e.g. ClassLabel → string mapping).
"""

from __future__ import annotations

from typing import Any, Callable

# ── NER ──────────────────────────────────────────────────────────────────

_CONLL_NER_TAGS = [
    "O", "B-PER", "I-PER", "B-ORG", "I-ORG",
    "B-LOC", "I-LOC", "B-MISC", "I-MISC",
]


def convert_conll2003(row: dict) -> dict:
    tokens: list[str] = row["tokens"]
    ner_tags: list[int] = row["ner_tags"]
    text = " ".join(tokens)

    entities: list[list] = []
    cur_type: str | None = None
    cur_toks: list[str] = []

    for token, tag_id in zip(tokens, ner_tags):
        tag = _CONLL_NER_TAGS[tag_id]
        if tag.startswith("B-"):
            if cur_type:
                entities.append([" ".join(cur_toks), cur_type])
            cur_type = tag[2:]
            cur_toks = [token]
        elif tag.startswith("I-") and cur_type == tag[2:]:
            cur_toks.append(token)
        else:
            if cur_type:
                entities.append([" ".join(cur_toks), cur_type])
            cur_type = None
            cur_toks = []

    if cur_type:
        entities.append([" ".join(cur_toks), cur_type])

    return {"text": text, "entities": entities}


# ── Classification ───────────────────────────────────────────────────────

_MNLI_LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}


def convert_mnli(row: dict) -> dict | None:
    label_id = row["label"]
    if label_id == -1:
        return None  # unlabelled test example — skip
    return {
        "text": f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}",
        "label": _MNLI_LABELS[label_id],
    }


def convert_clinc150(row: dict, label_names: list[str] | None = None) -> dict:
    text = row["text"]
    intent = row["intent"]
    if label_names and isinstance(intent, int):
        label = label_names[intent]
    else:
        label = str(intent)
    return {"text": text, "label": label}


def convert_banking77(row: dict, label_names: list[str] | None = None) -> dict:
    text = row["text"]
    label = row["label"]
    if label_names and isinstance(label, int):
        label = label_names[label]
    else:
        label = str(label)
    # Normalize underscores to spaces to match natural model output
    label = label.replace("_", " ")
    return {"text": text, "label": label}


# ── Extraction (SQuAD-style) ────────────────────────────────────────────

_UNANSWERABLE = "unanswerable"


def convert_squad_v2(row: dict) -> dict:
    context = row["context"]
    question = row["question"]
    answers = row.get("answers", {})
    answer_texts = answers.get("text", [])
    expected = answer_texts[0] if answer_texts else _UNANSWERABLE
    return {"messages": [
        {"role": "system", "content": f"Answer the question based on the context. Extract the answer verbatim from the text. If the question is unanswerable, respond with \"{_UNANSWERABLE}\"."},
        {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"},
        {"role": "assistant", "content": expected},
    ]}


def convert_cuad(row: dict) -> dict:
    context = row["context"]
    question = row["question"]
    answers = row.get("answers", {})
    answer_texts = answers.get("text", [])
    expected = answer_texts[0] if answer_texts else _UNANSWERABLE
    return {"messages": [
        {"role": "system", "content": f"Answer the question about the legal contract. Extract the relevant clause verbatim from the text. If not present, respond with \"{_UNANSWERABLE}\"."},
        {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"},
        {"role": "assistant", "content": expected},
    ]}


# ── Generation (chat / messages format) ──────────────────────────────────

def convert_gsm8k(row: dict) -> dict:
    return {"messages": [
        {"role": "system", "content": "Solve the following math problem step by step. End your response with the final numerical answer on a new line formatted as: #### NUMBER"},
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": row["answer"]},
    ]}


def convert_gsm8k_cot_llama(row: dict) -> dict:
    """GSM8K 0-shot CoT, matching lm-evaluation-harness gsm8k_cot_zeroshot.

    Strips calculator annotations from the gold answer.  The #### marker
    is kept so the evaluator can extract the final number.
    """
    import re
    answer = row["answer"]
    answer = re.sub(r"<<[^>]+>>", "", answer)
    return {"messages": [
        {"role": "system", "content": "Solve the following math problem step by step."},
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": answer},
    ]}


def convert_xsum(row: dict) -> dict:
    return {"messages": [
        {"role": "system", "content": "Summarize the following article in one sentence."},
        {"role": "user", "content": row["document"]},
        {"role": "assistant", "content": row["summary"]},
    ]}


def convert_spider(row: dict, schema: str | None = None) -> dict:
    db = row.get("db_id", "")
    question = row["question"]
    if schema:
        user_content = f"Database: {db}\n\n{schema}\n\nQuestion: {question}"
    else:
        user_content = f"Database: {db}\nQuestion: {question}" if db else question
    return {"messages": [
        {"role": "system", "content": (
            "Translate the natural-language question into a SQL query "
            "for the given database schema. "
            "Respond with only the SQL query, no explanation."
        )},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": row["query"]},
    ]}


def convert_samsum(row: dict) -> dict:
    return {"messages": [
        {"role": "system", "content": "Summarize the following dialogue in 1-3 sentences."},
        {"role": "user", "content": row["dialogue"]},
        {"role": "assistant", "content": row["summary"]},
    ]}


def convert_bfcl(question_row: dict, answer_row: dict) -> dict:
    """Convert a BFCL question+answer pair into messages format.

    The question has function definitions and user content; the answer has
    ground_truth with acceptable function call parameter values.  We pick
    the first acceptable value for each parameter to build a canonical call.
    """
    import json as _json

    funcs = question_row.get("function", [])
    func_docs = _json.dumps(funcs, indent=2)
    user_content = question_row["question"][0][0]["content"]

    gt = answer_row.get("ground_truth", [])
    canonical_calls = []
    for call_dict in gt:
        for fn_name, params in call_dict.items():
            resolved = {}
            for k, v_list in params.items():
                val = v_list[0] if isinstance(v_list, list) and v_list else v_list
                if val != "":
                    resolved[k] = val
            canonical_calls.append({fn_name: resolved})
    expected = _json.dumps(canonical_calls, ensure_ascii=False)

    return {"messages": [
        {"role": "system", "content": (
            "You have access to the following functions. Call the appropriate "
            "function(s) to answer the user's question. Return a JSON list of "
            "function calls.\n\n" + func_docs
        )},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": expected},
    ]}


def convert_math(row: dict) -> dict:
    import re
    solution = row["solution"]
    return {"messages": [
        {"role": "system", "content": (
            "Solve the following math problem step by step. "
            "End your response with the final answer in \\boxed{}."
        )},
        {"role": "user", "content": row["problem"]},
        {"role": "assistant", "content": solution},
    ]}


def convert_arc_challenge(row: dict) -> dict:
    choices = row["choices"]
    labels = choices["label"]
    texts = choices["text"]
    options = "\n".join(f"{l}) {t}" for l, t in zip(labels, texts))
    answer_key = row["answerKey"]
    return {"messages": [
        {"role": "system", "content": "Answer the following multiple-choice question. Respond with only the letter of the correct answer."},
        {"role": "user", "content": f"{row['question']}\n\n{options}"},
        {"role": "assistant", "content": answer_key},
    ]}


def convert_hellaswag(row: dict) -> dict:
    ctx = row.get("ctx", row.get("ctx_a", ""))
    endings = row["endings"]
    labels = ["A", "B", "C", "D"]
    options = "\n".join(f"{l}) {e}" for l, e in zip(labels, endings))
    answer_idx = int(row["label"])
    answer = labels[answer_idx]
    return {"messages": [
        {"role": "system", "content": "Select the most plausible continuation. Respond with only the letter of the correct answer."},
        {"role": "user", "content": f"{ctx}\n\n{options}"},
        {"role": "assistant", "content": answer},
    ]}


def convert_drop(row: dict) -> dict:
    passage = row["passage"]
    question = row["question"]
    answers = row["answers_spans"]
    if isinstance(answers, dict):
        spans = answers.get("spans", [])
    elif isinstance(answers, list) and answers:
        spans = answers[0].get("spans", []) if isinstance(answers[0], dict) else answers
    else:
        spans = []
    answer = spans[0] if spans else ""
    return {"messages": [
        {"role": "system", "content": "Answer the question based on the passage. Give a short, precise answer."},
        {"role": "user", "content": f"Passage: {passage}\n\nQuestion: {question}"},
        {"role": "assistant", "content": answer},
    ]}


# ── Dispatch ─────────────────────────────────────────────────────────────

RowConverter = Callable[[dict], dict | None]

CONVERTERS: dict[str, RowConverter] = {
    "conll2003": convert_conll2003,
    "mnli": convert_mnli,
    "clinc150": convert_clinc150,
    "banking77": convert_banking77,
    "squad_v2": convert_squad_v2,
    "cuad": convert_cuad,
    "gsm8k": convert_gsm8k,
    "gsm8k_cot_llama": convert_gsm8k_cot_llama,
    "spider": convert_spider,
    "samsum": convert_samsum,
    "bfcl": convert_bfcl,
    "xsum": convert_xsum,
    "math": convert_math,
    "arc_challenge": convert_arc_challenge,
    "hellaswag": convert_hellaswag,
    "drop": convert_drop,
}
