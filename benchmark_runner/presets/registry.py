"""Preset benchmark definitions with HuggingFace dataset references.

Each entry specifies the HF dataset path, optional config, split names,
converter function, and default model / task metadata.

The ``system_prompt`` field defines the canonical task instruction used for
both training and evaluation.  Templates may contain ``{labels}`` which is
resolved at runtime by :func:`get_canonical_system_prompt`.
"""

from __future__ import annotations

PRESET_BENCHMARKS: dict[str, dict] = {
    # ── NER ──────────────────────────────────────────────────────────────
    "conll2003": {
        "task_type": "ner",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": ["PER", "ORG", "LOC", "MISC"],
        "hf_dataset": "eriktks/conll2003",
        "hf_config": None,
        "hf_revision": "3f1cce917ab3",
        "hf_train_split": "train",
        "hf_test_split": "test",
        "converter": "conll2003",
        "custom_prepare": "conll2003",
        "description": (
            "Named entity recognition on English news text. "
            "Extract PER, ORG, LOC, and MISC entities."
        ),
        "system_prompt": (
            "Extract named entities from the text. "
            "Entity types: {labels}. "
            "Return a JSON list of [entity, type] pairs."
        ),
    },
    # ── Classification ───────────────────────────────────────────────────
    "mnli": {
        "task_type": "classification",
        "eval_mode": "loglikelihood",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": ["entailment", "neutral", "contradiction"],
        "hf_dataset": "glue",
        "hf_config": "mnli",
        "hf_revision": "bcdcba79d07b",
        "hf_train_split": "train",
        "hf_test_split": "validation_matched",
        "converter": "mnli",
        "description": (
            "Multi-Genre Natural Language Inference — predict whether a "
            "premise entails, contradicts, or is neutral to a hypothesis."
        ),
        "system_prompt": (
            "Classify the following text. "
            "Labels: {labels}. "
            "Respond with only the label."
        ),
    },
    "clinc150": {
        "task_type": "classification",
        "eval_mode": "loglikelihood",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,  # derived from data: 150 intents + "oos" = 151 total
        "hf_dataset": "clinc/clinc_oos",
        "hf_config": "plus",
        "hf_revision": "155b9c710419",
        "hf_train_split": "train",
        "hf_test_split": "test",
        "converter": "clinc150",
        "description": (
            "151-class intent classification (150 intents + out-of-scope) of "
            "virtual-assistant utterances spanning travel, food, finance, and "
            "general knowledge."
        ),
        "system_prompt": (
            "Classify the following text. "
            "Labels: {labels}. "
            "Respond with only the label."
        ),
    },
    "banking77": {
        "task_type": "classification",
        "eval_mode": "loglikelihood",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,  # derived from data (77 banking intents)
        "hf_dataset": "PolyAI/banking77",
        "hf_config": None,
        "hf_revision": "90d4e2ee5521",
        "hf_train_split": "train",
        "hf_test_split": "test",
        "converter": "banking77",
        "custom_prepare": "banking77",
        "description": (
            "77-class intent classification of banking customer-service "
            "queries covering card issues, transfers, payments, and more."
        ),
        "system_prompt": (
            "Classify the following text. "
            "Labels: {labels}. "
            "Respond with only the label."
        ),
    },
    # ── Extraction ───────────────────────────────────────────────────────
    "squad_v2": {
        "task_type": "extraction",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "squad_v2",
        "hf_config": None,
        "hf_revision": "3ffb306f725f",
        "hf_train_split": "train",
        "hf_test_split": "validation",
        "converter": "squad_v2",
        "description": (
            "Extractive question answering over Wikipedia paragraphs, "
            "including unanswerable questions."
        ),
        "system_prompt": (
            "Answer the question based on the context. "
            "Extract the answer verbatim from the text. "
            'If the question is unanswerable, respond with "unanswerable".'
        ),
    },
    "cuad": {
        "task_type": "extraction",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "theatticusproject/cuad-qa",
        "hf_config": None,
        "hf_revision": "6d9a118fb629",
        "hf_train_split": "train",
        "hf_test_split": "test",
        "converter": "cuad",
        "custom_prepare": "cuad",
        "description": (
            "Contract Understanding Atticus Dataset — extractive QA "
            "over legal contract clauses."
        ),
        "system_prompt": (
            "Answer the question about the legal contract. "
            "Extract the relevant clause verbatim from the text. "
            'If not present, respond with "unanswerable".'
        ),
    },
    # ── Generation ───────────────────────────────────────────────────────
    "gsm8k": {
        "task_type": "generation",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "openai/gsm8k",
        "hf_config": "main",
        "hf_revision": "740312add88f",
        "hf_train_split": "train",
        "hf_test_split": "test",
        "converter": "gsm8k",
        "num_fewshot": 8,
        "fewshot_as_multiturn": True,
        "description": (
            "Grade-school math word problems with step-by-step solutions."
        ),
        "system_prompt": (
            "Solve the following math problem step by step. "
            "End your response with the final numerical answer "
            "on a new line formatted as: #### NUMBER"
        ),
    },
    "gsm8k_cot_llama": {
        "task_type": "generation",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "openai/gsm8k",
        "hf_config": "main",
        "hf_revision": "740312add88f",
        "hf_train_split": "train",
        "hf_test_split": "test",
        "converter": "gsm8k_cot_llama",
        "num_fewshot": 0,
        "fewshot_as_multiturn": False,
        "description": (
            "GSM8K 0-shot chain-of-thought, matching lm-evaluation-harness "
            "gsm8k_cot_zeroshot format. Answer extracted as last number."
        ),
        "system_prompt": "Solve the following math problem step by step.",
    },
    "spider": {
        "task_type": "generation",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "xlangai/spider",
        "hf_config": None,
        "hf_revision": "0c350918f3f2",
        "hf_train_split": "train",
        "hf_test_split": "validation",
        "converter": "spider",
        "custom_prepare": "spider",
        "description": (
            "Cross-domain text-to-SQL parsing."
        ),
        "system_prompt": (
            "Translate the natural-language question into a SQL query "
            "for the given database schema. "
            "Respond with only the SQL query, no explanation."
        ),
    },
    "samsum": {
        "task_type": "generation",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "knkarthick/samsum",
        "hf_config": None,
        "hf_revision": "6b929ff10ede",
        "hf_train_split": "train",
        "hf_test_split": "test",
        "converter": "samsum",
        "description": (
            "Summarize multi-turn dialogues into 1-3 sentence summaries."
        ),
        "system_prompt": "Summarize the following dialogue in 1-3 sentences.",
    },
    "bfcl": {
        "task_type": "generation",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": None,  # custom loader — files downloaded directly
        "hf_config": None,
        "hf_train_split": None,
        "hf_test_split": None,
        "converter": "bfcl",
        "custom_prepare": "bfcl",
        "description": (
            "Berkeley Function Calling Leaderboard — evaluate tool/function "
            "calling ability via AST-matched structured calls."
        ),
        "system_prompt": (
            "You have access to the following functions. "
            "Call the appropriate function(s) to answer the user's question. "
            "Return a JSON list of function calls."
        ),
    },
    # ── New benchmarks ─────────────────────────────────────────────────
    "math": {
        "task_type": "generation",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "EleutherAI/hendrycks_math",
        "hf_config": None,
        "hf_train_split": "train",
        "hf_test_split": "test",
        "converter": "math",
        "custom_prepare": "math",
        "description": "MATH — competition-level math problems with step-by-step solutions.",
        "system_prompt": (
            "Solve the following math problem step by step. "
            "End your response with the final answer in \\boxed{}."
        ),
    },
    "xsum": {
        "task_type": "generation",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "EdinburghNLP/xsum",
        "hf_config": None,
        "hf_revision": "7d4d486c2f8e",
        "hf_train_split": "train",
        "hf_test_split": "test",
        "converter": "xsum",
        "description": "Extreme summarization — single-sentence summaries of BBC news articles.",
        "system_prompt": "Summarize the following article in one sentence.",
    },
    "arc_challenge": {
        "task_type": "classification",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "allenai/ai2_arc",
        "hf_config": "ARC-Challenge",
        "hf_train_split": "train",
        "hf_test_split": "test",
        "converter": "arc_challenge",
        "description": "AI2 Reasoning Challenge — grade-school science multiple-choice questions.",
        "system_prompt": "Answer the following multiple-choice question. Respond with only the letter of the correct answer.",
    },
    "hellaswag": {
        "task_type": "classification",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "Rowan/hellaswag",
        "hf_config": None,
        "hf_revision": "218ec52e09a7",
        "hf_train_split": "train",
        "hf_test_split": "validation",
        "converter": "hellaswag",
        "description": "Commonsense reasoning — select the most plausible sentence continuation.",
        "system_prompt": "Select the most plausible continuation. Respond with only the letter of the correct answer.",
    },
    "drop": {
        "task_type": "extraction",
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "labels": None,
        "hf_dataset": "ucinlp/drop",
        "hf_config": None,
        "hf_train_split": "train",
        "hf_test_split": "validation",
        "converter": "drop",
        "description": "Discrete reasoning over paragraphs — numerical and multi-step reasoning.",
        "system_prompt": "Answer the question based on the passage. Give a short, precise answer.",
    },
}


def get_canonical_system_prompt(
    name: str, labels: list[str] | None = None,
) -> str | None:
    """Return the canonical system prompt for *name*, filling ``{labels}``."""
    entry = PRESET_BENCHMARKS.get(name)
    if not entry or "system_prompt" not in entry:
        return None
    prompt = entry["system_prompt"]
    if "{labels}" in prompt:
        if labels:
            prompt = prompt.replace("{labels}", ", ".join(labels))
        else:
            registry_labels = entry.get("labels")
            if registry_labels:
                prompt = prompt.replace("{labels}", ", ".join(registry_labels))
    return prompt
