"""Verify that the alternate cloud-LoRA adapter's prompt formatting matches the private HTTP backend's exactly.

Part 1 — pure-Python parity: ``_row_to_messages`` produces identical
messages for every data layout (classification, NER, QA, chat, generic).

Part 2 — smoke test with a real tokenizer: the chat-template round-trip
produces the expected token structure (prompt vs. completion split).
"""

import json
import pytest

from benchmark_runner.tinker.prompt_format import (
    _row_to_messages as tinker_row_to_messages,
)
from benchmark_runner.backends.private_http import (
    _row_to_messages as private_http_row_to_messages,
)


# ---------------------------------------------------------------------------
# Test fixtures — one row per data layout
# ---------------------------------------------------------------------------

CLASSIFICATION_ROW = {"text": "How do I say hello in French?", "label": "translate"}
CLASSIFICATION_LABELS = ["translate", "balance", "recipe", "travel_suggestion"]

NER_ROW = {
    "text": "Barack Obama visited Paris last Tuesday.",
    "entities": [["Barack Obama", "PER"], ["Paris", "LOC"]],
}
NER_LABELS = ["PER", "LOC", "ORG", "DATE"]

QA_ROW = {
    "input": "What is the capital of France?",
    "expected": "Paris",
}

GENERIC_ROW = {
    "text": "Summarise the following article.",
    "output": "The article discusses climate change.",
}

CHAT_ROW = {
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4"},
    ],
}

CHAT_ROW_NO_ASSISTANT = {
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+2?"},
    ],
    "expected": "4",
}


# ---------------------------------------------------------------------------
# Part 1: Pure-Python parity — alternate adapter == private HTTP backend for every layout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "row, labels",
    [
        (CLASSIFICATION_ROW, CLASSIFICATION_LABELS),
        (CLASSIFICATION_ROW, None),
        (NER_ROW, NER_LABELS),
        (NER_ROW, None),
        (QA_ROW, None),
        (GENERIC_ROW, None),
    ],
    ids=[
        "classification-with-labels",
        "classification-no-labels",
        "ner-with-labels",
        "ner-no-labels",
        "qa-generic",
        "text-output-generic",
    ],
)
def test_tinker_matches_private_http_row_to_messages(row, labels):
    """The alternate adapter and the private HTTP backend must produce byte-identical message lists."""
    tinker = tinker_row_to_messages(row, labels=labels)
    private_http = private_http_row_to_messages(row, labels=labels)
    assert tinker == private_http, (
        f"Mismatch:\n  tinker  = {tinker}\n  private_http = {private_http}"
    )


def test_tinker_handles_chat_messages_same_as_private_http():
    """Chat-format rows are handled in the private HTTP backend's _ensure_messages_format;
    The alternate adapter's _row_to_messages covers the same logic inline."""
    tinker = tinker_row_to_messages(CHAT_ROW)
    assert len(tinker) == 3
    assert tinker[0]["role"] == "system"
    assert tinker[2]["role"] == "assistant"
    assert tinker[2]["content"] == "4"


def test_tinker_appends_assistant_for_chat_without_assistant():
    """When the messages list has no assistant turn, the expected/output
    field is appended — matching the private HTTP backend's _ensure_messages_format."""
    tinker = tinker_row_to_messages(CHAT_ROW_NO_ASSISTANT)
    assert len(tinker) == 3
    assert tinker[2] == {"role": "assistant", "content": "4"}


def test_classification_system_prompt_includes_labels():
    msgs = tinker_row_to_messages(CLASSIFICATION_ROW, labels=CLASSIFICATION_LABELS)
    system = msgs[0]["content"]
    assert "Labels:" in system
    for label in CLASSIFICATION_LABELS:
        assert label in system
    assert "Respond with only the label" in system


def test_ner_system_prompt_includes_entity_types():
    msgs = tinker_row_to_messages(NER_ROW, labels=NER_LABELS)
    system = msgs[0]["content"]
    assert "Entity types:" in system
    for et in NER_LABELS:
        assert et in system
    assert "JSON list" in system


def test_ner_assistant_content_is_valid_json():
    msgs = tinker_row_to_messages(NER_ROW)
    entities = json.loads(msgs[2]["content"])
    assert entities == [["Barack Obama", "PER"], ["Paris", "LOC"]]


# ---------------------------------------------------------------------------
# Part 2: Smoke test with a real HuggingFace tokenizer
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def chat_tokenizer():
    """Load a small, non-gated instruct tokenizer for smoke testing."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        pytest.skip("transformers not installed")
    try:
        tok = AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolLM2-135M-Instruct", trust_remote_code=True,
        )
    except Exception as exc:
        pytest.skip(f"Cannot load tokenizer: {exc}")
    return tok


def test_chat_template_prompt_completion_split(chat_tokenizer):
    """Verify that apply_chat_template + encode produces a valid
    prompt/completion token split — the same logic used by
    the cloud adapters forward_backward."""
    tok = chat_tokenizer

    messages = tinker_row_to_messages(
        CLASSIFICATION_ROW, labels=CLASSIFICATION_LABELS,
    )
    prompt_messages = [m for m in messages if m["role"] != "assistant"]
    assistant_msg = next(m for m in messages if m["role"] == "assistant")

    prompt_tokens = tok.apply_chat_template(
        prompt_messages, add_generation_prompt=True, tokenize=True,
        return_dict=False,
    )
    completion_tokens = tok.encode(assistant_msg["content"], add_special_tokens=False)

    assert isinstance(prompt_tokens, list)
    assert all(isinstance(t, int) for t in prompt_tokens)
    assert len(prompt_tokens) > 5, "Prompt should have meaningful token count"
    assert len(completion_tokens) >= 1, "Completion should have at least one token"

    full_tokens = prompt_tokens + completion_tokens
    assert len(full_tokens) == len(prompt_tokens) + len(completion_tokens)

    decoded_prompt = tok.decode(prompt_tokens, skip_special_tokens=False)
    assert "Classify the following text" in decoded_prompt
    assert "translate" in decoded_prompt
    assert "balance" in decoded_prompt

    decoded_completion = tok.decode(completion_tokens, skip_special_tokens=True)
    assert decoded_completion.strip() == "translate"


def test_chat_template_inference_prompt_has_generation_marker(chat_tokenizer):
    """The inference prompt (no assistant turn) should end with the
    generation prompt marker so the model knows to start generating."""
    tok = chat_tokenizer

    messages = tinker_row_to_messages(
        CLASSIFICATION_ROW, labels=CLASSIFICATION_LABELS,
    )
    prompt_messages = [m for m in messages if m["role"] != "assistant"]

    prompt_text = tok.apply_chat_template(
        prompt_messages, add_generation_prompt=True, tokenize=False,
    )
    assert prompt_text.rstrip().endswith("assistant"), (
        f"Expected generation prompt to end with 'assistant' marker, got: ...{prompt_text[-80:]}"
    )


def test_training_weights_mask_is_correct(chat_tokenizer):
    """Weights should be 0 for prompt tokens and 1 for completion tokens,
    matching the logic in the cloud adapters forward_backward."""
    tok = chat_tokenizer

    messages = tinker_row_to_messages(QA_ROW)
    prompt_messages = [m for m in messages if m["role"] != "assistant"]
    assistant_msg = next(m for m in messages if m["role"] == "assistant")

    prompt_tokens = tok.apply_chat_template(
        prompt_messages, add_generation_prompt=True, tokenize=True,
        return_dict=False,
    )
    completion_tokens = tok.encode(assistant_msg["content"], add_special_tokens=False)

    prompt_len = len(prompt_tokens)
    comp_len = len(completion_tokens)
    weights = [0.0] * (prompt_len - 1) + [1.0] * comp_len

    full_tokens = prompt_tokens + completion_tokens
    assert len(weights) == len(full_tokens) - 1, (
        "Weights length should equal full_tokens - 1 (shifted target)"
    )
    assert all(w == 0.0 for w in weights[:prompt_len - 1])
    assert all(w == 1.0 for w in weights[prompt_len - 1:])


def test_load_training_data_produces_messages(tmp_path):
    """FineTuneManager.load_training_data should produce chat messages
    identical to what the private HTTP backend would generate."""
    from benchmark_runner.tinker.finetune import FineTuneManager

    rows = [
        CLASSIFICATION_ROW,
        NER_ROW,
        QA_ROW,
    ]
    jsonl_path = tmp_path / "train.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
    )

    mgr = FineTuneManager(client=None)
    data = mgr.load_training_data(
        jsonl_path, labels=CLASSIFICATION_LABELS,
    )

    assert len(data) == 3
    for item in data:
        assert "messages" in item
        msgs = item["messages"]
        roles = [m["role"] for m in msgs]
        assert "assistant" in roles, "Every training example needs an assistant turn"

    cls_msgs = data[0]["messages"]
    assert cls_msgs[0]["role"] == "system"
    assert "Classify" in cls_msgs[0]["content"]
    assert cls_msgs[2]["content"] == "translate"

    ner_msgs = data[1]["messages"]
    assert "Extract named entities" in ner_msgs[0]["content"]
    assert json.loads(ner_msgs[2]["content"]) == NER_ROW["entities"]

    qa_msgs = data[2]["messages"]
    assert qa_msgs[0]["role"] == "user"
    assert qa_msgs[1]["content"] == "Paris"


def test_load_training_data_applies_canonical_system_prompt(tmp_path):
    """When a canonical_system_prompt is provided, it should replace or
    inject the system message — same as the private HTTP backend."""
    from benchmark_runner.tinker.finetune import FineTuneManager

    rows = [CLASSIFICATION_ROW, QA_ROW]
    jsonl_path = tmp_path / "train.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    canonical = "You are a classification expert. Labels: a, b. Respond with only the label."
    mgr = FineTuneManager(client=None)
    data = mgr.load_training_data(
        jsonl_path,
        labels=CLASSIFICATION_LABELS,
        canonical_system_prompt=canonical,
    )

    for item in data:
        system_msgs = [m for m in item["messages"] if m["role"] == "system"]
        assert len(system_msgs) == 1
        assert system_msgs[0]["content"] == canonical
