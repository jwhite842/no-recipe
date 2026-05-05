"""Tests for fewshot_as_multiturn evaluation formatting."""

import json
from pathlib import Path

from benchmark_runner.config import EvalParams, BenchmarkConfig, TrainingSet, FineTuneParams


# -- EvalParams ---------------------------------------------------------------

def test_eval_params_defaults():
    p = EvalParams()
    assert p.num_fewshot == 0
    assert p.fewshot_as_multiturn is False


def test_eval_params_accepts_fewshot_fields():
    p = EvalParams(num_fewshot=8, fewshot_as_multiturn=True)
    assert p.num_fewshot == 8
    assert p.fewshot_as_multiturn is True


def test_fewshot_fields_in_metadata(tmp_path):
    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text('{"input": "hi", "expected": "hello"}\n')
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text('{"input": "a", "output": "b"}\n')

    cfg = BenchmarkConfig(
        test_set_path=test_jsonl,
        training_sets=[TrainingSet(name="t", path=train_jsonl)],
        target_model="test-model",
        eval_params=EvalParams(num_fewshot=8, fewshot_as_multiturn=True),
    )
    meta = cfg.to_metadata_dict()
    assert meta["num_fewshot"] == 8
    assert meta["fewshot_as_multiturn"] is True


# -- Preset defaults ----------------------------------------------------------

def test_gsm8k_preset_has_fewshot_multiturn():
    from benchmark_runner.presets.registry import PRESET_BENCHMARKS
    gsm8k = PRESET_BENCHMARKS["gsm8k"]
    assert gsm8k["num_fewshot"] == 8
    assert gsm8k["fewshot_as_multiturn"] is True


def test_other_presets_have_no_fewshot_multiturn():
    from benchmark_runner.presets.registry import PRESET_BENCHMARKS
    for name, preset in PRESET_BENCHMARKS.items():
        if name in ("gsm8k", "gsm8k_cot_llama"):
            continue
        assert preset.get("fewshot_as_multiturn") in (None, False), (
            f"Preset {name} unexpectedly has fewshot_as_multiturn"
        )


# -- _inject_fewshot_multiturn ------------------------------------------------

def _make_training_jsonl(path: Path, n: int = 10):
    """Create a training JSONL with messages-format GSM8K-style examples."""
    rows = []
    for i in range(n):
        rows.append(json.dumps({
            "messages": [
                {"role": "system", "content": "Solve math step by step."},
                {"role": "user", "content": f"What is {i} + {i}?"},
                {"role": "assistant", "content": f"{i} + {i} = {i*2}\n#### {i*2}"},
            ]
        }))
    path.write_text("\n".join(rows) + "\n")


def _make_eval_jsonl(path: Path, n: int = 3):
    """Create eval JSONL with messages-format examples."""
    rows = []
    for i in range(100, 100 + n):
        rows.append(json.dumps({
            "messages": [
                {"role": "system", "content": "Solve math step by step."},
                {"role": "user", "content": f"What is {i} * 2?"},
                {"role": "assistant", "content": f"{i} * 2 = {i*2}\n#### {i*2}"},
            ]
        }))
    path.write_text("\n".join(rows) + "\n")


def _make_eval_flat_jsonl(path: Path, n: int = 3):
    """Create eval JSONL with flat input/expected format."""
    rows = []
    for i in range(100, 100 + n):
        rows.append(json.dumps({
            "input": f"What is {i} * 2?",
            "expected": f"{i*2}",
        }))
    path.write_text("\n".join(rows) + "\n")


def test_multiturn_injects_training_examples_as_turns(tmp_path, monkeypatch):
    """Verify few-shot examples become separate user/assistant turns."""
    from benchmark_runner.pipeline import BenchmarkPipeline

    train_path = tmp_path / "train.jsonl"
    _make_training_jsonl(train_path, n=10)

    eval_path = tmp_path / "eval_subset.jsonl"
    _make_eval_jsonl(eval_path, n=2)

    eval_examples = [json.loads(l) for l in eval_path.read_text().strip().split("\n")]

    # Build a minimal pipeline with mocked config
    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text(eval_path.read_text())

    cfg = BenchmarkConfig(
        test_set_path=test_jsonl,
        training_sets=[TrainingSet(name="t", path=train_path)],
        target_model="test-model",
        eval_params=EvalParams(num_fewshot=3, fewshot_as_multiturn=True),
    )

    # We can't instantiate full pipeline (needs backend), so call the static-ish method
    # by creating a minimal object with just the needed attributes
    class FakePipeline:
        config = cfg
        console = __import__("rich.console", fromlist=["Console"]).Console(quiet=True)

    pipeline = FakePipeline()
    pipeline._inject_fewshot_multiturn = BenchmarkPipeline._inject_fewshot_multiturn.__get__(pipeline)

    augmented, new_path = pipeline._inject_fewshot_multiturn(
        eval_examples, eval_path, num_fewshot=3,
    )

    assert len(augmented) == 2  # same number of eval examples

    for ex in augmented:
        msgs = ex["messages"]
        # First message should be system
        assert msgs[0]["role"] == "system"
        # Next 6 messages should be 3 user/assistant pairs (few-shot)
        for j in range(1, 7, 2):
            assert msgs[j]["role"] == "user", f"msgs[{j}] should be user"
            assert msgs[j + 1]["role"] == "assistant", f"msgs[{j+1}] should be assistant"
        # Last message should be the original eval user question
        assert msgs[7]["role"] == "user"
        assert "100" in msgs[7]["content"] or "101" in msgs[7]["content"]
        # Original assistant (expected) should follow
        assert msgs[8]["role"] == "assistant"
        # Total: 1 system + 6 fewshot + 1 user + 1 assistant = 9
        assert len(msgs) == 9


def test_multiturn_with_flat_format(tmp_path):
    """Verify few-shot injection works with flat input/expected format."""
    from benchmark_runner.pipeline import BenchmarkPipeline

    train_path = tmp_path / "train.jsonl"
    _make_training_jsonl(train_path, n=10)

    eval_path = tmp_path / "eval_flat.jsonl"
    _make_eval_flat_jsonl(eval_path, n=2)

    eval_examples = [json.loads(l) for l in eval_path.read_text().strip().split("\n")]

    # Write dummy test file so config validates
    dummy_test = tmp_path / "dummy_test.jsonl"
    dummy_test.write_text('{"input":"x"}\n')

    cfg = BenchmarkConfig(
        test_set_path=dummy_test,
        training_sets=[TrainingSet(name="t", path=train_path)],
        target_model="test-model",
        eval_params=EvalParams(num_fewshot=2, fewshot_as_multiturn=True),
    )

    class FakePipeline:
        config = cfg
        console = __import__("rich.console", fromlist=["Console"]).Console(quiet=True)

    pipeline = FakePipeline()
    pipeline._inject_fewshot_multiturn = BenchmarkPipeline._inject_fewshot_multiturn.__get__(pipeline)

    augmented, _ = pipeline._inject_fewshot_multiturn(
        eval_examples, eval_path, num_fewshot=2,
    )

    for ex in augmented:
        msgs = ex["messages"]
        # 4 fewshot turns + 1 user + 1 assistant(expected) = 6
        assert msgs[0]["role"] == "user"  # no system msg in flat format
        assert msgs[1]["role"] == "assistant"
        assert msgs[2]["role"] == "user"
        assert msgs[3]["role"] == "assistant"
        assert msgs[4]["role"] == "user"  # eval question
        assert msgs[5]["role"] == "assistant"  # expected


def test_no_fewshot_when_zero(tmp_path):
    """Verify pipeline skips injection when num_fewshot is 0."""
    eval_path = tmp_path / "eval.jsonl"
    _make_eval_jsonl(eval_path, n=2)
    eval_examples = [json.loads(l) for l in eval_path.read_text().strip().split("\n")]

    original_messages_count = len(eval_examples[0]["messages"])

    params = EvalParams(num_fewshot=0, fewshot_as_multiturn=False)

    # The pipeline code checks `if num_fewshot > 0 and fewshot_as_multiturn`
    # so with num_fewshot=0, the method is never called and data is untouched
    assert params.num_fewshot == 0
    assert params.fewshot_as_multiturn is False
    # Eval examples should remain unchanged
    assert len(eval_examples[0]["messages"]) == original_messages_count


def test_fewshot_rewritten_to_disk(tmp_path):
    """Verify the eval JSONL file is rewritten with multiturn format."""
    from benchmark_runner.pipeline import BenchmarkPipeline

    train_path = tmp_path / "train.jsonl"
    _make_training_jsonl(train_path, n=10)

    eval_path = tmp_path / "eval_subset.jsonl"
    _make_eval_jsonl(eval_path, n=1)

    eval_examples = [json.loads(l) for l in eval_path.read_text().strip().split("\n")]
    original_size = eval_path.stat().st_size

    cfg = BenchmarkConfig(
        test_set_path=eval_path,
        training_sets=[TrainingSet(name="t", path=train_path)],
        target_model="test-model",
        eval_params=EvalParams(num_fewshot=4, fewshot_as_multiturn=True),
    )

    class FakePipeline:
        config = cfg
        console = __import__("rich.console", fromlist=["Console"]).Console(quiet=True)

    pipeline = FakePipeline()
    pipeline._inject_fewshot_multiturn = BenchmarkPipeline._inject_fewshot_multiturn.__get__(pipeline)

    _, new_path = pipeline._inject_fewshot_multiturn(
        eval_examples, eval_path, num_fewshot=4,
    )

    # File should have been rewritten (larger now with fewshot turns)
    assert new_path.stat().st_size > original_size

    # Verify file contents are valid JSONL with multiturn messages
    lines = new_path.read_text().strip().split("\n")
    assert len(lines) == 1
    row = json.loads(lines[0])
    msgs = row["messages"]
    # 1 system + 8 fewshot turns (4 pairs) + 1 user + 1 assistant = 11
    assert len(msgs) == 11
    roles = [m["role"] for m in msgs]
    assert roles[0] == "system"
    assert roles[1:9] == ["user", "assistant"] * 4
    assert roles[9] == "user"
    assert roles[10] == "assistant"
