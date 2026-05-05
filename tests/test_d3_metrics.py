import json

from benchmark_runner.eval.d3_metrics import (
    _aggregate_dependability,
    _estimate_entropy_from_topk,
    _prepare_example,
)
from benchmark_runner.eval.distribution import _vendi_score
from benchmark_runner.eval.evaluator import EvaluationResult
from benchmark_runner.eval.metrics import MetricResult
from benchmark_runner.report.render import ReportRenderer


def test_prepare_example_handles_messages_and_ner_rows():
    message_example = _prepare_example(
        {
            "id": "chat-1",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"},
            ],
        },
        task_type="generation",
        source_index=0,
    )
    assert message_example.sample_id == "chat-1"
    assert "System:" in message_example.input_text
    assert "User:" in message_example.input_text
    assert message_example.output_text == "4"

    ner_example = _prepare_example(
        {
            "id": "ner-1",
            "text": "Barack Obama visited Paris.",
            "entities": [["Barack Obama", "PER"], ["Paris", "LOC"]],
        },
        task_type="ner",
        source_index=1,
    )
    assert ner_example.input_text == "Barack Obama visited Paris."
    assert json.loads(ner_example.output_text) == [["Barack Obama", "PER"], ["Paris", "LOC"]]


def test_entropy_estimate_and_dependability_aggregation_are_stable():
    entropy = _estimate_entropy_from_topk([(1, -0.1), (2, -2.0), (3, -3.0)], vocab_size=100)
    assert entropy > 0

    aggregated = _aggregate_dependability(
        [
            {"score": 5},
            {"score": 4},
            {"score": 4},
        ],
        judge_model="gpt-4.1-mini",
    )
    assert aggregated["mean_judge_score"] == 4.333333
    assert aggregated["score_distribution"] == {"1": 0, "2": 0, "3": 0, "4": 2, "5": 1}


def test_vendi_score_is_positive_for_nonempty_embeddings():
    import numpy as np

    score = _vendi_score(
        np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    assert score > 1.0


def test_report_renderer_includes_d3_metrics_in_html_and_summary(tmp_path, monkeypatch):
    renderer = ReportRenderer(tmp_path)
    monkeypatch.setattr(renderer, "_generate_charts", lambda results, baseline_name: {})
    monkeypatch.setattr(renderer, "_generate_comparison_matrix", lambda results: "")

    result = EvaluationResult(
        dataset_name="synthetic_a",
        model_id="model-1",
        metrics={"accuracy": MetricResult(name="accuracy", value=0.75)},
        overall_score=0.75,
        n_examples=10,
        n_errors=0,
        total_tokens=123,
        total_latency_ms=456.0,
        failure_samples=[],
    )
    d3_metrics = {
        "reference_dataset": {"name": "banking77:train"},
        "config": {
            "embedding_model": "text-embedding-3-small",
            "judge_model": "gpt-4.1-mini",
        },
        "datasets": {
            "synthetic_a": {
                "row_count": 100,
                "diversity": {
                    "max_min_distance": 0.42,
                    "mean_min_distance": 0.17,
                    "vendi_score": 23.5,
                    "p90_min_distance": 0.31,
                    "reference_count": 500,
                    "candidate_sampling": {"sampled_count": 100},
                },
                "difficulty": {
                    "mean_upd": 0.28,
                    "mean_entropy": 1.91,
                    "median_upd": 0.25,
                    "median_entropy": 1.83,
                    "sample_count": 50,
                },
                "dependability": {
                    "mean_judge_score": 4.2,
                    "median_judge_score": 4.0,
                    "sample_count": 50,
                    "score_distribution": {"1": 0, "2": 1, "3": 4, "4": 28, "5": 17},
                },
            }
        },
    }

    report_path = renderer.render(
        results=[result],
        metadata={"target_model": "test-model", "max_eval_examples": 10, "seed": 42},
        d3_metrics=d3_metrics,
    )

    html = report_path.read_text(encoding="utf-8")
    assert "D3 Dataset Quality" in html
    assert "synthetic_a" in html
    assert "23.5000" in html
    assert "4.2000" in html

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["d3_metrics"]["datasets"]["synthetic_a"]["difficulty"]["mean_upd"] == 0.28
