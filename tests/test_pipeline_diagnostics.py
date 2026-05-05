import json

from benchmark_runner.eval.evaluator import EvaluationResult
from benchmark_runner.eval.metrics import MetricResult
from benchmark_runner.report.render import ReportRenderer


def test_report_renderer_includes_post_training_diagnostics(tmp_path, monkeypatch):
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

    diagnostics = {
        "training": {
            "synthetic_a": {
                "backend": "tinker",
                "final_loss": 0.321,
                "best_val_loss": 0.287,
                "best_epoch": 7,
                "note": "Validation loss comes from early-stopping metadata.",
            }
        },
        "correctness_likelihood": {
            "synthetic_a": {
                "status": "available",
                "mean_score_correct": -0.42,
                "mean_score_incorrect": -1.17,
                "spearman_rho": 0.51,
                "score_label": "mean_logprob_per_token",
                "note": "Computed on held-out eval examples.",
            },
            "__base__": {
                "status": "unavailable",
                "note": "private HTTP server-side evaluation does not expose per-example token likelihoods.",
            },
        },
    }

    report_path = renderer.render(
        results=[result],
        metadata={"target_model": "test-model", "max_eval_examples": 10, "seed": 42},
        post_training_diagnostics=diagnostics,
    )

    html = report_path.read_text(encoding="utf-8")
    assert "Post-Training Diagnostics" in html
    assert "0.3210" in html
    assert "0.2870" in html
    assert "0.5100" in html
    assert "unavailable" in html

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["post_training_diagnostics"]["training"]["synthetic_a"]["best_epoch"] == 7
    assert summary["post_training_diagnostics"]["correctness_likelihood"]["synthetic_a"]["status"] == "available"
