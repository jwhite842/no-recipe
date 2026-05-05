"""HTML report generation with interactive charts and tables."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from ..eval.evaluator import EvaluationResult
from ..eval.metrics import MetricResult


def _detect_variant(dataset_name: str) -> str:
    """Infer variant type from dataset name conventions."""
    if dataset_name == "__base__":
        return "base"
    return "trained"


class ReportRenderer:
    """
    Renders evaluation results into an interactive HTML report.
    
    Features:
    - Leaderboard table with sortable columns
    - Interactive Plotly charts
    - Comparison matrix heatmap
    - Failure mode diagnostics
    """
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Use inline template since we're creating the package
        self._template = None
    
    def render(
        self,
        results: list[EvaluationResult],
        metadata: dict[str, Any],
        baseline_name: str | None = None,
        distribution_results: dict[str, Any] | None = None,
        d3_metrics: dict[str, Any] | None = None,
        post_training_diagnostics: dict[str, Any] | None = None,
    ) -> Path:
        """
        Render evaluation results to HTML report.
        
        Args:
            results: List of EvaluationResult for each dataset
            metadata: Run metadata (model, params, etc.)
            baseline_name: Optional baseline dataset for comparisons
            distribution_results: Optional pairwise distribution comparison dicts
            
        Returns:
            Path to generated report.html
        """
        # Build data structures for template
        leaderboard_data = self._build_leaderboard(results)
        charts_html = self._generate_charts(results, baseline_name)
        # Skip cross-dataset comparison matrix when no baseline is set
        matrix_html = self._generate_comparison_matrix(results) if baseline_name else ""
        failure_samples = self._collect_failure_samples(results)
        distribution_html = self._render_distribution_section(distribution_results)
        d3_html = self._render_d3_section(d3_metrics)
        post_training_html = self._render_post_training_diagnostics(post_training_diagnostics)
        
        # Add timestamp
        metadata["timestamp"] = datetime.now().isoformat()
        metadata["n_datasets"] = len(results)
        
        # Render HTML
        html = self._render_template(
            leaderboard=leaderboard_data,
            charts=charts_html,
            matrix=matrix_html,
            failures=failure_samples,
            metadata=metadata,
            distribution_html=distribution_html,
            d3_html=d3_html,
            post_training_html=post_training_html,
        )
        
        # Write output
        report_path = self.output_dir / "report.html"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html)
        
        # Also save summary JSON
        summary_path = self.output_dir / "summary.json"
        summary = {
            "metadata": metadata,
            "results": [r.to_dict() for r in results],
            "leaderboard": leaderboard_data,
        }
        if distribution_results:
            summary["distribution"] = distribution_results
        if d3_metrics:
            summary["d3_metrics"] = d3_metrics
        if post_training_diagnostics:
            summary["post_training_diagnostics"] = post_training_diagnostics
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        
        return report_path
    
    def _build_leaderboard(self, results: list[EvaluationResult]) -> list[dict[str, Any]]:
        """Build leaderboard data from results."""
        rows = []
        
        for r in results:
            variant = _detect_variant(r.dataset_name)
            row = {
                "dataset": r.dataset_name,
                "variant": variant,
                "overall_score": round(r.overall_score or 0, 4),
                "n_examples": r.n_examples,
                "n_errors": r.n_errors,
                "total_tokens": r.total_tokens,
                "avg_latency_ms": round((r.total_latency_ms or 0) / r.n_examples, 1) if r.n_examples > 0 else 0,
            }
            
            # Add individual metrics
            for name, metric in r.metrics.items():
                if name not in ("length_stats", "latency_stats"):
                    row[name] = round(metric.value, 4) if metric.value is not None else 0.0
                    if metric.ci_lower is not None:
                        row[f"{name}_ci"] = f"[{metric.ci_lower:.3f}, {metric.ci_upper:.3f}]"
            
            rows.append(row)
        
        # Sort by overall score descending
        rows.sort(key=lambda x: x["overall_score"], reverse=True)
        
        # Add rank
        for i, row in enumerate(rows):
            row["rank"] = i + 1
        
        return rows
    
    def _generate_charts(
        self,
        results: list[EvaluationResult],
        baseline_name: str | None,
    ) -> dict[str, str]:
        """Generate Plotly chart HTML."""
        import plotly.graph_objects as go
        import plotly.express as px
        
        charts = {}
        
        # Sort results by overall score for consistent ordering
        sorted_results = sorted(results, key=lambda x: x.overall_score or 0, reverse=True)
        dataset_names = [r.dataset_name for r in sorted_results]
        
        # Color palette - vibrant and distinct
        colors = px.colors.qualitative.Bold
        
        # 1. Overall Score Bar Chart with Error Bars
        scores = [r.overall_score or 0 for r in sorted_results]
        
        # Get CI if available from exact_match or compute simple estimate
        error_lower = []
        error_upper = []
        for r in sorted_results:
            if "exact_match" in r.metrics and r.metrics["exact_match"].ci_lower is not None:
                em = r.metrics["exact_match"]
                s = r.overall_score or 0
                error_lower.append(s - em.ci_lower * 0.5)
                error_upper.append(em.ci_upper * 0.5)
            else:
                error_lower.append(0)
                error_upper.append(0)
        
        fig_scores = go.Figure()
        fig_scores.add_trace(go.Bar(
            x=dataset_names,
            y=scores,
            error_y=dict(
                type='data',
                symmetric=False,
                array=error_upper,
                arrayminus=error_lower,
                color='rgba(0,0,0,0.3)',
            ),
            marker_color=[colors[i % len(colors)] for i in range(len(dataset_names))],
            text=[f"{s:.3f}" for s in scores],
            textposition='outside',
        ))
        fig_scores.update_layout(
            title="Overall Score by Dataset",
            xaxis_title="Dataset",
            yaxis_title="Overall Score",
            yaxis_range=[0, max(scores) * 1.15] if scores else [0, 1],
            template="plotly_white",
            font=dict(family="Inter, sans-serif"),
        )
        charts["overall_scores"] = fig_scores.to_html(full_html=False, include_plotlyjs=False)
        
        # 2. Metric Breakdown Grouped Bar Chart
        metric_names = []
        for r in sorted_results:
            for name in r.metrics.keys():
                if name not in ("length_stats", "latency_stats") and name not in metric_names:
                    metric_names.append(name)
        
        fig_metrics = go.Figure()
        for i, r in enumerate(sorted_results):
            values = [r.metrics.get(m, MetricResult(m, 0)).value for m in metric_names]
            fig_metrics.add_trace(go.Bar(
                name=r.dataset_name,
                x=metric_names,
                y=values,
                marker_color=colors[i % len(colors)],
            ))
        
        fig_metrics.update_layout(
            title="Metric Breakdown by Dataset",
            xaxis_title="Metric",
            yaxis_title="Value",
            barmode="group",
            template="plotly_white",
            font=dict(family="Inter, sans-serif"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        charts["metric_breakdown"] = fig_metrics.to_html(full_html=False, include_plotlyjs=False)
        
        # 3. Radar Chart for Multi-metric Comparison
        if len(metric_names) >= 3:
            fig_radar = go.Figure()
            
            for i, r in enumerate(sorted_results):
                values = [r.metrics.get(m, MetricResult(m, 0)).value for m in metric_names]
                values.append(values[0])  # Close the polygon
                
                fig_radar.add_trace(go.Scatterpolar(
                    r=values,
                    theta=metric_names + [metric_names[0]],
                    fill='toself',
                    name=r.dataset_name,
                    line=dict(color=colors[i % len(colors)]),
                    opacity=0.7,
                ))
            
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                title="Multi-metric Comparison (Radar)",
                template="plotly_white",
                font=dict(family="Inter, sans-serif"),
            )
            charts["radar"] = fig_radar.to_html(full_html=False, include_plotlyjs=False)
        
        # 4. Latency vs Performance Scatter
        if all("latency_stats" in r.metrics for r in results):
            latencies = [r.metrics["latency_stats"].details.get("mean_ms", 0) for r in sorted_results]
            
            fig_scatter = go.Figure()
            fig_scatter.add_trace(go.Scatter(
                x=latencies,
                y=scores,
                mode='markers+text',
                text=dataset_names,
                textposition='top center',
                marker=dict(
                    size=15,
                    color=[colors[i % len(colors)] for i in range(len(dataset_names))],
                ),
            ))
            fig_scatter.update_layout(
                title="Performance vs Latency",
                xaxis_title="Mean Latency (ms)",
                yaxis_title="Overall Score",
                template="plotly_white",
                font=dict(family="Inter, sans-serif"),
            )
            charts["perf_vs_latency"] = fig_scatter.to_html(full_html=False, include_plotlyjs=False)
        
        # 5. Token Usage Bar Chart
        tokens = [r.total_tokens for r in sorted_results]
        fig_tokens = go.Figure()
        fig_tokens.add_trace(go.Bar(
            x=dataset_names,
            y=tokens,
            marker_color=[colors[i % len(colors)] for i in range(len(dataset_names))],
            text=[f"{t:,}" for t in tokens],
            textposition='outside',
        ))
        fig_tokens.update_layout(
            title="Total Token Usage by Dataset",
            xaxis_title="Dataset",
            yaxis_title="Total Tokens",
            template="plotly_white",
            font=dict(family="Inter, sans-serif"),
        )
        charts["token_usage"] = fig_tokens.to_html(full_html=False, include_plotlyjs=False)
        
        return charts
    
    def _generate_comparison_matrix(self, results: list[EvaluationResult]) -> str:
        """Generate comparison matrix heatmap."""
        import plotly.graph_objects as go
        import plotly.express as px
        
        if len(results) < 2:
            return ""
        
        dataset_names = [r.dataset_name for r in results]
        metric_names = []
        for r in results:
            for name in r.metrics.keys():
                if name not in ("length_stats", "latency_stats") and name not in metric_names:
                    metric_names.append(name)
        
        # Build matrix of z-scores
        matrix = []
        for r in results:
            row = []
            for m in metric_names:
                if m in r.metrics:
                    row.append(r.metrics[m].value)
                else:
                    row.append(0)
            matrix.append(row)
        
        matrix = np.array(matrix)
        
        # Compute z-scores per metric (column)
        with np.errstate(divide='ignore', invalid='ignore'):
            means = matrix.mean(axis=0)
            stds = matrix.std(axis=0)
            z_matrix = np.where(stds > 0, (matrix - means) / stds, 0)
        
        fig = go.Figure(data=go.Heatmap(
            z=z_matrix,
            x=metric_names,
            y=dataset_names,
            colorscale='RdYlGn',
            zmid=0,
            text=np.round(matrix, 3),
            texttemplate="%{text}",
            hovertemplate="Dataset: %{y}<br>Metric: %{x}<br>Value: %{text}<br>Z-score: %{z:.2f}<extra></extra>",
        ))
        
        fig.update_layout(
            title="Comparison Matrix (Z-scores, actual values shown)",
            xaxis_title="Metric",
            yaxis_title="Dataset",
            template="plotly_white",
            font=dict(family="Inter, sans-serif"),
        )
        
        return fig.to_html(full_html=False, include_plotlyjs=False)
    
    def _collect_failure_samples(self, results: list[EvaluationResult]) -> dict[str, list[dict]]:
        """Collect failure samples from each dataset."""
        return {r.dataset_name: r.failure_samples for r in results}
    
    def _render_distribution_section(self, distribution_results: dict[str, Any] | None) -> str:
        """Build HTML for the distribution analysis section.

        Handles both the new ``{"per_dataset": ..., "pairwise": ...}`` format
        and the legacy flat ``{pair_name: metrics}`` format.
        """
        if not distribution_results:
            return ""

        per_dataset: dict[str, Any] = distribution_results.get("per_dataset", {})
        pairwise: dict[str, Any] = distribution_results.get("pairwise", {})

        # Legacy flat format: no "per_dataset" key means all entries are pairwise
        if not per_dataset and not pairwise:
            pairwise = distribution_results

        parts: list[str] = ['<section id="distribution">', '<h2>Distribution Analysis</h2>']

        # --- Per-dataset stats table ---
        if per_dataset:
            ds_rows: list[str] = []
            for name, stats in per_dataset.items():
                tl = stats.get("word_count", {})
                vocab = stats.get("vocabulary", {})
                ds_rows.append(
                    f"<tr><td>{name}</td>"
                    f"<td>{stats.get('count', '-')}</td>"
                    f"<td>{tl.get('mean', '-')}</td>"
                    f"<td>{tl.get('median', '-')}</td>"
                    f"<td>{tl.get('std', '-')}</td>"
                    f"<td>{vocab.get('unique_tokens', '-')}</td>"
                    f"<td>{vocab.get('ttr', '-')}</td></tr>"
                )
            parts.append(
                '<h3>Per-Dataset Statistics</h3>'
                '<div class="card"><table><thead><tr>'
                '<th>Dataset</th><th>Samples</th>'
                '<th>Mean Words</th><th>Median Words</th><th>Std Words</th>'
                '<th>Unique Tokens</th><th>TTR</th>'
                '</tr></thead><tbody>'
                + "\n".join(ds_rows)
                + '</tbody></table></div>'
            )

            # Label / entity distribution details (one card per dataset)
            detail_blocks: list[str] = []
            for name, stats in per_dataset.items():
                detail_parts = [f"<h4>{name}</h4>"]
                label_dist = stats.get("label_distribution")
                ent_dist = stats.get("entity_type_distribution")
                if label_dist:
                    detail_parts.append("<p><strong>Label distribution:</strong></p><ul>")
                    for lbl, cnt in label_dist.items():
                        detail_parts.append(f"<li>{lbl}: {cnt}</li>")
                    detail_parts.append("</ul>")
                if ent_dist:
                    detail_parts.append("<p><strong>Entity-type distribution:</strong></p><ul>")
                    for etype, cnt in ent_dist.items():
                        detail_parts.append(f"<li>{etype}: {cnt}</li>")
                    detail_parts.append("</ul>")
                    eps = stats.get("entities_per_sentence", {})
                    if eps:
                        detail_parts.append(
                            f"<p>Entities/sentence — mean: {eps.get('mean')}, median: {eps.get('median')}</p>"
                        )
                if label_dist or ent_dist:
                    detail_blocks.append(
                        '<div class="failure-card">' + "\n".join(detail_parts) + "</div>"
                    )
            if detail_blocks:
                parts.append('<div class="failures-grid">' + "\n".join(detail_blocks) + '</div>')

        # --- Pairwise comparison table ---
        if pairwise:
            pw_rows: list[str] = []
            for pair_name, metrics in pairwise.items():
                js = metrics.get("js_divergence", "-")
                ks = metrics.get("ks_test", {})
                ks_stat = ks.get("statistic", "-") if ks else "-"
                vocab = metrics.get("vocabulary", {})
                jaccard = vocab.get("jaccard_similarity", "-")
                pw_rows.append(
                    f"<tr><td>{pair_name}</td>"
                    f"<td>{js}</td>"
                    f"<td>{ks_stat}</td>"
                    f"<td>{jaccard}</td></tr>"
                )
            parts.append(
                '<h3>Pairwise Comparison (vs Real)</h3>'
                '<div class="card"><table><thead><tr>'
                '<th>Pair</th><th>JS Divergence</th><th>KS Statistic</th><th>Vocab Jaccard</th>'
                '</tr></thead><tbody>'
                + "\n".join(pw_rows)
                + '</tbody></table></div>'
            )

            # Detail cards for pairwise
            pw_detail_blocks: list[str] = []
            for pair_name, metrics in pairwise.items():
                tl = metrics.get("word_count", {})
                detail_parts = [f"<h4>{pair_name}</h4>"]
                if tl:
                    for lbl, stats_v in tl.items():
                        detail_parts.append(
                            f"<p><strong>{lbl}</strong> word count — "
                            f"mean: {stats_v.get('mean')}, median: {stats_v.get('median')}, "
                            f"std: {stats_v.get('std')}</p>"
                        )
                vocab = metrics.get("vocabulary", {})
                if vocab:
                    detail_parts.append(
                        f"<p>Vocabulary overlap: {vocab.get('overlap_count', 0)} tokens</p>"
                    )
                pw_detail_blocks.append(
                    '<div class="failure-card">' + "\n".join(detail_parts) + "</div>"
                )
            if pw_detail_blocks:
                parts.append('<div class="failures-grid">' + "\n".join(pw_detail_blocks) + '</div>')

        parts.append('</section>')
        return "\n".join(parts)

    def _render_d3_section(self, d3_metrics: dict[str, Any] | None) -> str:
        """Build HTML for the D3 dataset-quality section."""
        if not d3_metrics:
            return ""

        datasets = d3_metrics.get("datasets", {})
        if not datasets:
            return ""

        reference = d3_metrics.get("reference_dataset", {})
        config = d3_metrics.get("config", {})
        parts: list[str] = [
            '<section id="d3-metrics">',
            '<h2>D3 Dataset Quality</h2>',
            '<p style="color: var(--text-secondary);">'
            'Dataset-quality metrics computed against the benchmark train split. '
            f'Reference: {self._escape_html(str(reference.get("name", "train")))}. '
            f'Embedding model: {self._escape_html(str(config.get("embedding_model", "N/A")))}. '
            f'Judge model: {self._escape_html(str(config.get("judge_model", "N/A")))}.'
            '</p>',
        ]

        rows: list[str] = []
        for dataset_name, metrics in datasets.items():
            diversity = metrics.get("diversity", {})
            difficulty = metrics.get("difficulty", {})
            dependability = metrics.get("dependability", {})
            rows.append(
                "<tr>"
                f"<td>{self._escape_html(dataset_name)}</td>"
                f"<td>{metrics.get('row_count', '-')}</td>"
                f"<td>{self._format_metric_value(diversity, 'max_min_distance')}</td>"
                f"<td>{self._format_metric_value(diversity, 'mean_min_distance')}</td>"
                f"<td>{self._format_metric_value(diversity, 'vendi_score')}</td>"
                f"<td>{self._format_metric_value(difficulty, 'mean_upd')}</td>"
                f"<td>{self._format_metric_value(difficulty, 'mean_entropy')}</td>"
                f"<td>{self._format_metric_value(dependability, 'mean_judge_score')}</td>"
                "</tr>"
            )
        parts.append(
            '<div class="card"><table><thead><tr>'
            '<th>Dataset</th><th>Rows</th><th>Diversity Max-Min</th><th>Diversity Mean-Min</th>'
            '<th>Vendi Score</th>'
            '<th>Difficulty Mean UPD</th><th>Difficulty Mean Entropy</th><th>Dependability Mean Score</th>'
            '</tr></thead><tbody>'
            + "\n".join(rows)
            + '</tbody></table></div>'
        )

        detail_cards: list[str] = []
        for dataset_name, metrics in datasets.items():
            detail_parts = [f"<h4>{self._escape_html(dataset_name)}</h4>"]
            for metric_name in (
                "diversity",
                "difficulty",
                "dependability",
            ):
                metric = metrics.get(metric_name, {})
                if metric.get("error"):
                    detail_parts.append(
                        f"<p><strong>{metric_name.title()} error:</strong> "
                        f"{self._escape_html(str(metric.get('error')))}</p>"
                    )
                    continue
                if metric_name == "diversity":
                    sampling = metric.get("candidate_sampling", {})
                    detail_parts.append(
                        "<p><strong>Diversity:</strong> "
                        f"ref sampled {metric.get('reference_count', 0)}, "
                        f"candidate sampled {sampling.get('sampled_count', metric.get('candidate_count', 0))}, "
                        f"p90 min distance {metric.get('p90_min_distance', '-')}, "
                        f"Vendi {metric.get('vendi_score', '-')}</p>"
                    )
                elif metric_name == "difficulty":
                    detail_parts.append(
                        "<p><strong>Difficulty:</strong> "
                        f"samples {metric.get('sample_count', 0)}, "
                        f"median UPD {metric.get('median_upd', '-')}, "
                        f"median entropy {metric.get('median_entropy', '-')}</p>"
                    )
                else:
                    detail_parts.append(
                        "<p><strong>Dependability:</strong> "
                        f"samples {metric.get('sample_count', 0)}, "
                        f"median judge score {metric.get('median_judge_score', '-')}, "
                        f"distribution {self._escape_html(json.dumps(metric.get('score_distribution', {})))}</p>"
                    )
            detail_cards.append('<div class="failure-card">' + "".join(detail_parts) + "</div>")

        if detail_cards:
            parts.append('<div class="failures-grid">' + "\n".join(detail_cards) + '</div>')

        parts.append('</section>')
        return "\n".join(parts)

    def _render_post_training_diagnostics(
        self,
        post_training_diagnostics: dict[str, Any] | None,
    ) -> str:
        if not post_training_diagnostics:
            return ""

        training = post_training_diagnostics.get("training", {})
        correctness = post_training_diagnostics.get("correctness_likelihood", {})
        if not training and not correctness:
            return ""

        parts: list[str] = [
            '<section id="post-training-diagnostics">',
            '<h2>Post-Training Diagnostics</h2>',
        ]

        if training:
            rows: list[str] = []
            for dataset_name, diag in training.items():
                rows.append(
                    "<tr>"
                    f"<td>{self._escape_html(dataset_name)}</td>"
                    f"<td>{self._escape_html(str(diag.get('backend', '-')))}</td>"
                    f"<td>{self._format_metric_value(diag, 'final_loss')}</td>"
                    f"<td>{self._format_metric_value(diag, 'best_val_loss')}</td>"
                    f"<td>{self._format_metric_value(diag, 'best_epoch')}</td>"
                    f"<td>{self._escape_html(str(diag.get('note', '-')))}</td>"
                    "</tr>"
                )
            parts.append(
                '<div class="card"><table><thead><tr>'
                '<th>Dataset</th><th>Backend</th><th>Final Loss</th><th>Best Val Loss</th><th>Best Epoch</th><th>Notes</th>'
                '</tr></thead><tbody>'
                + "\n".join(rows)
                + '</tbody></table></div>'
            )

        if correctness:
            rows = []
            for dataset_name, diag in correctness.items():
                rows.append(
                    "<tr>"
                    f"<td>{self._escape_html(dataset_name)}</td>"
                    f"<td>{self._escape_html(str(diag.get('status', '-')))}</td>"
                    f"<td>{self._format_metric_value(diag, 'mean_score_correct')}</td>"
                    f"<td>{self._format_metric_value(diag, 'mean_score_incorrect')}</td>"
                    f"<td>{self._format_metric_value(diag, 'spearman_rho')}</td>"
                    f"<td>{self._escape_html(str(diag.get('score_label', '-')))}</td>"
                    f"<td>{self._escape_html(str(diag.get('note', '-')))}</td>"
                    "</tr>"
                )
            parts.append(
                '<div class="card"><table><thead><tr>'
                '<th>Dataset</th><th>Status</th><th>Mean Score (Correct)</th><th>Mean Score (Incorrect)</th><th>Spearman Rho</th><th>Score Type</th><th>Notes</th>'
                '</tr></thead><tbody>'
                + "\n".join(rows)
                + '</tbody></table></div>'
            )

        parts.append('</section>')
        return "\n".join(parts)

    def _render_template(
        self,
        leaderboard: list[dict],
        charts: dict[str, str],
        matrix: str,
        failures: dict[str, list[dict]],
        metadata: dict[str, Any],
        distribution_html: str = "",
        d3_html: str = "",
        post_training_html: str = "",
    ) -> str:
        """Render the HTML template with all data."""
        
        # Get column headers from leaderboard
        columns = []
        if leaderboard:
            columns = list(leaderboard[0].keys())
            # Reorder to put rank and dataset first
            priority = ["rank", "dataset", "overall_score"]
            columns = [c for c in priority if c in columns] + [c for c in columns if c not in priority]
        
        return f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Benchmark Report - {metadata.get("target_model", "Model")}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-primary: #0d1117;
            --bg-secondary: #161b22;
            --bg-tertiary: #21262d;
            --text-primary: #e6edf3;
            --text-secondary: #8b949e;
            --accent-green: #3fb950;
            --accent-blue: #58a6ff;
            --accent-purple: #a371f7;
            --accent-yellow: #d29922;
            --accent-red: #f85149;
            --border-color: #30363d;
            --gradient-start: #1a1f35;
            --gradient-end: #0d1117;
        }}
        
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
            background: linear-gradient(135deg, var(--gradient-start) 0%, var(--gradient-end) 100%);
            color: var(--text-primary);
            min-height: 100vh;
            line-height: 1.6;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem;
        }}
        
        header {{
            text-align: center;
            padding: 3rem 0;
            border-bottom: 1px solid var(--border-color);
            margin-bottom: 3rem;
            background: radial-gradient(ellipse at top, rgba(88, 166, 255, 0.1) 0%, transparent 50%);
        }}
        
        h1 {{
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(90deg, var(--accent-blue), var(--accent-purple));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.5rem;
        }}
        
        .subtitle {{
            color: var(--text-secondary);
            font-size: 1.1rem;
        }}
        
        .metadata {{
            display: flex;
            flex-wrap: wrap;
            gap: 1rem;
            justify-content: center;
            margin-top: 1.5rem;
        }}
        
        .metadata-item {{
            background: var(--bg-secondary);
            padding: 0.5rem 1rem;
            border-radius: 8px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85rem;
            border: 1px solid var(--border-color);
        }}
        
        .metadata-item span {{
            color: var(--text-secondary);
        }}
        
        section {{
            margin-bottom: 3rem;
        }}
        
        h2 {{
            font-size: 1.5rem;
            font-weight: 600;
            margin-bottom: 1.5rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid var(--accent-purple);
            display: inline-block;
        }}
        
        .card {{
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.9rem;
        }}
        
        th, td {{
            padding: 1rem;
            text-align: left;
            border-bottom: 1px solid var(--border-color);
        }}
        
        th {{
            background: var(--bg-tertiary);
            font-weight: 600;
            color: var(--accent-blue);
            cursor: pointer;
            user-select: none;
            position: sticky;
            top: 0;
        }}
        
        th:hover {{
            background: var(--bg-primary);
        }}
        
        th::after {{
            content: ' ↕';
            opacity: 0.3;
        }}
        
        th.sorted-asc::after {{
            content: ' ↑';
            opacity: 1;
        }}
        
        th.sorted-desc::after {{
            content: ' ↓';
            opacity: 1;
        }}
        
        tr:hover {{
            background: var(--bg-tertiary);
        }}
        
        .rank-1 {{ color: var(--accent-yellow); font-weight: 600; }}
        .rank-2 {{ color: var(--text-secondary); }}
        .rank-3 {{ color: #cd7f32; }}
        
        .score-high {{ color: var(--accent-green); }}
        .score-mid {{ color: var(--accent-yellow); }}
        .score-low {{ color: var(--accent-red); }}
        
        .chart-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(600px, 1fr));
            gap: 1.5rem;
        }}
        
        .chart-card {{
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1rem;
            overflow: hidden;
        }}
        
        .chart-card > div {{
            width: 100%;
        }}
        
        .failures-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 1rem;
        }}
        
        .failure-card {{
            background: var(--bg-tertiary);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
        }}
        
        .failure-card h4 {{
            color: var(--accent-red);
            margin-bottom: 0.5rem;
        }}
        
        .failure-card pre {{
            white-space: pre-wrap;
            word-break: break-word;
            color: var(--text-secondary);
            max-height: 150px;
            overflow-y: auto;
        }}
        
        .failure-label {{
            font-size: 0.7rem;
            text-transform: uppercase;
            color: var(--text-secondary);
            margin-top: 0.5rem;
        }}
        
        .tabs {{
            display: flex;
            gap: 0.5rem;
            margin-bottom: 1rem;
        }}
        
        .tab {{
            padding: 0.5rem 1rem;
            background: var(--bg-tertiary);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            cursor: pointer;
            font-family: inherit;
            color: var(--text-secondary);
            transition: all 0.2s;
        }}
        
        .tab:hover {{
            background: var(--bg-primary);
            color: var(--text-primary);
        }}
        
        .tab.active {{
            background: var(--accent-purple);
            color: white;
            border-color: var(--accent-purple);
        }}
        
        .tab-content {{
            display: none;
        }}
        
        .tab-content.active {{
            display: block;
        }}
        
        footer {{
            text-align: center;
            padding: 2rem;
            color: var(--text-secondary);
            font-size: 0.9rem;
            border-top: 1px solid var(--border-color);
            margin-top: 3rem;
        }}
        
        @media (max-width: 768px) {{
            .chart-grid {{
                grid-template-columns: 1fr;
            }}
            
            .container {{
                padding: 1rem;
            }}
            
            h1 {{
                font-size: 1.8rem;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🏆 Benchmark Report</h1>
            <p class="subtitle">Synthetic Dataset Generator Comparison</p>
            <div class="metadata">
                <div class="metadata-item"><span>Model:</span> {metadata.get("target_model", "N/A")}</div>
                <div class="metadata-item"><span>Datasets:</span> {metadata.get("n_datasets", 0)}</div>
                <div class="metadata-item"><span>Eval Size:</span> {metadata.get("max_eval_examples", "N/A")}</div>
                <div class="metadata-item"><span>Seed:</span> {metadata.get("seed", "N/A")}</div>
                <div class="metadata-item"><span>Generated:</span> {metadata.get("timestamp", "N/A")[:19]}</div>
            </div>
        </header>
        
        <section id="leaderboard">
            <h2>📊 Leaderboard</h2>
            <div class="card" style="overflow-x: auto;">
                <table id="leaderboard-table">
                    <thead>
                        <tr>
                            {self._render_table_headers(columns)}
                        </tr>
                    </thead>
                    <tbody>
                        {self._render_table_rows(leaderboard, columns)}
                    </tbody>
                </table>
            </div>
        </section>
        
        {distribution_html}
        
        {d3_html}

        {post_training_html}

        <section id="charts">
            <h2>Visualizations</h2>
            <div class="chart-grid">
                {self._render_charts(charts)}
            </div>
        </section>
        
        <section id="matrix">
            <h2>🔥 Comparison Matrix</h2>
            <div class="card">
                {matrix}
            </div>
        </section>
        
        <section id="diagnostics">
            <h2>🔍 Failure Diagnostics</h2>
            {self._render_failures(failures)}
        </section>
        
        <footer>
            <p>Generated by <strong>benchmark-runner</strong> • 
            <a href="https://github.com/anonymous/no-recipe" style="color: var(--accent-blue);">Documentation</a></p>
        </footer>
    </div>
    
    <script>
        // Table sorting
        document.querySelectorAll('#leaderboard-table th').forEach((th, index) => {{
            th.addEventListener('click', () => {{
                const table = th.closest('table');
                const tbody = table.querySelector('tbody');
                const rows = Array.from(tbody.querySelectorAll('tr'));
                const isAsc = th.classList.contains('sorted-asc');
                
                // Remove sort classes from all headers
                table.querySelectorAll('th').forEach(h => h.classList.remove('sorted-asc', 'sorted-desc'));
                
                // Sort rows
                rows.sort((a, b) => {{
                    const aVal = a.cells[index].textContent;
                    const bVal = b.cells[index].textContent;
                    const aNum = parseFloat(aVal);
                    const bNum = parseFloat(bVal);
                    
                    if (!isNaN(aNum) && !isNaN(bNum)) {{
                        return isAsc ? aNum - bNum : bNum - aNum;
                    }}
                    return isAsc ? aVal.localeCompare(bVal) : bVal.localeCompare(aVal);
                }});
                
                // Update sort indicator
                th.classList.add(isAsc ? 'sorted-desc' : 'sorted-asc');
                
                // Reorder rows
                rows.forEach(row => tbody.appendChild(row));
            }});
        }});
        
        // Tab switching for failures
        document.querySelectorAll('.tab').forEach(tab => {{
            tab.addEventListener('click', () => {{
                const target = tab.dataset.target;
                const container = tab.closest('.card');
                
                container.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                container.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                
                tab.classList.add('active');
                container.querySelector(`#${{target}}`).classList.add('active');
            }});
        }});
    </script>
</body>
</html>'''
    
    def _render_table_headers(self, columns: list[str]) -> str:
        """Render table headers."""
        headers = []
        for col in columns:
            # Format column name
            display = col.replace("_", " ").title()
            if col.endswith("_ci"):
                display = "CI"
            headers.append(f"<th>{display}</th>")
        return "\n".join(headers)
    
    def _render_table_rows(self, data: list[dict], columns: list[str]) -> str:
        """Render table rows."""
        rows = []
        for row in data:
            cells = []
            for col in columns:
                value = row.get(col, "")
                
                # Apply styling based on column/value
                classes = []
                if col == "rank":
                    classes.append(f"rank-{value}" if value <= 3 else "")
                elif col == "overall_score":
                    if value >= 0.8:
                        classes.append("score-high")
                    elif value >= 0.5:
                        classes.append("score-mid")
                    else:
                        classes.append("score-low")
                
                class_str = f' class="{" ".join(classes)}"' if classes else ""
                
                # Format numbers
                if isinstance(value, float):
                    value = f"{value:.4f}"
                elif isinstance(value, int) and col == "total_tokens":
                    value = f"{value:,}"
                
                cells.append(f"<td{class_str}>{value}</td>")
            
            rows.append(f"<tr>{''.join(cells)}</tr>")
        
        return "\n".join(rows)
    
    def _render_charts(self, charts: dict[str, str]) -> str:
        """Render chart cards."""
        html = []
        for name, chart_html in charts.items():
            html.append(f'<div class="chart-card">{chart_html}</div>')
        return "\n".join(html)
    
    def _render_failures(self, failures: dict[str, list[dict]]) -> str:
        """Render failure diagnostics with tabs."""
        if not failures or not any(failures.values()):
            return '<div class="card"><p style="color: var(--text-secondary);">No failure samples to display.</p></div>'
        
        tabs = []
        contents = []
        
        first = True
        for dataset, samples in failures.items():
            active = "active" if first else ""
            tabs.append(f'<button class="tab {active}" data-target="failures-{dataset.replace(" ", "-")}">{dataset}</button>')
            
            sample_html = []
            if samples:
                for i, s in enumerate(samples):
                    sample_html.append(f'''
                        <div class="failure-card">
                            <h4>Sample {i+1}: {s.get("id", "unknown")}</h4>
                            <div class="failure-label">Input</div>
                            <pre>{self._escape_html(s.get("input", ""))}</pre>
                            <div class="failure-label">Output</div>
                            <pre>{self._escape_html(s.get("output", ""))}</pre>
                            <div class="failure-label">Expected</div>
                            <pre>{self._escape_html(s.get("expected", "N/A"))}</pre>
                            {f'<div class="failure-label" style="color: var(--accent-red);">Error: {self._escape_html(s.get("error", ""))}</div>' if s.get("error") else ""}
                        </div>
                    ''')
            else:
                sample_html.append('<p style="color: var(--text-secondary);">No failures for this dataset.</p>')
            
            contents.append(f'''
                <div id="failures-{dataset.replace(" ", "-")}" class="tab-content {active}">
                    <div class="failures-grid">
                        {"".join(sample_html)}
                    </div>
                </div>
            ''')
            
            first = False
        
        return f'''
            <div class="card">
                <div class="tabs">
                    {"".join(tabs)}
                </div>
                {"".join(contents)}
            </div>
        '''
    
    def _escape_html(self, text: str | None) -> str:
        """Escape HTML special characters."""
        if text is None:
            return ""
        return (
            str(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#39;")
        )

    def _format_metric_value(self, metric: dict[str, Any], key: str) -> str:
        """Format a D3 metric value for table output."""
        value = metric.get(key)
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)
