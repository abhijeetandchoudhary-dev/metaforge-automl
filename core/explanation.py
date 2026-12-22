"""Structured plain-language and technical explanation builder."""

from __future__ import annotations

from typing import Any, Dict, List


def generate_explanation(
    task_type: str,
    recommendations: List[Dict[str, Any]],
    baseline_result: Dict[str, Any],
    diagnostics: Dict[str, Any] | None = None,
) -> str:
    """Generate an M.Tech workflow and multi-objective selection report."""
    lines = [
        f"## Workflow Decision Summary ({task_type})",
        "",
        f"- **Selected Champion Model:** `{baseline_result.get('best_model', 'N/A')}` "
        f"(**{baseline_result.get('metric_name', 'Metric')}** = `{baseline_result.get('metric_value', 'N/A')}`, "
        f"Pareto Score = `{baseline_result.get('pareto_score', 'N/A')}/100`).",
        f"- **Validation Protocol:** {baseline_result.get('split_strategy', baseline_result.get('note', 'Standard split'))}.",
    ]

    dropped = baseline_result.get("dropped_columns") or []
    if dropped:
        lines.append(f"- **Automatic Column Hygiene:** Excluded identifier/constant columns: `{', '.join(dropped)}`.")

    if diagnostics and diagnostics.get("leakage_suspects"):
        lines.append(f"- **Leakage Alert:** Inspect high-correlation features `{', '.join(diagnostics['leakage_suspects'])}`.")

    if recommendations:
        lines.append("")
        lines.append("### Top Meta-Learning Recommendations")
        for item in recommendations[:3]:
            score = item.get("meta_score", "—")
            lines.append(f"- **{item['model']}** (Meta-Score `{score}`): {item['reason']}")

    feat_imp = baseline_result.get("feature_importance") or []
    if feat_imp:
        lines.append("")
        lines.append("### Primary Signal Drivers (Permutation Importance)")
        for f in feat_imp[:5]:
            lines.append(f"- `{f['feature']}`: importance `{f['importance']}`")

    lines.append("")
    lines.append("> **Review Note:** Always validate calibration and physical thresholds with domain engineers prior to industrial deployment.")
    return "\n".join(lines)
