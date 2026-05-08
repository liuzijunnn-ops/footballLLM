"""反馈构建器: SHAP 诊断结果 → 自然语言/JSON/混合反馈。"""

import json
import logging
from typing import Optional

from src.prompt_templates import (
    build_feedback_ranking,
    build_feedback_feature,
    build_feedback_interaction,
    build_full_feedback,
    FEEDBACK_HEADER,
)

logger = logging.getLogger(__name__)


def build_feedback(
    shap_result: dict,
    granularity: str = "full",
    format: str = "natural",
) -> str:
    """从 SHAP 分析结果构建反馈文本。

    Args:
        shap_result: shap_analyzer.run_shap_analysis 的输出
            - oracle_ranking: [(name, shap_mean), ...]
            - ranking: [(name, shap_mean), ...]
            - shap_bias: {feature: {oracle_mean, student_mean, bias_pct}}
            - interaction_gaps: [{feat1, feat2, oracle_interaction, student_interaction}]
        granularity: "ranking" | "feature" | "full"
        format: "natural" | "json" | "mixed"

    Returns:
        反馈文本 (直接追加到 LLM prompt)
    """
    if "oracle_ranking" not in shap_result:
        logger.warning("shap_result 缺少 oracle_ranking，无法构建反馈")
        return ""

    oracle_ranking = shap_result["oracle_ranking"]
    student_ranking = shap_result["ranking"]
    shap_bias = shap_result.get("shap_bias", {})
    interaction_gaps = shap_result.get("interaction_gaps", [])

    if format == "json":
        return _build_json_feedback(
            oracle_ranking, student_ranking, shap_bias, interaction_gaps, granularity
        )
    elif format == "mixed":
        natural = build_full_feedback(
            oracle_ranking, student_ranking, shap_bias,
            interaction_gaps if granularity == "full" else None,
            granularity,
        )
        json_part = _build_json_feedback(
            oracle_ranking, student_ranking, shap_bias, interaction_gaps, granularity
        )
        return natural + "\n\n## 附: 结构化数值数据\n```json\n" + json_part + "\n```"
    else:
        return build_full_feedback(
            oracle_ranking, student_ranking, shap_bias,
            interaction_gaps if granularity == "full" else None,
            granularity,
        )


def _build_json_feedback(
    oracle_ranking: list[tuple[str, float]],
    student_ranking: list[tuple[str, float]],
    shap_bias: dict[str, dict],
    interaction_gaps: list[dict],
    granularity: str,
) -> str:
    """构建 JSON 格式的反馈。"""
    data = {"round_feedback": {}}

    if granularity in ("ranking", "feature", "full"):
        data["round_feedback"]["ranking"] = {
            "oracle_top5": [
                {"feature": name, "shap_mean": round(val, 4)}
                for name, val in oracle_ranking[:5]
            ],
            "student_top5": [
                {"feature": name, "shap_mean": round(val, 4)}
                for name, val in student_ranking[:5]
            ],
        }

    if granularity in ("feature", "full"):
        significant = {}
        for name, info in shap_bias.items():
            if abs(info["bias_pct"]) >= 15:
                significant[name] = {
                    "oracle_shap": round(info["oracle_mean"], 4),
                    "student_shap": round(info["student_mean"], 4),
                    "bias_pct": round(info["bias_pct"], 1),
                }
        data["round_feedback"]["feature_bias"] = significant

    if granularity == "full" and interaction_gaps:
        data["round_feedback"]["interaction_gaps"] = [
            {
                "feat1": g["feat1"],
                "feat2": g["feat2"],
                "oracle_corr": round(g["oracle_interaction"], 4),
                "student_corr": round(g["student_interaction"], 4),
            }
            for g in interaction_gaps[:3]
        ]

    return json.dumps(data, indent=2, ensure_ascii=False)


def build_convergence_summary(
    round_history: list[dict],
) -> str:
    """构建跨轮次收敛摘要 (可选，用于多轮趋势反馈)。

    Args:
        round_history: [{round: int, spearman_rho: float, ...}, ...]
    """
    if len(round_history) < 2:
        return ""

    rhos = [h["spearman_rho"] for h in round_history]
    trend = "上升" if rhos[-1] > rhos[0] else "下降"
    delta = rhos[-1] - rhos[0]

    lines = [
        "\n### 跨轮次趋势",
        f"Spearman ρ 从 Round 0 的 {rhos[0]:.4f} {trend}到 Round {len(rhos)-1} 的 {rhos[-1]:.4f} (Δ={delta:+.4f})",
    ]

    if trend == "上升" and delta > 0.02:
        lines.append("反馈修正正在改善知识保真度，继续当前策略。")
    elif trend == "下降" and delta < -0.02:
        lines.append("警告: 知识保真度在下降，可能需要减小反馈修正幅度。")
    else:
        lines.append("知识保真度趋于稳定，反馈修正可能接近收敛。")

    return "\n".join(lines)
