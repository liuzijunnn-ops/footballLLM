"""L2 任务保真度聚合 + L3 知识保真度聚合。

L2 在 classifier.py 已有单次计算，这里负责跨协议聚合。
L3 在 shap_analyzer.py 已有单次计算，这里负责标准化和汇总。
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def aggregate_l2(l2_results: list[dict]) -> dict:
    """聚合多次 L2 评估结果。

    Args:
        l2_results: [{protocol, accuracy, balanced_accuracy, f1, auc, auprc, ...}, ...]

    Returns:
        均值 + std
    """
    keys = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "auc", "auprc"]
    agg = {}

    for key in keys:
        values = [r[key] for r in l2_results if key in r]
        agg[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }

    # 核心指标
    agg["core_score"] = float(np.mean([
        agg["balanced_accuracy"]["mean"],
        agg["f1"]["mean"],
        agg["auc"]["mean"],
        agg["auprc"]["mean"],
    ]))

    return agg


def aggregate_l3(l3_results: list[dict]) -> dict:
    """聚合多次 L3 评估结果。

    Args:
        l3_results: [{spearman_rho, kendall_tau, top3_overlap, top5_overlap, sign_agreement}, ...]

    Returns:
        均值 + std
    """
    keys = ["spearman_rho", "kendall_tau", "top3_overlap", "top5_overlap", "sign_agreement"]
    agg = {}

    for key in keys:
        values = [r[key] for r in l3_results if key in r]
        agg[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
        }

    # L3 核心得分
    agg["core_score"] = float(np.mean([
        agg["spearman_rho"]["mean"],
        agg["kendall_tau"]["mean"],
        agg["top5_overlap"]["mean"],
        agg["sign_agreement"]["mean"],
    ]))

    return agg


def compute_aggregate_score(
    l1_metrics: dict,
    l2_agg: dict,
    l3_agg: dict,
    weights: tuple[float, float, float] = (0.15, 0.35, 0.50),
) -> float:
    """三层综合得分。

    L1 = mean(1-hellinger, 1-mmd²_norm, 1-corr_diff)
    L2 = core_score (BalAcc, F1, AUC, AUPRC)
    L3 = core_score (ρ, τ, Top5, SignAgree)

    Score = w1*L1 + w2*L2 + w3*L3
    """
    # L1: 距离越小越好 → 1 - dist
    l1_score = np.mean([
        1 - l1_metrics["hellinger"],
        1 - min(l1_metrics["mmd2"], 1.0),  # MMD² 可能 >1
        1 - l1_metrics["corr_diff"],
    ])

    l2_score = l2_agg["core_score"]
    l3_score = l3_agg["core_score"]

    w1, w2, w3 = weights
    total = w1 * l1_score + w2 * l2_score + w3 * l3_score

    logger.info(
        f"综合得分: {total:.4f} "
        f"(L1={l1_score:.4f}, L2={l2_score:.4f}, L3={l3_score:.4f})"
    )

    return float(total)
