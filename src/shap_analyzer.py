"""SHAP 分析：TreeSHAP 计算 + Oracle 对比 + L3 知识保真度指标。"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import shap
from scipy.stats import kendalltau, spearmanr

logger = logging.getLogger(__name__)


def compute_shap(
    model,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    feature_names: list[str],
) -> np.ndarray:
    """计算 TreeSHAP 值矩阵。

    Returns:
        shap_values: (n_samples, n_features) 的 SHAP 值矩阵
    """
    explainer = shap.TreeExplainer(model, X_background)
    shap_values = explainer.shap_values(X_explain)
    logger.info(f"SHAP 计算完成: shape={shap_values.shape}")
    return shap_values


def get_shap_importance(shap_values: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """计算每个特征的平均绝对 SHAP 重要性。"""
    return np.abs(shap_values).mean(axis=0)


def get_feature_ranking(
    shap_importance: np.ndarray, feature_names: list[str]
) -> list[tuple[str, float]]:
    """返回特征重要性排名 [(feature_name, shap_mean), ...]，降序。"""
    order = np.argsort(shap_importance)[::-1]
    return [(feature_names[i], float(shap_importance[i])) for i in order]


def compare_shap_rankings(
    oracle_ranking: list[tuple[str, float]],
    student_ranking: list[tuple[str, float]],
) -> dict:
    """比较两个 SHAP 排名，计算 L3 指标。

    Returns:
        dict with: spearman_rho, kendall_tau, top3_overlap, top5_overlap, sign_agreement
    """
    oracle_rank_map = {name: i for i, (name, _) in enumerate(oracle_ranking)}
    student_rank_map = {name: i for i, (name, _) in enumerate(student_ranking)}

    all_features = list(oracle_rank_map.keys())
    n = len(all_features)

    oracle_ranks = np.array([oracle_rank_map[f] for f in all_features])
    student_ranks = np.array([student_rank_map.get(f, n) for f in all_features])

    # Spearman ρ
    rho, _ = spearmanr(oracle_ranks, student_ranks)

    # Kendall τ
    tau, _ = kendalltau(oracle_ranks, student_ranks)

    # Top-K overlap
    oracle_top3 = set(f for f, _ in oracle_ranking[:3])
    student_top3 = set(f for f, _ in student_ranking[:3])
    top3_overlap = len(oracle_top3 & student_top3) / 3

    oracle_top5 = set(f for f, _ in oracle_ranking[:5])
    student_top5 = set(f for f, _ in student_ranking[:5])
    top5_overlap = len(oracle_top5 & student_top5) / 5

    return {
        "spearman_rho": float(rho),
        "kendall_tau": float(tau),
        "top3_overlap": float(top3_overlap),
        "top5_overlap": float(top5_overlap),
    }


def compute_shap_bias(
    oracle_shap: np.ndarray,
    student_shap: np.ndarray,
    feature_names: list[str],
) -> dict[str, dict]:
    """计算每个特征的 SHAP 偏差。

    Returns:
        {feature: {"oracle_mean": float, "student_mean": float,
                    "bias_pct": float, "direction": str}}
    """
    oracle_mean = np.abs(oracle_shap).mean(axis=0)
    student_mean = np.abs(student_shap).mean(axis=0)

    bias_info = {}
    for i, name in enumerate(feature_names):
        o_m = float(oracle_mean[i])
        s_m = float(student_mean[i])

        if o_m > 1e-8:
            bias_pct = (s_m - o_m) / o_m * 100  # 正值=高估, 负值=低估
        else:
            bias_pct = 0.0

        bias_info[name] = {
            "oracle_mean": o_m,
            "student_mean": s_m,
            "bias_pct": float(bias_pct),
        }

    return bias_info


def compute_sign_agreement(
    oracle_shap: np.ndarray, student_shap: np.ndarray, threshold: float = 0.01
) -> float:
    """计算 SHAP 方向一致率。

    对每个样本-特征对，检查两个模型的 SHAP 符号是否一致。
    忽略接近零的 SHAP 值 (< threshold)。
    """
    oracle_sign = np.sign(oracle_shap)
    student_sign = np.sign(student_shap)

    # 只考虑两个模型都"有意见"的条目
    mask = (np.abs(oracle_shap) > threshold) & (np.abs(student_shap) > threshold)

    if mask.sum() == 0:
        return 1.0

    agreement = (oracle_sign[mask] == student_sign[mask]).mean()
    return float(agreement)


def compute_interaction_gaps(
    oracle_shap: np.ndarray,
    student_shap: np.ndarray,
    feature_names: list[str],
    top_k: int = 3,
) -> list[dict]:
    """近似计算特征交互效应差异。

    使用 SHAP 值之间的相关性作为交互的代理指标。
    两个特征的 SHAP 值跨样本高度相关 → 暗示联合效应。
    """
    n_features = len(feature_names)
    gaps = []

    for i in range(n_features):
        for j in range(i + 1, n_features):
            # 使用 SHAP 值的相关性作为"交互"的代理
            oracle_corr = np.corrcoef(oracle_shap[:, i], oracle_shap[:, j])[0, 1]
            student_corr = np.corrcoef(student_shap[:, i], student_shap[:, j])[0, 1]

            if np.isnan(oracle_corr) or np.isnan(student_corr):
                continue

            diff = abs(oracle_corr - student_corr)
            if diff > 0.15:  # 相关性差异 >0.15 才报告
                gaps.append({
                    "feat1": feature_names[i],
                    "feat2": feature_names[j],
                    "oracle_interaction": float(oracle_corr),
                    "student_interaction": float(student_corr),
                    "diff": float(diff),
                })

    gaps.sort(key=lambda x: x["diff"], reverse=True)
    return gaps[:top_k]


def run_shap_analysis(
    model,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    feature_names: list[str],
    oracle_shap: Optional[np.ndarray] = None,
) -> dict:
    """完整的 SHAP 分析流程。

    Args:
        model: 训练好的 XGBoost 模型
        X_background: SHAP 背景样本 (通常取训练集前 100)
        X_explain: 要解释的样本 (通常是测试集)
        feature_names: 特征名列表
        oracle_shap: Oracle SHAP 值矩阵 (如果有，则计算 L3 指标)

    Returns:
        dict: SHAP 值矩阵 + 排名 + L3 指标 (如果提供了 oracle_shap)
    """
    shap_values = compute_shap(model, X_background, X_explain, feature_names)
    importance = get_shap_importance(shap_values, feature_names)
    ranking = get_feature_ranking(importance, feature_names)

    result = {
        "shap_values": shap_values,
        "importance": importance,
        "ranking": ranking,
    }

    if oracle_shap is not None:
        oracle_importance = get_shap_importance(oracle_shap, feature_names)
        oracle_ranking = get_feature_ranking(oracle_importance, feature_names)

        l3_metrics = compare_shap_rankings(oracle_ranking, ranking)
        l3_metrics["sign_agreement"] = compute_sign_agreement(oracle_shap, shap_values)

        bias_info = compute_shap_bias(oracle_shap, shap_values, feature_names)
        interaction_gaps = compute_interaction_gaps(
            oracle_shap, shap_values, feature_names
        )

        result["oracle_ranking"] = oracle_ranking
        result["l3_metrics"] = l3_metrics
        result["shap_bias"] = bias_info
        result["interaction_gaps"] = interaction_gaps

        logger.info(
            f"L3: ρ={l3_metrics['spearman_rho']:.4f}, "
            f"τ={l3_metrics['kendall_tau']:.4f}, "
            f"Top3={l3_metrics['top3_overlap']:.2f}, "
            f"Top5={l3_metrics['top5_overlap']:.2f}, "
            f"SignAgree={l3_metrics['sign_agreement']:.2f}"
        )

    return result
