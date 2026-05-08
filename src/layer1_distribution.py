"""L1 分布保真度: Hellinger Distance, MMD², Correlation Structure Diff。

衡量合成数据在统计分布层面与真实数据的相似度。
"""

import logging
from typing import Optional

import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.metrics.pairwise import rbf_kernel

logger = logging.getLogger(__name__)


def _discretize(X: np.ndarray, n_bins: int = 20) -> np.ndarray:
    """将连续特征离散化为直方图。"""
    n_features = X.shape[1]
    hist_all = []
    for j in range(n_features):
        hist, _ = np.histogram(X[:, j], bins=n_bins, density=True)
        hist_all.append(hist)
    return np.concatenate(hist_all)


def hellinger_distance(X_real: np.ndarray, X_syn: np.ndarray, n_bins: int = 20) -> float:
    """计算每个特征的 Hellinger 距离，取均值。

    H = (1/√2) * ||√p - √q||₂
    """
    n_features = X_real.shape[1]
    distances = []

    for j in range(n_features):
        # 用真实数据的范围创建统一 bins
        all_vals = np.concatenate([X_real[:, j], X_syn[:, j]])
        bins = np.linspace(all_vals.min(), all_vals.max(), n_bins + 1)

        hist_real, _ = np.histogram(X_real[:, j], bins=bins, density=True)
        hist_syn, _ = np.histogram(X_syn[:, j], bins=bins, density=True)

        # 加微小值避免除零
        hist_real = hist_real + 1e-10
        hist_syn = hist_syn + 1e-10

        # Jensen-Shannon 距离 (对称版 Hellinger)
        js_dist = jensenshannon(hist_real, hist_syn)
        distances.append(js_dist)

    return float(np.mean(distances))


def mmd2_rbf(X_real: np.ndarray, X_syn: np.ndarray, n_subsample: int = 200) -> float:
    """MMD² 多元分布差异 (RBF kernel)。

    使用子采样以控制计算复杂度。
    """
    n_r = min(n_subsample, len(X_real))
    n_s = min(n_subsample, len(X_syn))

    idx_r = np.random.RandomState(42).choice(len(X_real), n_r, replace=False)
    idx_s = np.random.RandomState(42).choice(len(X_syn), n_s, replace=False)

    X_r = X_real[idx_r]
    X_s = X_syn[idx_s]

    # 使用中位数距离作为 kernel bandwidth
    from sklearn.metrics import pairwise_distances
    dists = pairwise_distances(np.vstack([X_r, X_s]))
    sigma = np.median(dists[dists > 0])
    gamma = 1.0 / (2 * sigma * sigma) if sigma > 0 else 1.0

    K_rr = rbf_kernel(X_r, gamma=gamma).mean()
    K_ss = rbf_kernel(X_s, gamma=gamma).mean()
    K_rs = rbf_kernel(X_r, X_s, gamma=gamma).mean()

    mmd2 = K_rr + K_ss - 2 * K_rs
    return float(max(mmd2, 0))


def correlation_structure_diff(X_real: np.ndarray, X_syn: np.ndarray) -> float:
    """特征间相关性结构差异 (Frobenius norm of correlation matrix diff)。"""
    corr_real = np.corrcoef(X_real.T)
    corr_syn = np.corrcoef(X_syn.T)

    diff = np.linalg.norm(corr_real - corr_syn, ord="fro")
    # 归一化到 [0, 1]
    max_diff = 2 * np.sqrt(corr_real.shape[0])
    return float(diff / max_diff)


def compute_l1_metrics(
    X_real: np.ndarray,
    X_syn: np.ndarray,
    feature_names: Optional[list[str]] = None,
) -> dict:
    """计算全部 L1 分布保真度指标。

    Returns:
        dict: hellinger, mmd2, corr_diff
    """
    metrics = {
        "hellinger": hellinger_distance(X_real, X_syn),
        "mmd2": mmd2_rbf(X_real, X_syn),
        "corr_diff": correlation_structure_diff(X_real, X_syn),
    }

    logger.info(
        f"L1: Hellinger={metrics['hellinger']:.4f}, "
        f"MMD²={metrics['mmd2']:.4f}, "
        f"CorrDiff={metrics['corr_diff']:.4f}"
    )

    return metrics
