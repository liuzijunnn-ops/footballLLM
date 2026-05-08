"""传统方法基线: CTGAN, TVAE, Bootstrap。兼容 SDV 0.x 和 1.x。"""

import logging
import time

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _import_ctgan():
    """兼容 SDV 新旧版本导入。"""
    try:
        from sdv.single_table import CTGANSynthesizer
        return CTGANSynthesizer, "new"
    except ImportError:
        pass
    try:
        from sdv.tabular import CTGAN
        return CTGAN, "old"
    except ImportError:
        raise ImportError("sdv 未安装，无法运行 CTGAN")


def _import_tvae():
    try:
        from sdv.single_table import TVAESynthesizer
        return TVAESynthesizer, "new"
    except ImportError:
        pass
    try:
        from sdv.tabular import TVAE
        return TVAE, "old"
    except ImportError:
        raise ImportError("sdv 未安装，无法运行 TVAE")


def _build_metadata(df: pd.DataFrame):
    """为新版 SDV 构建 metadata。"""
    from sdv.metadata import SingleTableMetadata
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)
    return metadata


def run_ctgan(
    train_df: pd.DataFrame,
    n_samples: int,
    epochs: int = 300,
    batch_size: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """CTGAN 合成表格数据。"""
    CTGANModel, api_ver = _import_ctgan()

    logger.info(f"CTGAN ({api_ver} API): 生成 {n_samples} 样本 (epochs={epochs})...")
    t0 = time.time()

    if api_ver == "new":
        metadata = _build_metadata(train_df)
        model = CTGANModel(metadata, epochs=epochs, batch_size=batch_size, verbose=False, cuda=True)
        model.fit(train_df)
    else:
        model = CTGANModel(epochs=epochs, batch_size=batch_size, verbose=True, cuda=True)
        cat_cols = list(train_df.select_dtypes(include=["object"]).columns)
        model.fit(train_df, cat_cols)

    syn = model.sample(n_samples)
    logger.info(f"CTGAN 完成 ({time.time()-t0:.0f}s), 生成 {len(syn)} 条")
    return syn


def run_tvae(
    train_df: pd.DataFrame,
    n_samples: int,
    epochs: int = 300,
    batch_size: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """TVAE 合成表格数据。"""
    TVAEModel, api_ver = _import_tvae()

    logger.info(f"TVAE ({api_ver} API): 生成 {n_samples} 样本 (epochs={epochs})...")
    t0 = time.time()

    if api_ver == "new":
        metadata = _build_metadata(train_df)
        model = TVAEModel(metadata, epochs=epochs, batch_size=batch_size, cuda=True)
        model.fit(train_df)
    else:
        model = TVAEModel(epochs=epochs, batch_size=batch_size, cuda=True)
        cat_cols = list(train_df.select_dtypes(include=["object"]).columns)
        model.fit(train_df, cat_cols)

    syn = model.sample(n_samples)
    logger.info(f"TVAE 完成 ({time.time()-t0:.0f}s), 生成 {len(syn)} 条")
    return syn


def run_bootstrap(
    train_df: pd.DataFrame,
    n_samples: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Bootstrap 有放回采样 (最弱基线)。"""
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(train_df), n_samples, replace=True)
    syn = train_df.iloc[indices].reset_index(drop=True)
    logger.info(f"Bootstrap: 采样 {n_samples} 条")
    return syn


def run_all_baselines(
    train_df: pd.DataFrame,
    n_samples: int,
    output_dir,
    seed: int = 42,
) -> dict:
    """运行全部传统基线。"""
    from pathlib import Path
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # CTGAN
    try:
        ctgan_syn = run_ctgan(train_df, n_samples, seed=seed)
        ctgan_syn.to_parquet(output_dir / "ctgan_1x.parquet", index=False)
        results["CTGAN"] = ctgan_syn
    except Exception as e:
        logger.error(f"CTGAN 失败: {e}")

    # TVAE
    try:
        tvae_syn = run_tvae(train_df, n_samples, seed=seed)
        tvae_syn.to_parquet(output_dir / "tvae_1x.parquet", index=False)
        results["TVAE"] = tvae_syn
    except Exception as e:
        logger.error(f"TVAE 失败: {e}")

    # Bootstrap
    bs_syn = run_bootstrap(train_df, n_samples, seed=seed)
    bs_syn.to_parquet(output_dir / "bootstrap_1x.parquet", index=False)
    results["Bootstrap"] = bs_syn

    return results
