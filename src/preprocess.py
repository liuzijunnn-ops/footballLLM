"""数据预处理管线：加载、清洗、编码、划分、Oracle基线。

产出:
- data/processed/train.parquet, val.parquet, test.parquet
- data/processed/oracle_model.pkl
- data/processed/oracle_shap.parquet
- data/processed/feature_names.json
"""

import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_data(raw_path: str) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    logger.info(f"加载原始数据: {df.shape[0]} 行, {df.shape[1]} 列")
    return df


def clean_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """删除冗余特征，分离 X/y。"""
    drop_cols = cfg["data"]["drop_features"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    logger.info(f"删除特征: {drop_cols}, 剩余 {df.shape[1]} 列")
    return df


def encode_and_scale(
    df: pd.DataFrame, cfg: dict, fit_encoder: bool = True
) -> tuple[np.ndarray, np.ndarray, dict]:
    """OneHot 编码类别特征 + RobustScaler 标准化数值特征。"""
    cat_cols = cfg["data"]["categorical_features"]
    num_cols = cfg["data"]["numeric_features"]
    target = cfg["data"]["target"]

    # 保存原始列名 (编码前, 用于 LLM prompt)
    drop_cols = cfg["data"]["drop_features"]
    num_cols_original = [c for c in num_cols if c in df.columns and c != target and c not in drop_cols]
    original_columns = num_cols_original + cat_cols + [target]
    y = df[target].values

    artifacts = {}
    artifacts["original_columns"] = original_columns
    artifacts["original_df"] = df[original_columns].copy()

    # OneHot 编码
    if fit_encoder:
        encoder = OneHotEncoder(sparse_output=False, drop="first")
        X_cat = encoder.fit_transform(df[cat_cols].astype(str))
        artifacts["encoder"] = encoder
        artifacts["cat_feature_names"] = (
            encoder.get_feature_names_out(cat_cols).tolist()
        )
    else:
        encoder = artifacts.get("encoder")
        X_cat = encoder.transform(df[cat_cols].astype(str))

    # RobustScaler
    num_cols_present = [c for c in num_cols if c in df.columns and c != target]
    if fit_encoder:
        scaler = RobustScaler()
        X_num = scaler.fit_transform(df[num_cols_present])
        artifacts["scaler"] = scaler
        artifacts["num_feature_names"] = num_cols_present
    else:
        scaler = artifacts.get("scaler")
        X_num = scaler.transform(df[num_cols_present])

    X = np.hstack([X_num, X_cat])
    artifacts["feature_names"] = num_cols_present + artifacts.get("cat_feature_names", [])

    return X, y, artifacts


def split_data(X: np.ndarray, y: np.ndarray, cfg: dict) -> dict:
    """Stratified 划分 Train/Val/Test。"""
    seed = cfg["seed"]
    test_ratio = cfg["data"]["split"]["test_ratio"]
    val_ratio_of_remaining = cfg["data"]["split"]["val_ratio"] / (
        1 - test_ratio
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=val_ratio_of_remaining,
        random_state=seed,
        stratify=y_train,
    )

    logger.info(
        f"划分: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}"
    )
    logger.info(
        f"Train 类别分布: 0={sum(y_train==0)}, 1={sum(y_train==1)}"
    )

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }


def train_oracle(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, cfg: dict) -> xgb.XGBClassifier:
    """在真实数据上训练 Oracle XGBoost。"""
    params = cfg["classifier"]["params"].copy()
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    logger.info(f"Oracle 训练完成, best_iteration={model.best_iteration}")
    return model


def compute_oracle_shap(
    model: xgb.XGBClassifier, X_train: np.ndarray, X_test: np.ndarray, feature_names: list
) -> np.ndarray:
    """计算 Oracle 的 TreeSHAP 值。"""
    explainer = shap.TreeExplainer(model, X_train[:100])
    shap_values = explainer.shap_values(X_test)
    logger.info(f"Oracle SHAP 计算完成, shape={shap_values.shape}")
    return shap_values


def save_artifacts(
    output_dir: Path,
    splits: dict,
    artifacts: dict,
    oracle_model: xgb.XGBClassifier,
    oracle_shap: np.ndarray,
    feature_names: list,
):
    """保存所有预处理产物。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存数据划分
    for name in ["train", "val", "test"]:
        X = splits[f"X_{name}"]
        y = splits[f"y_{name}"]
        df = pd.DataFrame(X, columns=feature_names)
        df["Injury_Next_Season"] = y
        df.to_parquet(output_dir / f"{name}.parquet", index=False)

    # 保存 Oracle 模型
    with open(output_dir / "oracle_model.pkl", "wb") as f:
        pickle.dump(oracle_model, f)

    # 保存 Oracle SHAP
    shap_df = pd.DataFrame(oracle_shap, columns=feature_names)
    shap_df.to_parquet(output_dir / "oracle_shap.parquet", index=False)

    # 保存特征名
    with open(output_dir / "feature_names.json", "w") as f:
        json.dump({
            "all": feature_names,
            "numeric": artifacts.get("num_feature_names", []),
            "categorical": artifacts.get("cat_feature_names", []),
            "n_features": len(feature_names),
            "original_columns": artifacts.get("original_columns", []),
        }, f, indent=2)

    # 保存原始数据 (用于 LLM Few-shot prompt)
    if "original_df" in artifacts:
        artifacts["original_df"].to_parquet(output_dir / "train_original.parquet", index=False)

    # 保存 encoder 和 scaler
    with open(output_dir / "encoder.pkl", "wb") as f:
        pickle.dump(artifacts["encoder"], f)
    with open(output_dir / "scaler.pkl", "wb") as f:
        pickle.dump(artifacts["scaler"], f)

    logger.info(f"产物已保存到 {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    np.random.seed(seed)

    output_dir = Path(args.output or cfg["paths"]["processed_dir"])

    # 1. 加载
    raw_path = cfg["paths"]["raw_data"]
    df = load_data(raw_path)

    # 2. 清洗
    df = clean_features(df, cfg)

    # 3. 编码 + 标准化
    X, y, artifacts = encode_and_scale(df, cfg)

    feature_names = artifacts["feature_names"]
    logger.info(f"特征数: {len(feature_names)}: {feature_names}")

    # 4. 划分
    splits = split_data(X, y, cfg)

    # 5. Oracle 训练
    oracle_model = train_oracle(
        splits["X_train"], splits["y_train"],
        splits["X_val"], splits["y_val"],
        cfg,
    )

    # 6. Oracle SHAP
    oracle_shap = compute_oracle_shap(
        oracle_model, splits["X_train"], splits["X_test"], feature_names
    )

    # 7. 保存
    save_artifacts(output_dir, splits, artifacts, oracle_model, oracle_shap, feature_names)

    # 8. Oracle 性能快报
    from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
    y_pred = oracle_model.predict(splits["X_test"])
    y_proba = oracle_model.predict_proba(splits["X_test"])[:, 1]

    logger.info(
        f"Oracle Test: Acc={accuracy_score(splits['y_test'], y_pred):.4f}, "
        f"AUC={roc_auc_score(splits['y_test'], y_proba):.4f}, "
        f"F1={f1_score(splits['y_test'], y_pred):.4f}"
    )

    # 特征重要性排序
    shap_mean = np.abs(oracle_shap).mean(axis=0)
    ranking = np.argsort(shap_mean)[::-1]
    logger.info("Oracle SHAP Top-5:")
    for i, idx in enumerate(ranking[:5]):
        logger.info(f"  {i+1}. {feature_names[idx]}: {shap_mean[idx]:.4f}")


if __name__ == "__main__":
    main()
