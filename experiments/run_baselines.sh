#!/bin/bash
# 运行传统方法基线: CTGAN, TVAE, Bootstrap
set -e

echo "=========================================="
echo "传统方法基线"
echo "=========================================="

cd "$(dirname "$0")/.."

python3 << 'PYEOF'
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 加载配置
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

processed_dir = Path(cfg["paths"]["processed_dir"])
results_dir = Path(cfg["paths"]["results_dir"]) / "20260507_baselines"
results_dir.mkdir(parents=True, exist_ok=True)

# 加载数据 (原始格式，用于基线生成)
train_original_df = pd.read_parquet(processed_dir / "train_original.parquet")
train_processed_df = pd.read_parquet(processed_dir / "train.parquet")
val_df = pd.read_parquet(processed_dir / "val.parquet")
test_df = pd.read_parquet(processed_dir / "test.parquet")

with open(processed_dir / "feature_names.json") as f:
    feature_info = json.load(f)
feature_names = feature_info["all"]

target = cfg["data"]["target"]
cat_cols = cfg["data"]["categorical_features"]

X_test = test_df.drop(columns=[target]).values
y_test = test_df[target].values
X_val = val_df.drop(columns=[target]).values
y_val = val_df[target].values

# 加载编码器
with open(processed_dir / "encoder.pkl", "rb") as f:
    encoder = pickle.load(f)
with open(processed_dir / "scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

def encode_syn(df):
    num_cols = cfg["data"]["numeric_features"]
    X_cat = encoder.transform(df[cat_cols].astype(str))
    X_num = scaler.transform(df[[c for c in num_cols if c in df.columns]])
    X = np.hstack([X_num, X_cat])
    y = df[target].values.astype(int)
    return X, y

from src.classifier import train_xgboost, evaluate_model
from src.shap_analyzer import run_shap_analysis
from src.layer1_distribution import compute_l1_metrics

# Oracle SHAP
oracle_shap = pd.read_parquet(processed_dir / "oracle_shap.parquet").values
X_train_real = train_processed_df.drop(columns=[target]).values

results = {}

n_samples = 480  # 1x

# Bootstrap
logger.info("=== Bootstrap ===")
from src.baselines import run_bootstrap, run_ctgan, run_tvae

bs_syn = run_bootstrap(train_original_df, n_samples, seed=42)
X_bs, y_bs = encode_syn(bs_syn)
model_bs = train_xgboost(X_bs, y_bs, X_val, y_val, cfg["classifier"]["params"])
l2_bs = evaluate_model(model_bs, X_test, y_test)
shap_bs = run_shap_analysis(model_bs, X_bs[:100], X_test, feature_names, oracle_shap)
l1_bs = compute_l1_metrics(X_train_real, X_bs)
results["Bootstrap"] = {"l1": l1_bs, "l2": l2_bs, "l3": shap_bs["l3_metrics"]}
logger.info(f"Bootstrap: F1={l2_bs['f1']:.4f}, AUC={l2_bs['auc']:.4f}, ρ={shap_bs['l3_metrics']['spearman_rho']:.4f}")

# CTGAN
logger.info("=== CTGAN ===")
try:
    ctgan_syn = run_ctgan(train_original_df, n_samples, epochs=100, batch_size=500, seed=42)
    X_ct, y_ct = encode_syn(ctgan_syn)
    model_ct = train_xgboost(X_ct, y_ct, X_val, y_val, cfg["classifier"]["params"])
    l2_ct = evaluate_model(model_ct, X_test, y_test)
    shap_ct = run_shap_analysis(model_ct, X_ct[:100], X_test, feature_names, oracle_shap)
    l1_ct = compute_l1_metrics(X_train_real, X_ct)
    results["CTGAN"] = {"l1": l1_ct, "l2": l2_ct, "l3": shap_ct["l3_metrics"]}
    logger.info(f"CTGAN: F1={l2_ct['f1']:.4f}, AUC={l2_ct['auc']:.4f}, ρ={shap_ct['l3_metrics']['spearman_rho']:.4f}")
except Exception as e:
    logger.error(f"CTGAN failed: {e}")

# TVAE
logger.info("=== TVAE ===")
try:
    tvae_syn = run_tvae(train_original_df, n_samples, epochs=100, batch_size=500, seed=42)
    X_tv, y_tv = encode_syn(tvae_syn)
    model_tv = train_xgboost(X_tv, y_tv, X_val, y_val, cfg["classifier"]["params"])
    l2_tv = evaluate_model(model_tv, X_test, y_test)
    shap_tv = run_shap_analysis(model_tv, X_tv[:100], X_test, feature_names, oracle_shap)
    l1_tv = compute_l1_metrics(X_train_real, X_tv)
    results["TVAE"] = {"l1": l1_tv, "l2": l2_tv, "l3": shap_tv["l3_metrics"]}
    logger.info(f"TVAE: F1={l2_tv['f1']:.4f}, AUC={l2_tv['auc']:.4f}, ρ={shap_tv['l3_metrics']['spearman_rho']:.4f}")
except Exception as e:
    logger.error(f"TVAE failed: {e}")

# 保存
with open(results_dir / "baselines.json", "w") as f:
    json.dump({k: {
        "l1": v["l1"],
        "l2": {kk: vv for kk, vv in v["l2"].items() if not isinstance(vv, np.ndarray)},
        "l3": v["l3"],
    } for k, v in results.items()}, f, indent=2, default=str)

print("\n基线汇总:")
for name, r in results.items():
    print(f"  {name:12s}: L1_H={r['l1']['hellinger']:.3f}, L2_AUC={r['l2']['auc']:.3f}, L3_ρ={r['l3']['spearman_rho']:.3f}")
PYEOF

echo ""
echo "基线完成。"
