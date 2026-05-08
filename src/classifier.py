"""XGBoost 分类器：训练 + 评估，支持 P1/P2 协议。"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

logger = logging.getLogger(__name__)


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    params: dict,
) -> xgb.XGBClassifier:
    """训练 XGBoost，带 early stopping。"""
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def evaluate_model(
    model: xgb.XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """计算全部 L2 指标。"""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "auc": roc_auc_score(y_test, y_proba),
        "auprc": average_precision_score(y_test, y_proba),
    }

    return metrics


def run_protocol(
    model: xgb.XGBClassifier,
    X_train_syn: np.ndarray,
    y_train_syn: np.ndarray,
    X_train_real: Optional[np.ndarray],
    y_train_real: Optional[np.ndarray],
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    protocol: str,
    params: dict,
) -> dict:
    """执行训练协议。

    P1 (Syn→Real): 仅合成数据训练 → Real Test 评估
    P2 (Real+Syn): Real Train + 合成 → Real Test 评估
    """
    if protocol == "P1":
        X_tr = X_train_syn
        y_tr = y_train_syn
    elif protocol == "P2":
        X_tr = np.vstack([X_train_real, X_train_syn])
        y_tr = np.hstack([y_train_real, y_train_syn])
    else:
        raise ValueError(f"未知协议: {protocol}")

    logger.info(f"协议 {protocol}: 训练集={len(X_tr)}, 测试集={len(X_test)}")
    model = train_xgboost(X_tr, y_tr, X_val, y_val, params)
    metrics = evaluate_model(model, X_test, y_test)
    metrics["protocol"] = protocol
    metrics["train_size"] = len(X_tr)

    return metrics
