"""SHAPLoop 主循环: Diagnose → Verify → Expand → 收敛检查。

串起 LLM 生成 → XGBoost 训练 → SHAP 诊断 → 反馈构建 → 下一轮生成。
"""

import json
import logging
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from src.classifier import train_xgboost, evaluate_model, run_protocol
from src.shap_analyzer import run_shap_analysis
from src.feedback_builder import build_feedback
from src.prompt_templates import build_base_prompt
from src.llm_generator import LLMGenerator

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


class SHAPLoop:
    """SHAP 反馈闭环主控制器。"""

    def __init__(self, config_path: str = "config.yaml"):
        self.cfg = load_config(config_path)
        self.seed = self.cfg["seed"]

        # 路径
        self.processed_dir = Path(self.cfg["paths"]["processed_dir"])
        self.synthetic_dir = Path(self.cfg["paths"]["synthetic_dir"]) / "shapfd"
        self.results_dir = None  # 运行时设置

        # 配置
        self.loop_cfg = self.cfg["shap_loop"]
        self.max_rounds = self.loop_cfg["max_rounds"]
        self.patience = self.loop_cfg["early_stopping_patience"]
        self.epsilon = self.loop_cfg["convergence_threshold"]
        self.n_generate = self.loop_cfg["n_generate"]
        self.granularity = self.loop_cfg["feedback_granularity"]
        self.feedback_format = self.loop_cfg["feedback_format"]

        # 加载预处理产物
        self._load_artifacts()

        # LLM 生成器 (延迟加载)
        self.generator = None

        # 状态
        self.round = 0
        self.best_round = 0
        self.best_rho = -1.0
        self.no_improve_count = 0
        self.history = []

    def _load_artifacts(self):
        """加载预处理产物: 数据、Oracle 模型、Oracle SHAP。"""
        logger.info("加载预处理产物...")

        # 数据
        self.train_df = pd.read_parquet(self.processed_dir / "train.parquet")
        self.val_df = pd.read_parquet(self.processed_dir / "val.parquet")
        self.test_df = pd.read_parquet(self.processed_dir / "test.parquet")

        # 特征名
        with open(self.processed_dir / "feature_names.json") as f:
            self.feature_info = json.load(f)
        self.feature_names = self.feature_info["all"]

        # 分离 X/y
        target = self.cfg["data"]["target"]
        self.X_train_real = self.train_df.drop(columns=[target]).values
        self.y_train_real = self.train_df[target].values
        self.X_val = self.val_df.drop(columns=[target]).values
        self.y_val = self.val_df[target].values
        self.X_test = self.test_df.drop(columns=[target]).values
        self.y_test = self.test_df[target].values

        # Oracle 模型
        with open(self.processed_dir / "oracle_model.pkl", "rb") as f:
            self.oracle_model = pickle.load(f)

        # Oracle SHAP
        self.oracle_shap = pd.read_parquet(
            self.processed_dir / "oracle_shap.parquet"
        ).values

        # 编码器和标准化器
        with open(self.processed_dir / "encoder.pkl", "rb") as f:
            self.encoder = pickle.load(f)
        with open(self.processed_dir / "scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)

        # 原始数据 (用于 LLM Few-shot prompt)
        self.original_columns = self.feature_info["original_columns"]
        self.original_df = pd.read_parquet(self.processed_dir / "train_original.parquet")

        logger.info(
            f"加载完成: Train={len(self.X_train_real)}, "
            f"Val={len(self.X_val)}, Test={len(self.X_test)}, "
            f"Features={len(self.feature_names)}"
        )

    def _get_generator(self) -> LLMGenerator:
        if self.generator is None:
            llm_cfg = self.cfg["llm"]
            self.generator = LLMGenerator(
                model_name=llm_cfg["model_name"],
                temperature=llm_cfg["temperature"],
                top_p=llm_cfg["top_p"],
                max_tokens=llm_cfg["max_tokens"],
                gpu=llm_cfg["gpu"],
            )
        return self.generator

    def _encode_synthetic(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """将 LLM 生成的原始 DataFrame 编码为模型输入格式。"""
        target = self.cfg["data"]["target"]
        cat_cols = self.cfg["data"]["categorical_features"]
        num_cols = self.cfg["data"]["numeric_features"]

        y = df[target].values.astype(int)

        # OneHot 编码
        X_cat = self.encoder.transform(df[cat_cols].astype(str))

        # RobustScaler
        num_cols_present = [c for c in num_cols if c in df.columns]
        X_num = self.scaler.transform(df[num_cols_present])

        X = np.hstack([X_num, X_cat])
        return X, y

    def _run_round(self, system_prompt: str, user_prompt: str) -> dict:
        """执行一轮: LLM 生成 → 编码 → 训练 → SHAP → 评估。"""
        gen = self._get_generator()

        # Step 1: LLM 生成
        logger.info(f"Round {self.round}: 开始 LLM 生成 {self.n_generate} 个样本...")
        t0 = time.time()
        debug_dir = self.results_dir / f"round{self.round}" / "raw_outputs"
        df_syn = gen.generate(system_prompt, user_prompt, self.n_generate,
                              batch_size=40, max_retries=20, debug_dir=debug_dir)
        gen_time = time.time() - t0

        # Step 2: 编码
        X_syn, y_syn = self._encode_synthetic(df_syn)

        # 保存合成数据
        syn_path = self.results_dir / f"round{self.round}" / "syn.parquet"
        syn_path.parent.mkdir(parents=True, exist_ok=True)
        df_syn.to_parquet(syn_path, index=False)

        # Step 3: 训练 (P1: Syn→Real)
        model = train_xgboost(
            X_syn, y_syn,
            self.X_val, self.y_val,
            self.cfg["classifier"]["params"],
        )

        # Step 4: 评估 L2
        l2_metrics = evaluate_model(model, self.X_test, self.y_test)

        # 保存模型
        model_path = self.results_dir / f"round{self.round}" / "model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)

        # Step 5: SHAP 分析 + L3
        shap_result = run_shap_analysis(
            model,
            X_background=X_syn[:100],
            X_explain=self.X_test,
            feature_names=self.feature_names,
            oracle_shap=self.oracle_shap,
        )

        # 保存 SHAP
        shap_df = pd.DataFrame(
            shap_result["shap_values"], columns=self.feature_names
        )
        shap_df.to_parquet(
            self.results_dir / f"round{self.round}" / "shap.parquet", index=False
        )

        round_result = {
            "round": self.round,
            "n_synthetic": len(df_syn),
            "gen_time_s": gen_time,
            "l2_metrics": l2_metrics,
            "l3_metrics": shap_result["l3_metrics"],
            "shap_result": shap_result,
            "system_prompt": system_prompt,
        }

        logger.info(
            f"Round {self.round}: ρ={shap_result['l3_metrics']['spearman_rho']:.4f}, "
            f"F1={l2_metrics['f1']:.4f}, AUC={l2_metrics['auc']:.4f}"
        )

        return round_result

    def run(self, exp_name: Optional[str] = None) -> dict:
        """运行完整的 SHAPLoop 主实验。

        Returns:
            dict: 包含全部轮次历史和最优结果
        """
        # 设置输出目录
        date_str = datetime.now().strftime("%Y%m%d")
        exp_name = exp_name or f"{date_str}_shapfd"
        self.results_dir = Path(self.cfg["paths"]["results_dir"]) / exp_name
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # 保存配置快照
        with open(self.results_dir / "config_snapshot.yaml", "w") as f:
            yaml.dump(self.cfg, f)

        gen = self._get_generator()

        # ---- Round 0: 冷启动 (无反馈) ----
        logger.info("=" * 50)
        logger.info("Round 0: 冷启动 (通用 Prompt, 无反馈)")
        logger.info("=" * 50)

        self.round = 0
        base_system, base_user = build_base_prompt(
            columns=self.original_columns,
            n_samples=self.n_generate,
            few_shot_df=self.original_df,
            n_examples=5,
        )

        r0_result = self._run_round(base_system, base_user)
        rho = r0_result["l3_metrics"]["spearman_rho"]
        self.history.append(r0_result)
        self.best_rho = rho
        self.best_round = 0

        # ---- Round 1..R: 反馈闭环 ----
        for r in range(1, self.max_rounds + 1):
            logger.info("=" * 50)
            logger.info(f"Round {r}: 构建反馈 → 定向生成")
            logger.info("=" * 50)

            self.round = r

            # 构建反馈
            feedback_text = build_feedback(
                self.history[-1]["shap_result"],
                granularity=self.granularity,
                format=self.feedback_format,
            )

            # 追加到基础 prompt
            system_with_feedback = base_system + "\n" + feedback_text
            user_prompt = base_user

            # 保存反馈文本
            feedback_path = self.results_dir / f"round{r}" / "feedback.txt"
            feedback_path.parent.mkdir(parents=True, exist_ok=True)
            feedback_path.write_text(feedback_text)

            # 执行本轮
            result = self._run_round(system_with_feedback, user_prompt)
            self.history.append(result)

            rho = result["l3_metrics"]["spearman_rho"]

            # 收敛检查
            if rho > self.best_rho + self.epsilon:
                self.best_rho = rho
                self.best_round = r
                self.no_improve_count = 0
            else:
                self.no_improve_count += 1
                logger.info(
                    f"ρ 未提升 ({rho:.4f} ≤ {self.best_rho:.4f}), "
                    f"停滞 {self.no_improve_count}/{self.patience}"
                )

            if self.no_improve_count >= self.patience:
                logger.info(f"Early stopping at Round {r}: 连续 {self.patience} 轮未提升")
                break

            if abs(rho - self.history[-2]["l3_metrics"]["spearman_rho"]) < self.epsilon:
                logger.info(f"收敛 at Round {r}: |Δρ| < {self.epsilon}")
                break

        # ---- 保存完整历史 ----
        self._save_history()

        logger.info(
            f"SHAPLoop 完成: best ρ={self.best_rho:.4f} at Round {self.best_round}, "
            f"共 {len(self.history)} 轮"
        )

        return {
            "best_round": self.best_round,
            "best_rho": self.best_rho,
            "history": self.history,
            "results_dir": str(self.results_dir),
        }

    def _save_history(self):
        """保存历史记录 (不含大矩阵)。"""
        history_clean = []
        for h in self.history:
            entry = {
                "round": h["round"],
                "n_synthetic": h["n_synthetic"],
                "gen_time_s": h["gen_time_s"],
                "l2_metrics": h["l2_metrics"],
                "l3_metrics": h["l3_metrics"],
            }
            history_clean.append(entry)

        with open(self.results_dir / "history.json", "w") as f:
            json.dump(history_clean, f, indent=2, ensure_ascii=False)

        # 收敛曲线摘要
        summary = {
            "best_round": self.best_round,
            "best_rho": self.best_rho,
            "total_rounds": len(self.history),
            "rho_curve": [h["l3_metrics"]["spearman_rho"] for h in history_clean],
            "auc_curve": [h["l2_metrics"]["auc"] for h in history_clean],
            "f1_curve": [h["l2_metrics"]["f1"] for h in history_clean],
        }
        with open(self.results_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"历史记录已保存到 {self.results_dir}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="SHAPLoop 主实验")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--granularity", default=None)
    parser.add_argument("--feedback-format", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    loop = SHAPLoop(config_path=args.config)

    # 支持命令行覆盖
    if args.rounds is not None:
        loop.max_rounds = args.rounds
    if args.granularity is not None:
        loop.granularity = args.granularity
    if args.feedback_format is not None:
        loop.feedback_format = args.feedback_format
    if args.seed is not None:
        loop.seed = args.seed
        np.random.seed(args.seed)

    result = loop.run(exp_name=args.exp_name)
    print(f"\nDone: best ρ={result['best_rho']:.4f} at Round {result['best_round']}")
    print(f"Results: {result['results_dir']}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    main()
