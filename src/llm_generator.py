"""vLLM 批量推理封装：分批生成 + CSV 解析 + 宽松校验。"""

import logging
import re
import time
from io import StringIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class LLMGenerator:
    """vLLM 推理封装，分批生成合成表格数据。"""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        temperature: float = 1.0,
        top_p: float = 0.95,
        max_tokens: int = 4096,
        gpu: int = 2,
        tensor_parallel_size: int = 1,
        max_model_len: int = 8192,
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.gpu = gpu
        self.llm = None
        self.sampling_params = None

        self._vllm_kwargs = dict(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=0.90,
            trust_remote_code=True,
        )

    def _ensure_loaded(self):
        if self.llm is not None:
            return

        import os
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        from vllm import LLM, SamplingParams

        logger.info(f"加载模型 {self.model_name} 到 GPU {self.gpu}...")
        t0 = time.time()
        self.llm = LLM(**self._vllm_kwargs)
        self.sampling_params = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )
        logger.info(f"模型加载完成 ({time.time() - t0:.0f}s)")

    def _generate_one_batch(
        self,
        system_prompt: str,
        user_prompt: str,
        batch_size: int,
        debug_dir: Optional[Path] = None,
    ) -> pd.DataFrame:
        """单次生成。"""
        self._ensure_loaded()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.llm.get_tokenizer().apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        outputs = self.llm.generate([prompt], self.sampling_params)
        raw_text = outputs[0].outputs[0].text

        if debug_dir:
            debug_dir.mkdir(parents=True, exist_ok=True)
            ts = int(time.time())
            (debug_dir / f"raw_output_{ts}.txt").write_text(raw_text)

        return self._parse_csv(raw_text)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        n_samples: int,
        batch_size: int = 120,
        max_retries: int = 6,
        debug_dir: Optional[Path] = None,
    ) -> pd.DataFrame:
        """分批生成合成数据，直到攒够 n_samples 或无新样本。

        Args:
            system_prompt: 系统级 prompt
            user_prompt: 用户级 prompt
            n_samples: 目标样本数
            batch_size: 每批生成请求的样本数
            max_retries: 最大重试批次数
            debug_dir: 保存原始 LLM 输出的目录
        """
        all_rows = []
        seen_hashes = set()
        total_tokens = 0

        for attempt in range(max_retries):
            needed = n_samples - len(all_rows)
            if needed <= 0:
                break

            # 动态调整每批请求数
            bs = min(batch_size, needed + 20)

            # 更新用户 prompt 中的目标数
            user_prompt_i = user_prompt.replace(
                f"生成 {n_samples} 个", f"生成 {bs} 个"
            ).replace(
                f"generate {n_samples}", f"generate {bs}"
            )

            logger.info(
                f"批次 {attempt+1}/{max_retries}: 请求 {bs} 个 (已收集 {len(all_rows)})"
            )
            t0 = time.time()
            try:
                df = self._generate_one_batch(system_prompt, user_prompt_i, bs, debug_dir)
            except Exception as e:
                logger.warning(f"批次 {attempt+1} 生成失败: {e}")
                continue

            gen_time = time.time() - t0
            n_before = len(all_rows)

            for _, row in df.iterrows():
                row_hash = hash(tuple(row.values))
                if row_hash not in seen_hashes:
                    seen_hashes.add(row_hash)
                    all_rows.append(row)

            n_new = len(all_rows) - n_before
            logger.info(
                f"批次 {attempt+1}: {len(df)} 解析行, {n_new} 新行 "
                f"({gen_time:.0f}s, 累计 {len(all_rows)}/{n_samples})"
            )

            # 如果这批产出太少，提前终止
            if n_new < 5 and attempt >= 2:
                logger.warning("连续产出太少，停止重试")
                break

        if not all_rows:
            raise ValueError("未能生成任何有效样本")

        result = pd.DataFrame(all_rows).reset_index(drop=True)
        result = self._validate(result, n_samples)

        logger.info(
            f"生成完成: {len(result)}/{n_samples} 有效样本 "
            f"(保留率 {len(result)/max(n_samples,1)*100:.0f}%)"
        )
        return result

    def _parse_csv(self, raw_text: str) -> pd.DataFrame:
        """解析 LLM 输出的 CSV 文本。"""
        text = raw_text.strip()

        # 去 markdown 代码块
        text = re.sub(r"^```(?:csv)?\s*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)

        lines = text.split("\n")
        csv_lines = []

        for line in lines:
            line = line.strip()
            if not line:
                continue
            if "," in line and not line.startswith("#") and not line.startswith("//"):
                csv_lines.append(line)

        if not csv_lines:
            raise ValueError(f"LLM 输出未找到有效 CSV 数据:\n{raw_text[:500]}")

        # 第一行是列名，跳过重复的列名行
        header = csv_lines[0]
        data_lines = []
        for line in csv_lines[1:]:
            # 跳过看起来像列名的行
            if any(
                kw in line.lower()
                for kw in ["age,", "position,", "training_hours", "injury_next"]
            ):
                continue
            data_lines.append(line)

        if not data_lines:
            raise ValueError(f"只有列名，无数据行")

        try:
            df = pd.read_csv(StringIO(header + "\n" + "\n".join(data_lines)))
        except Exception as e:
            # 宽松模式: 逐行解析
            logger.warning(f"标准 CSV 解析失败 ({e})，尝试宽松解析...")
            df = self._parse_csv_lenient(header, data_lines)

        return df

    def _parse_csv_lenient(self, header: str, data_lines: list[str]) -> pd.DataFrame:
        """宽松 CSV 解析: 逐行处理，跳过坏行。"""
        cols = [c.strip() for c in header.split(",")]
        rows = []

        for line in data_lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == len(cols):
                rows.append(parts)

        if not rows:
            raise ValueError("宽松解析也未找到有效行")

        return pd.DataFrame(rows, columns=cols)

    def _validate(self, df: pd.DataFrame, expected_n: int) -> pd.DataFrame:
        """校验合成数据 (宽松模式)。"""
        required_cols = [
            "Age", "Position", "Training_Hours_Per_Week", "Matches_Played_Past_Season",
            "Previous_Injury_Count", "Knee_Strength_Score", "Hamstring_Flexibility",
            "Reaction_Time_ms", "Balance_Test_Score", "Sprint_Speed_10m_s",
            "Agility_Score", "Sleep_Hours_Per_Night", "Stress_Level_Score",
            "Nutrition_Quality_Score", "Warmup_Routine_Adherence", "Injury_Next_Season", "BMI",
        ]

        # 列名兼容
        df.columns = [c.strip() for c in df.columns]

        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"缺失列: {missing}")

        df = df[required_cols].copy()
        df = df.drop_duplicates()

        # 强制类型转换
        int_cols = [
            "Age", "Matches_Played_Past_Season", "Previous_Injury_Count",
            "Warmup_Routine_Adherence", "Injury_Next_Season",
        ]
        for c in int_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").round().astype("Int64")

        float_cols = [
            "Training_Hours_Per_Week", "Knee_Strength_Score", "Hamstring_Flexibility",
            "Reaction_Time_ms", "Balance_Test_Score", "Sprint_Speed_10m_s",
            "Agility_Score", "Sleep_Hours_Per_Night", "Stress_Level_Score",
            "Nutrition_Quality_Score", "BMI",
        ]
        for c in float_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        df = df.dropna()

        # Position 清洗
        valid_positions = {"Defender", "Midfielder", "Forward", "Goalkeeper"}
        df = df[df["Position"].str.strip().str.title().isin(valid_positions)]

        # 0/1 列 clamp
        for c in ["Injury_Next_Season", "Warmup_Routine_Adherence"]:
            df[c] = df[c].clip(0, 1).astype(int)

        # 宽松的数值范围
        df = df[(df["Age"] >= 15) & (df["Age"] <= 45)]
        df = df[(df["BMI"] >= 14) & (df["BMI"] <= 40)]

        # 整数列转 int
        for c in int_cols:
            df[c] = df[c].astype(int)

        return df.reset_index(drop=True)

    def set_temperature(self, temperature: float):
        self.temperature = temperature
        if self.llm is not None:
            from vllm import SamplingParams
            self.sampling_params = SamplingParams(
                temperature=temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
