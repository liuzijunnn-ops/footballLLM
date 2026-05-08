#!/bin/bash
# SHAPLoop 主实验: 预处理 + 3 seeds × 5 轮反馈闭环
set -e

echo "=========================================="
echo "SHAPLoop 主实验"
echo "=========================================="

cd "$(dirname "$0")/.."

# Step 1: 数据预处理 + Oracle 基线
echo "[1/3] 数据预处理 + Oracle 基线..."
python3 -m src.preprocess --config config.yaml

# Step 2: SHAPLoop 主实验 (3 seeds)
echo "[2/3] SHAPLoop 反馈闭环 (3 seeds)..."
for seed in 42 123 456; do
    echo "--- Seed=$seed ---"
    python3 -m src.feedback_loop \
        --config config.yaml \
        --exp-name "20260507_shapfd_main_seed${seed}" \
        --seed $seed \
        --rounds 5
done

# Step 3: 汇总分析
echo "[3/3] 汇总 3 seeds 结果..."
python3 << 'PYEOF'
import json
import numpy as np
from pathlib import Path

results_dir = Path("results")
seeds = [42, 123, 456]

all_curves = []
for seed in seeds:
    matches = list(results_dir.glob(f"*seed{seed}*/summary.json"))
    if matches:
        with open(matches[0]) as f:
            data = json.load(f)
        all_curves.append(data["rho_curve"])
        print(f"Seed {seed}: best ρ={data['best_rho']:.4f} at Round {data['best_round']}")

if all_curves:
    max_len = max(len(c) for c in all_curves)
    padded = [c + [c[-1]] * (max_len - len(c)) for c in all_curves]
    mean_curve = np.mean(padded, axis=0)
    std_curve = np.std(padded, axis=0)

    print("\n跨 Seed 均值:")
    for r in range(max_len):
        print(f"  Round {r}: ρ = {mean_curve[r]:.4f} ± {std_curve[r]:.4f}")

    best_r = np.argmax(mean_curve)
    print(f"\n最佳轮次: Round {best_r} (ρ = {mean_curve[best_r]:.4f})")
PYEOF

echo ""
echo "主实验完成。结果在 results/ 目录下。"
