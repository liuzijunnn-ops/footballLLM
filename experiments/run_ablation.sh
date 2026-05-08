#!/bin/bash
# SHAPLoop 消融实验
# A1: 反馈粒度, A2: 反馈格式, A3: 合成比例, A4: Temperature
set -e

cd "$(dirname "$0")/.."

echo "=========================================="
echo "SHAPLoop 消融实验"
echo "=========================================="

# A1: 反馈粒度
echo ""
echo "--- A1: 反馈粒度 ---"
for granularity in ranking feature full; do
    echo "粒度=$granularity"
    python3 -m src.feedback_loop \
        --config config.yaml \
        --exp-name "ablation_granularity_${granularity}" \
        --granularity $granularity \
        --rounds 5 \
        --seed 42
done

# A2: 反馈格式
echo ""
echo "--- A2: 反馈格式 ---"
for fmt in natural json mixed; do
    echo "格式=$fmt"
    python3 -m src.feedback_loop \
        --config config.yaml \
        --exp-name "ablation_format_${fmt}" \
        --feedback-format $fmt \
        --rounds 5 \
        --seed 42
done

# A3: 合成比例 (修改 config 中的 n_generate)
echo ""
echo "--- A3: 合成比例 ---"
for ratio in 0.5 1.0 2.0 3.0; do
    n_samples=$(python3 -c "print(int(480 * $ratio))")
    echo "比例=${ratio}x (n=$n_samples)"
    python3 -m src.feedback_loop \
        --config config.yaml \
        --exp-name "ablation_ratio_${ratio}x" \
        --rounds 3 \
        --seed 42
    # Note: 需要手动修改 n_generate 或通过代码设置
done

# A4: Temperature
echo ""
echo "--- A4: Temperature ---"
for temp in 0.3 0.7 1.0 1.3; do
    echo "Temperature=$temp"
    # 通过修改 LLM generator 的 temperature
    python3 -c "
from src.feedback_loop import SHAPLoop
loop = SHAPLoop('config.yaml')
loop._get_generator().set_temperature($temp)
result = loop.run(exp_name='ablation_temp_${temp}')
print(f'Temp=${temp}: best ρ={result[\"best_rho\"]:.4f}')
"
done

echo ""
echo "消融实验完成。结果在 results/ 目录下。"
