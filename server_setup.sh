#!/bin/bash
# ============================================================
# SHAPLoop 服务器一键部署 + 运行脚本
# 适用于 4x RTX 4090D 服务器
# ============================================================
set -e

echo "=========================================="
echo "SHAPLoop 服务器部署"
echo "=========================================="

# ---- 配置 (按需修改) ----
CONDA_ENV_NAME="shapfd"
PYTHON_VER="3.10"
PROJECT_DIR="$HOME/footballLLM"
MODEL_DIR="$HOME/models"

# ============================================================
# Step 1: 创建 conda 环境
# ============================================================
echo "[1/6] 创建 conda 环境: $CONDA_ENV_NAME (Python $PYTHON_VER)..."
if conda info --envs | grep -q "^$CONDA_ENV_NAME "; then
    echo "  环境已存在，跳过"
else
    conda create -n $CONDA_ENV_NAME python=$PYTHON_VER -y
fi

eval "$(conda shell.bash hook)"
conda activate $CONDA_ENV_NAME

# ============================================================
# Step 2: 安装 Python 依赖
# ============================================================
echo "[2/6] 安装 Python 依赖 (清华镜像)..."

# 国内服务器用清华镜像
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple 2>/dev/null || true

# GPU 核心
echo "  -> PyTorch CUDA 12.1..."
pip install torch --index-url https://download.pytorch.org/whl/cu121 --timeout 600

echo "  -> vLLM (较大，耐心等待)..."
pip install vllm --timeout 600

echo "  -> XGBoost + SHAP..."
pip install xgboost shap --timeout 120

# 数据处理
echo "  -> 数据处理组件..."
pip install pandas numpy scipy scikit-learn pyarrow pyyaml --timeout 120

# 传统基线
echo "  -> SDV..."
pip install sdv --timeout 120

# 确保版本
echo "  验证关键包..."
python3 -c "
import torch; print(f'  torch {torch.__version__}, CUDA={torch.cuda.is_available()}')
import xgboost; print(f'  xgboost {xgboost.__version__}')
import shap; print(f'  shap {shap.__version__}')
import vllm; print(f'  vllm {vllm.__version__}')
print('  依赖检查通过')
"

# ============================================================
# Step 3: 下载 Qwen2.5-7B-Instruct
# ============================================================
echo "[3/6] 下载 Qwen2.5-7B-Instruct..."
MODEL_PATH="$MODEL_DIR/Qwen2.5-7B-Instruct"

if [ -d "$MODEL_PATH" ]; then
    echo "  模型已存在: $MODEL_PATH"
else
    mkdir -p "$MODEL_DIR"
    # 如果网络不好，也可以用 modelscope
    # pip install modelscope && python3 -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct', cache_dir='$MODEL_DIR')"
    pip install huggingface_hub -q
    huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir "$MODEL_PATH"
fi

# ============================================================
# Step 4: 上传项目代码
# ============================================================
echo "[4/6] 确认项目文件..."
# 把本地的 footballLLM 目录整个复制到服务器 $PROJECT_DIR
# 如果你用 rsync:
#   rsync -avz --exclude '.git' --exclude '__pycache__' ./ user@server:$PROJECT_DIR/
# 或者直接 git clone

if [ ! -d "$PROJECT_DIR" ]; then
    echo "  错误: $PROJECT_DIR 不存在，请先上传项目代码"
    echo "  提示: rsync -avz ./ user@server:$PROJECT_DIR/"
    exit 1
fi

cd "$PROJECT_DIR"

# ============================================================
# Step 5: 更新 config.yaml 中的模型路径
# ============================================================
echo "[5/6] 更新配置..."
python3 << PYEOF
import yaml

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

# 更新模型路径
cfg["llm"]["model_name"] = "$MODEL_PATH"

with open("config.yaml", "w") as f:
    yaml.dump(cfg, f, default_flow_style=False)

print("  config.yaml 已更新")
PYEOF

# ============================================================
# Step 6: 运行实验
# ============================================================
echo "[6/6] 运行实验..."

# Phase 1: 预处理
echo "  >>> Phase 1: 数据预处理 + Oracle 基线"
python3 -m src.preprocess --config config.yaml

# Phase 2: 传统基线 (后台跑，不阻塞主实验)
echo "  >>> Phase 2: 传统基线 (GPU1 后台)"
bash experiments/run_baselines.sh &
BASELINE_PID=$!

# Phase 3: SHAPLoop 主实验
echo "  >>> Phase 3: SHAPLoop 主实验 (GPU2+GPU3)"
bash experiments/run_main.sh

# 等基线完成
echo "  等待基线完成..."
wait $BASELINE_PID

# Phase 4: 消融
echo "  >>> Phase 4: 消融实验"
bash experiments/run_ablation.sh

echo ""
echo "=========================================="
echo "全部实验完成！"
echo "结果目录: $PROJECT_DIR/results/"
echo "=========================================="
