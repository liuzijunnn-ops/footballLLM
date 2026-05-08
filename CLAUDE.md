# CLAUDE.md

## 环境
- Conda 环境: `shapfd` (Python 3.10, 服务器)
- 本地: `synthetic_data` (Python 3.11, Mac, /opt/miniconda3/envs/synthetic_data)
- 激活: `conda activate shapfd` (服务器) / `conda activate synthetic_data` (Mac)
- GPU 依赖 (vLLM, torch): 仅 GPU 服务器需要，Mac 上跳过
- 核心依赖: xgboost==2.1.4, shap, scikit-learn, scipy, pandas, numpy, pyarrow, PyYAML, sdv

## 项目概述
Football-LLM → SHAPLoop: 将闭环 SHAP 反馈引入 LLM 表格数据合成。核心问题：**LLM 一次生成合成数据后，能不能通过下游模型的 SHAP 诊断结果来定向修正，让下一轮生成更好？**

不是"评估合成数据好不好"，而是"让 LLM 学会生成更好的合成数据"。

## 核心方法：SHAPLoop

闭环: LLM → 合成数据 → XGBoost → SHAP诊断 → 自然语言反馈 → LLM修正重生成 → 循环

三阶段架构（借鉴 LoopTool）：
- **Diagnose**: SHAP 对比——学生模型在哪些特征上偏离了 Oracle
- **Verify**: 统计检验确认 SHAP 差异显著
- **Expand**: LLM 接收三级反馈（排名/单特征/交互），定向修正生成策略

## 技术栈
- LLM 推理: vLLM + Qwen2.5-7B-Instruct (GPU2, spawn mp method)
- 分类器: XGBoost 2.1.4 + TreeSHAP (GPU3)
- 传统基线: TVAE, CTGAN, Bootstrap (GPU1)
- 分析: SHAP, scipy, scikit-learn
- 数据处理: pandas, numpy

## 硬件
- 4x RTX 4090D 48GB
- GPU0: 闲置 / 14B 消融
- GPU1: CTGAN / TVAE 训练
- GPU2: Qwen2.5-7B-Instruct (vLLM) — SHAPLoop 生成器
- GPU3: XGBoost + TreeSHAP — SHAPLoop 诊断引擎
- vLLM 必须用 spawn multiprocessing：`VLLM_WORKER_MULTIPROC_METHOD=spawn`（fork 破坏 CUDA 上下文）
- 服务器断外网，模型通过 modelscope 下载到本地 `~/models/`

## 数据
- dataset/data.csv: 800条, 17列(删Height/Weight), 1目标 (Injury_Next_Season 0/1, 50:50)
- 划分: Train 480 / Val 160 / Test 160 (stratified)
- 强特征: Stress, Sleep, Balance, Sprint, Reaction, Knee (Cohen's d > 1.0)
- 弱特征: Training_Hours, Matches, Age, BMI

## 实验结果（seed=42）

### SHAPLoop 跨轮次
| Round | SHAP ρ | AUC | 说明 |
|-------|--------|-----|------|
| 0 | 0.352 | 0.597 | 冷启动（含统计约束） |
| **1** | **0.540** | **0.720** | **第一次反馈，峰值** |
| 2 | 0.331 | 0.554 | 过度修正 |
| 3 | 0.503 | 0.741 | 恢复未超 R1 |

### 基线
| 方法 | AUC | SHAP ρ | L1 H↓ |
|------|-----|--------|-------|
| Oracle (Real) | 0.992 | 1.000 | 0 |
| Bootstrap | 0.998 | 0.944 | 0.072 |
| TVAE | 0.925 | 0.624 | 0.224 |
| **SHAPLoop R1** | **0.720** | **0.540** | — |
| SHAPLoop R0 | 0.597 | 0.352 | — |
| CTGAN | 0.528 | 0.282 | 0.216 |

### 核心发现
1. **闭环反馈有效** — ρ +53%, AUC +21% (R0→R1)
2. **Agentic XAI 模式复现** — Round 1 峰值后退化
3. **7B 天花板** — 低于 TVAE，需要 14B 或混合方法

## 实验设计

### 主实验（5个核心问题）
- Q1: 闭环反馈能提升知识保真度吗？→ SHAP Spearman ρ 跨轮次变化 ✅ 已确认 (+53%)
- Q2: L3 提升能否转化为 L2 提升？→ AUC 跨轮次 ✅ 已确认 (+21%)
- Q3: 是否存在 Agentic XAI 式的"先升后降"？→ 收敛性分析 ✅ 已确认 (R1 峰值)
- Q4: 反馈效率——闭环 1x 能否超越无反馈 3x？→ 待验证
- Q5: L1 分布保真度是否随反馈改善？→ 待验证

### 消融
- A1: 反馈粒度 (排名 only / +单特征 / +交互)
- A2: 反馈格式 (自然语言 / JSON / 混合)
- A3: 合成比例 (0.5x/1x/2x/3x)
- A4: Temperature (0.3/0.7/1.0/1.3)
- A5: Oracle 比较对象

### 基线
- Oracle (XGBoost on Real) — 理论上界
- Round 0 (One-Shot LLM, 无反馈) — 核心基线
- CTGAN, TVAE, Bootstrap

### 训练协议
- P1 (Syn→Real): 仅合成数据训练, Real Test 评估
- P2 (Real+Syn): Real Train + 合成, Real Test 评估

## 三层评估
- L1 分布保真度: Hellinger, MMD², Correlation Diff
- L2 任务保真度: AUC, F1, Balanced Acc, AUPRC
- L3 知识保真度 (核心): SHAP Spearman ρ, Kendall τ, Top-3/5 Overlap, Sign Agreement
- 综合: SHAPLoop-Score = 0.15×L1 + 0.35×L2 + 0.50×L3

## 关键决策
- L3 既是评估指标也是优化目标——和传统合成数据评估有本质区别
- 每轮独立生成 480 条（替换而非叠加），保证跨轮次比较公平
- 分批生成（40条/批 × 20批），LLM 无法一次输出 480 行
- Prompt 注入真实数据统计特征（范围/均值/受伤组对比）——比抽象 domain knowledge 有效
- xgboost 必须用 2.1.4（3.x 和 SHAP 不兼容）
- vLLM spawn mode 必须手动设置，fork 破坏 CUDA 上下文
- 固定 seed=42，所有随机过程设 random_state
- Early stopping: 连续 2 轮 ρ 不提升或 |Δρ| < 0.02 则停止
- 最大 5 轮（基于 Agentic XAI 的 3-4 轮峰值发现）

## 参考论文
- LoopTool (2511.09148v2): 闭环数据合成在 NLP tool calling 的验证
- Agentic XAI (2512.21066v3): SHAP+LLM 迭代，Round 3-4 峰值后退化

## 论文叙事线
闭环 SHAP 反馈 → 不是评估合成数据，是让 LLM 学会生成更好的合成数据 → 把 L3 从评估指标升级为优化信号 → 7B 天花板明确，但范式通用

## 运行命令

### 服务器
```bash
conda activate shapfd
cd ~/project2/footballLLM

# 预处理（必须先跑）
python3 -m src.preprocess

# 主实验
python3 -m src.feedback_loop --config config.yaml --exp-name "xxx" --seed 42

# 基线
bash experiments/run_baselines.sh

# 消融
bash experiments/run_ablation.sh
```

### Mac（仅预处理 + 评估，无 LLM）
```bash
conda activate synthetic_data
python3 -m src.preprocess
```
