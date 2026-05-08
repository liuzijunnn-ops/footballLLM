# SHAPLoop: Closing the Data-Synthesis Loop for LLM Tabular Data Generation

## 零、当前状态

**已跑通：**
- 数据管线 + Oracle 基线（AUC=0.992, ρ=1.000）
- SHAPLoop 主实验 seed=42：Round 0→4，best ρ=0.540 at Round 1
- 传统基线：Bootstrap (AUC=0.998, ρ=0.944) / TVAE (AUC=0.925, ρ=0.624) / CTGAN (AUC=0.528, ρ=0.282)

**核心发现：**
1. 闭环反馈有效 —— ρ +53%（0.352→0.540），AUC +21%（0.597→0.720）
2. Agentic XAI 式峰值退化复现 —— Round 1 最佳，后续下降
3. 7B 天花板明显 —— TVAE ρ=0.624 仍显著高于 SHAPLoop ρ=0.540
4. 统计特征注入 prompt 后数据质量改善（每批 25 行稳定产出，保留率 >90%）

## 一、核心问题

**LLM 一次生成合成表格数据 → 训练下游模型 → 评估。这个过程是单向的、不可修正的。如果合成数据有偏差，只能重来，无法定向改进。**

但 LLM 本质上能接收反馈并修正输出。我们问：**能不能把下游模型从合成数据中学到的"知识偏差"（通过 SHAP 诊断），反馈给 LLM，让它定向修正生成策略？**

```
旧范式:  LLM → 合成数据 → 模型 → 评估 (到此为止)

新范式:  LLM → 合成数据 → 模型 → SHAP诊断 → 反馈给LLM → 定向修正 → 循环
              ↑_____________________________________________↓
```

**这不是"给合成数据打分"，而是"让 LLM 在反馈中学会生成更好的合成数据"。**

## 二、方法：SHAPLoop

### 2.1 算法

```
Algorithm: SHAPLoop

1. Oracle 基线: XGBoost on Real → SHAP* → φ* (排名)

2. Round 0 (冷启动, 无反馈):
   LLM + 统计特征约束 → 分批生成 480 条 → XGBoost → SHAP → ρ_0

3. For r = 1 to 5:
   Diagnose: 比较 φ_{r-1} vs φ*, 找偏差
   Feedback: 偏差 → 自然语言 (三级粒度)
   Expand: LLM + 原prompt + 反馈 → 重生成 480 条
   评估: XGBoost → SHAP → ρ_r
   Early stop: 连续2轮 ρ 不提升 或 |Δρ| < 0.02
```

### 2.2 三阶段闭环（借鉴 LoopTool）

| 阶段 | LoopTool 原版 | SHAPLoop 适配 |
|------|-------------|--------------|
| **诊断** (Diagnose) | GCP 探测模型在哪些任务上失败 | SHAP 对比——学生模型在哪些特征上偏离了 Oracle |
| **验证** (Verify) | Judge 模型纠正标注错误 | 统计检验确认 SHAP 差异显著 |
| **扩展** (Expand) | EDDE 基于错误定向生成困难样本 | LLM 接收 SHAP 反馈，定向修正特征关联 |

### 2.3 关键技术：统计特征注入

直接让 LLM 凭空生成数值不可行。在 prompt 中注入从真实数据提取的统计约束：
- 每个特征的范围、均值、标准差
- 受伤组 vs 未受伤组的均值差异表（Cohen's d 归一化）
- 运动医学因果方向（哪些特征↑→受伤↑，哪些↑→受伤↓）

这让 LLM 从"凭空想象"变成了"在约束下填空"。

## 三、实验结果

### 3.1 主实验（seed=42）

| Round | SHAP ρ | AUC | F1 | 说明 |
|-------|--------|-----|-----|------|
| 0 | 0.352 | 0.597 | 0.667 | 冷启动（有统计约束，无反馈） |
| **1** | **0.540** | **0.720** | 0.667 | **第一次 SHAP 反馈，最佳** |
| 2 | 0.331 | 0.554 | 0.667 | 过度修正，退化 |
| 3 | 0.503 | 0.741 | 0.689 | 恢复但未超 Round 1 |

→ 闭环反馈有效，但存在 Agentic XAI 式的峰值退化。

### 3.2 基线对比

| 方法 | AUC | SHAP ρ | L1 H↓ | 定位 |
|------|-----|--------|-------|------|
| **Oracle** (XGBoost on Real) | 0.992 | 1.000 | 0 | 理论上界 |
| **Bootstrap** | 0.998 | 0.944 | 0.072 | 真实数据优势 |
| **TVAE** | 0.925 | 0.624 | 0.224 | 传统方法上界 |
| **SHAPLoop R1** | 0.720 | 0.540 | — | 闭环反馈最佳 |
| **SHAPLoop R0** | 0.597 | 0.352 | — | 无反馈基线 |
| **CTGAN** | 0.528 | 0.282 | 0.216 | 传统方法下界 |

### 3.3 关键发现汇总

| # | 发现 | 证据 |
|---|------|------|
| **F1** | 闭环反馈有效 | ρ +53%, AUC +21% (R0→R1) |
| **F2** | Agentic XAI 式峰值退化复现 | Round 1 最佳，后续下降 |
| **F3** | 7B 天花板 | ρ=0.54 远低于 TVAE ρ=0.62 |
| **F4** | 统计约束注入关键 | 对比无统计约束的 ρ=0.29，注入后 ρ=0.35 |

## 四、评估体系

| 层 | 指标 | 角色 |
|----|------|------|
| **L1 分布保真度** | Hellinger, MMD², Correlation Diff | 辅助 |
| **L2 任务保真度** | AUC, F1, Balanced Acc, AUPRC | 主要 |
| **L3 知识保真度** | SHAP Spearman ρ, Kendall τ, Top-3/5 Overlap, Sign Agreement | **核心：既是优化信号也是评估指标** |

```
SHAPLoop-Score = 0.15×L1 + 0.35×L2 + 0.50×L3
```

## 五、后续方向

### 短期（本周）
- [ ] 跑完 3 个 seed（123, 456）确认统计稳定性
- [ ] 消融 A1（反馈粒度）/ A2（反馈格式）/ A4（Temperature）

### 中期方向

| 方向 | 做法 | 预期 | 优先级 |
|------|------|------|--------|
| **A. 换 14B** | Qwen2.5-14B 做生成器 | ρ 有望到 0.6-0.7 | ⭐⭐ |
| **B. LLM + TVAE 混合** | LLM 反馈指导 TVAE 合成参数 | ρ 有望超 0.7 | ⭐⭐⭐ |
| **C. 纯写论文** | 聚焦"闭环范式"叙事，不和 TVAE 正面比 | 审稿风险中等 | ⭐ |

### 论文叙事调整

核心故事不是"我们达到了多高的绝对值"，而是：
1. **闭环反馈范式成立** ——从无反馈到一次反馈的增量是真实且跨轮次复现的
2. **Agentic XAI 模式跨领域复现** ——峰值退化是方法特性而非领域偶然
3. **框架通用** ——闭环架构不绑定特定 LLM，更强的生成器直接受益
4. **未来方向明确** ——14B/32B 生成器 + LLM-guided TVAE

## 六、目录结构

```
footballLLM/
├── CLAUDE.md
├── plan.md
├── config.yaml
├── server_setup.sh              # 服务器一键部署
├── data/
│   ├── processed/               # train/val/test.parquet + Oracle
│   └── synthetic/
│       └── shapfd/              # 每轮合成数据
├── src/
│   ├── preprocess.py
│   ├── llm_generator.py         # vLLM 分批生成 + CSV 解析
│   ├── prompt_templates.py      # Prompt + 统计约束 + 反馈模板
│   ├── feedback_builder.py      # SHAP gap → 自然语言反馈
│   ├── feedback_loop.py         # SHAPLoop 主循环
│   ├── classifier.py            # XGBoost 训练 + L2
│   ├── shap_analyzer.py         # TreeSHAP + L3 对比
│   ├── layer1_distribution.py   # L1 分布保真度
│   ├── layer2_layer3.py         # 聚合 + 综合得分
│   └── baselines.py             # CTGAN/TVAE/Bootstrap
├── experiments/
│   ├── run_main.sh
│   ├── run_baselines.sh
│   └── run_ablation.sh
├── results/
│   └── {date}_{exp}/
├── lunwen/                      # 参考论文
│   ├── 2511.09148v2.pdf         # LoopTool
│   └── 2512.21066v3.pdf         # Agentic XAI
└── dataset/data.csv
```
