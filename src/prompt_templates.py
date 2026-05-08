"""Prompt 模板：基础生成 + 统计约束 + 三级 SHAP 反馈。"""

import numpy as np
import pandas as pd
from typing import Optional


# ============================================================
# 从真实数据提取统计约束
# ============================================================
def extract_statistics(df: pd.DataFrame, target: str = "Injury_Next_Season") -> str:
    """从真实数据提取特征统计，注入 prompt。"""
    lines = []
    lines.append("## 真实数据统计特征（请严格遵循）")

    # 每个特征的取值范围和均值
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.select_dtypes(exclude=[np.number]).columns

    lines.append("\n### 数值特征的范围和均值")
    for col in numeric_cols:
        if col == target:
            continue
        vals = df[col]
        lines.append(
            f"- {col}: 范围 [{vals.min():.1f}, {vals.max():.1f}], "
            f"均值={vals.mean():.1f}, 标准差={vals.std():.1f}"
        )

    lines.append("\n### 关键：受伤 vs 未受伤群体对比")
    injured = df[df[target] == 1]
    healthy = df[df[target] == 0]

    # Top 区分特征
    diffs = []
    for col in numeric_cols:
        if col == target:
            continue
        mean_inj = injured[col].mean()
        mean_hea = healthy[col].mean()
        diff_pct = (mean_inj - mean_hea) / df[col].std() * 100  # 标准化差
        diffs.append((col, mean_inj, mean_hea, diff_pct))

    diffs.sort(key=lambda x: abs(x[3]), reverse=True)

    lines.append("| 特征 | 受伤组均值 | 未受伤组均值 | 差异(%标准差) |")
    lines.append("|------|----------|------------|------------|")
    for col, m_i, m_h, d in diffs[:12]:
        direction = "↑" if d > 0 else "↓"
        lines.append(f"| {col} | {m_i:.1f} | {m_h:.1f} | {direction}{abs(d):.0f}% |")

    lines.append(f"\n### 类别特征分布")
    for col in cat_cols:
        if col == target:
            continue
        lines.append(f"- {col}: {sorted(df[col].unique())}")

    lines.append(f"\n### 受伤率: {df[target].mean():.1%} ({df[target].sum():.0f}/{len(df)})")

    return "\n".join(lines)


# ============================================================
# 运动医学领域知识
# ============================================================
DOMAIN_KNOWLEDGE = """
## 运动医学背景知识

### 因果关系（必须在生成数据中体现）:
- **Stress_Level_Score ↑ → Injury_Next_Season ↑**: 心理压力削弱免疫和神经肌肉控制
- **Sleep_Hours_Per_Night ↑ → Injury_Next_Season ↓**: 充足睡眠促进肌肉修复
- **Previous_Injury_Count ↑ → Injury_Next_Season ↑**: 旧伤复发和新伤风险
- **Reaction_Time_ms ↑ → Injury_Next_Season ↑**: 反应变慢意味着神经肌肉控制下降
- **Balance_Test_Score ↑ → Injury_Next_Season ↓**: 好平衡→关节稳定性高
- **Hamstring_Flexibility ↑ → Injury_Next_Season ↓**: 柔韧性防止肌肉拉伤
- **Knee_Strength_Score ↑ → Injury_Next_Season ↓**: 膝关节力量保护 ACL
- **Nutrition_Quality_Score ↑ → Injury_Next_Season ↓**: 营养影响肌肉骨骼健康

### 特征间关联:
- Previous_Injury_Count 高通常伴随 Knee_Strength_Score 偏低
- Stress_Level_Score 高通常伴随 Sleep_Hours_Per_Night 偏低
- 年龄增长→Reaction_Time_ms 增加, Balance_Test_Score 下降
- Training_Hours_Per_Week 8-12 为最优区间
"""

# ============================================================
# 基础 Prompt 模板
# ============================================================
BASE_SYSTEM_PROMPT = """你是一个运动医学数据合成专家。你的任务是生成逼真的足球运动员训练数据。

你需要生成的数据包含以下列 (CSV格式):
{columns}

{DOMAIN_KNOWLEDGE}

{statistics}

### 生成规则:
1. 每个样本的特征值必须在上述统计范围内
2. **最重要**: 受伤样本(1)和未受伤样本(0)的特征均值差异必须与上表一致
3. 特征之间的关联必须符合运动医学逻辑和统计约束
4. Position 必须是 Defender, Midfielder, Forward 或 Goalkeeper 之一
5. Warmup_Routine_Adherence 是 0 或 1
6. Injury_Next_Season 和 Warmup_Routine_Adherence 没有小数！
7. 生成大约 50:50 的受伤/未受伤比例
8. 控制CSV格式，不要输出任何解释

### 示例：如果你要生成一个 Injury_Next_Season=1 的样本，特征应该偏向受伤组均值；生成 Injury_Next_Season=0 则偏向未受伤组均值。

只输出CSV数据。"""

BASE_USER_PROMPT = """以下是 {n_examples} 个真实运动员数据样本作为参考:

{few_shot_examples}

现在请生成 {n_samples} 个新的合成样本，严格遵循统计约束。只输出CSV格式的数据。"""


def build_few_shot_examples(df, n_examples: int = 5, random_state: int = 42) -> str:
    """从真实数据中采样 Few-shot 示例。"""
    samples = df.sample(n=min(n_examples, len(df)), random_state=random_state)
    columns = list(samples.columns)
    header = ",".join(columns)
    rows = []
    for _, row in samples.iterrows():
        values = [str(row[c]) for c in columns]
        rows.append(",".join(values))
    return header + "\n" + "\n".join(rows)


def build_base_prompt(
    columns: list[str],
    n_samples: int,
    few_shot_df: pd.DataFrame,
    n_examples: int = 5,
) -> tuple[str, str]:
    """构建基础生成 Prompt (Round 0 使用)。"""
    few_shot_text = build_few_shot_examples(few_shot_df, n_examples)
    stats_text = extract_statistics(few_shot_df)

    system = BASE_SYSTEM_PROMPT.format(
        columns=",".join(columns),
        DOMAIN_KNOWLEDGE=DOMAIN_KNOWLEDGE,
        statistics=stats_text,
        n_samples=n_samples,
    )

    user = BASE_USER_PROMPT.format(
        n_examples=n_examples,
        few_shot_examples=few_shot_text,
        n_samples=n_samples,
    )

    return system, user


# ============================================================
# 反馈 Prompt 模板
# ============================================================

FEEDBACK_HEADER = """
---
## 上一轮合成数据的诊断反馈

上一轮你生成的合成数据被用于训练 XGBoost 伤情预测模型。
SHAP 分析发现模型学到了以下知识偏差。请在下一轮修正:
"""

FEEDBACK_RANKING_TEMPLATE = """
### 特征重要性排名偏差

Oracle 模型的 Top-5 重要特征:
{oracle_top5}

当前模型 (基于你上一轮合成数据训练) 的 Top-5 重要特征:
{student_top5}

主要偏差:
{ranking_gaps}

修正建议: {ranking_suggestions}
"""

FEEDBACK_FEATURE_TEMPLATE = """
### 单特征 SHAP 值偏差

以下特征在合成数据中的决策影响力与真实数据存在显著偏差:

{feature_gaps}

修正建议: {feature_suggestions}
"""

FEEDBACK_INTERACTION_TEMPLATE = """
### 特征交互效应缺失

Oracle 模型中以下特征对存在强交互效应，但在合成数据中几乎独立:

{interaction_gaps}

修正建议: 生成数据时确保这些特征对的联合变化能反映累积风险效应。
"""


def build_feedback_ranking(
    oracle_ranking: list[tuple[str, float]],
    student_ranking: list[tuple[str, float]],
    top_k: int = 5,
) -> str:
    """构建 Level 1 反馈: 特征排名差异。"""
    oracle_top5 = oracle_ranking[:top_k]
    student_top5 = student_ranking[:top_k]

    oracle_top5_str = "\n".join(
        f"  {i+1}. {name} (SHAP={val:.4f})"
        for i, (name, val) in enumerate(oracle_top5)
    )
    student_top5_str = "\n".join(
        f"  {i+1}. {name} (SHAP={val:.4f})"
        for i, (name, val) in enumerate(student_top5)
    )

    oracle_rank_map = {name: i for i, (name, _) in enumerate(oracle_ranking)}
    student_rank_map = {name: i for i, (name, _) in enumerate(student_ranking)}

    gaps = []
    for name in oracle_rank_map:
        o_rank = oracle_rank_map[name]
        s_rank = student_rank_map.get(name, len(student_rank_map))
        diff = s_rank - o_rank
        if abs(diff) >= 2:
            direction = "高估" if diff < 0 else "低估"
            gaps.append((name, o_rank + 1, s_rank + 1, diff, direction))

    gaps.sort(key=lambda x: abs(x[3]), reverse=True)

    ranking_gaps = []
    for name, o_r, s_r, diff, direction in gaps[:8]:
        ranking_gaps.append(
            f"  - {name}: Oracle 排第{o_r}, 当前排第{s_r} → 被{direction} ({abs(diff)}位)"
        )

    overestimated = [g for g in gaps if g[4] == "高估"][:3]
    underestimated = [g for g in gaps if g[4] == "低估"][:3]

    suggestions_parts = []
    if underestimated:
        names = ", ".join(g[0] for g in underestimated)
        suggestions_parts.append(f"加强 {names} 与 Injury_Next_Season 的关联")
    if overestimated:
        names = ", ".join(g[0] for g in overestimated)
        suggestions_parts.append(f"降低 {names} 对 Injury_Next_Season 的过度影响")

    ranking_suggestions = "；".join(suggestions_parts) if suggestions_parts else "无需重大调整"

    return FEEDBACK_RANKING_TEMPLATE.format(
        oracle_top5=oracle_top5_str,
        student_top5=student_top5_str,
        ranking_gaps="\n".join(ranking_gaps) if ranking_gaps else "  无显著偏差 (>2位)",
        ranking_suggestions=ranking_suggestions,
    )


def build_feedback_feature(
    shap_bias: dict[str, dict],
    top_k: int = 5,
    threshold_pct: float = 20.0,
) -> str:
    """构建 Level 2 反馈: 单特征 SHAP 偏差。"""
    significant_gaps = []
    for name, info in shap_bias.items():
        if abs(info["bias_pct"]) >= threshold_pct:
            direction = "高估" if info["bias_pct"] > 0 else "低估"
            significant_gaps.append((name, info, direction))

    significant_gaps.sort(key=lambda x: abs(x[1]["bias_pct"]), reverse=True)

    if not significant_gaps:
        return f"\n### 单特征 SHAP 值偏差\n所有特征偏差均在 {threshold_pct}% 以内，无需修正。\n"

    feature_gaps = []
    for name, info, direction in significant_gaps[:top_k * 2]:
        feature_gaps.append(
            f"  - {name}: Oracle SHAP={info['oracle_mean']:.4f}, "
            f"当前={info['student_mean']:.4f} → 被{direction} {abs(info['bias_pct']):.0f}%"
        )

    over_list = [g for g in significant_gaps if g[2] == "高估"][:3]
    under_list = [g for g in significant_gaps if g[2] == "低估"][:3]

    suggestions = []
    if under_list:
        suggestions.append(
            "加强 " + ", ".join(g[0] for g in under_list) + " 与 Injury 的关联"
        )
    if over_list:
        suggestions.append(
            "弱化 " + ", ".join(g[0] for g in over_list) + " 对 Injury 的单向预测力"
        )

    return FEEDBACK_FEATURE_TEMPLATE.format(
        feature_gaps="\n".join(feature_gaps),
        feature_suggestions="；".join(suggestions) if suggestions else "无需重大调整",
    )


def build_feedback_interaction(
    interaction_gaps: list[dict],
    top_k: int = 3,
) -> str:
    """构建 Level 3 反馈: 特征交互缺失。"""
    if not interaction_gaps:
        return "\n### 特征交互效应缺失\n无显著交互效应缺失。\n"

    gaps_sorted = sorted(
        interaction_gaps,
        key=lambda x: abs(x["oracle_interaction"] - x["student_interaction"]),
        reverse=True,
    )

    lines = []
    for g in gaps_sorted[:top_k]:
        lines.append(
            f"  - {g['feat1']} × {g['feat2']}: "
            f"Oracle 交互={g['oracle_interaction']:.4f}, "
            f"当前={g['student_interaction']:.4f}"
        )

    return FEEDBACK_INTERACTION_TEMPLATE.format(
        interaction_gaps="\n".join(lines),
    )


def build_full_feedback(
    oracle_ranking: list[tuple[str, float]],
    student_ranking: list[tuple[str, float]],
    shap_bias: dict[str, dict],
    interaction_gaps: Optional[list[dict]] = None,
    granularity: str = "full",
) -> str:
    """组合三级反馈。"""
    parts = [FEEDBACK_HEADER]

    if granularity in ("ranking", "feature", "full"):
        parts.append(build_feedback_ranking(oracle_ranking, student_ranking))

    if granularity in ("feature", "full"):
        parts.append(build_feedback_feature(shap_bias))

    if granularity == "full" and interaction_gaps:
        parts.append(build_feedback_interaction(interaction_gaps))

    return "\n".join(parts)
