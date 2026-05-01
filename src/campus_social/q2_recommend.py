"""Question 2: friend recommendation for S11."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from campus_social.feature_engineering import build_candidate_features, build_user_feature_frame, friend_pair_summary
from campus_social.native_loader import load_native


def _score_with_optional_native(df: pd.DataFrame, weights: dict[str, float]) -> tuple[pd.Series, list[str], bool, str]:
    columns = [col for col in weights if col in df.columns]
    if not columns:
        raise ValueError("No recommendation scoring columns found.")
    matrix = df[columns].fillna(0.0).to_numpy(dtype=float)
    weight_vector = np.asarray([float(weights[col]) for col in columns], dtype=float)
    backend = load_native()
    if backend.available:
        try:
            raw = backend.module.score_candidates(matrix.tolist(), weight_vector.tolist())
            return pd.Series(raw, index=df.index, dtype=float), columns, True, ""
        except Exception as exc:
            return pd.Series(matrix @ weight_vector, index=df.index, dtype=float), columns, False, f"native scoring failed: {exc}"
    return pd.Series(matrix @ weight_vector, index=df.index, dtype=float), columns, False, backend.reason


def parse_clubs(x) -> set[str]:
    if isinstance(x, (list, set, tuple)):
        return {str(v).strip() for v in x if str(v).strip()}
    if pd.isna(x):
        return set()
    return {v.strip() for v in str(x).split(",") if v.strip()}


def _recommendation_reason(row: pd.Series, target_row: pd.Series) -> str:
    reasons: list[str] = []
    if row["common_neighbors"] > 0:
        reasons.append(f"有 {int(row['common_neighbors'])} 位共同好友")
    if row["same_class"] > 0:
        reasons.append("同班级")
    elif row["same_major"] > 0:
        reasons.append("同具体专业")
    elif row["same_major_category"] > 0:
        reasons.append("同专业类别")
    if row["same_grade"] > 0:
        reasons.append("同年级")
    candidate_clubs = parse_clubs(row["candidate_clubs"])
    target_clubs = parse_clubs(target_row["clubs"])
    common_clubs = sorted(candidate_clubs & target_clubs)
    if common_clubs:
        reasons.append("共同社团: " + "、".join(common_clubs[:3]))
    if row["behavior_cosine"] >= 0.9:
        reasons.append("行为活跃度和话题参与模式相似")
    if row["bridge_bonus"] > 0:
        reasons.append("兼具弱关系拓展价值")
    return "；".join(reasons) if reasons else "图结构与属性综合得分较高"


def _missing_reason(row: pd.Series, target_row: pd.Series) -> str:
    reasons: list[str] = []
    if row["common_neighbors"] <= 0:
        reasons.append("缺少共同好友作为连接桥")
    if row["same_class"] <= 0 and row["same_major"] <= 0:
        reasons.append("班级或具体专业不同导致线下接触少")
    candidate_clubs = parse_clubs(row["candidate_clubs"])
    target_clubs = parse_clubs(target_row["clubs"])
    common_clubs = sorted(candidate_clubs & target_clubs)
    if not common_clubs:
        reasons.append("社团圈层没有明显交集")
    if row["candidate_active_period"] != target_row["active_period"]:
        reasons.append("活跃时段不同，线上相遇概率偏低")
    return "；".join(reasons) if reasons else "可能只是平台尚未触发推荐或双方未主动添加"


def _plot_top_candidates(scored: pd.DataFrame, output_dir: Path) -> None:
    top = scored.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["candidate"], top["score_0_100"], color="#5b7f95")
    ax.set_title("Top S11 Friend Recommendation Candidates")
    ax.set_xlabel("Relative score (0-100)")
    fig.tight_layout()
    fig.savefig(output_dir / "q2_s11_candidate_scores.png", dpi=180)
    plt.close(fig)


def _markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    rows = [headers]
    for row in df.itertuples(index=False, name=None):
        rows.append([_format_markdown_value(value) for value in row])
    widths = [max(len(str(row[i])) for row in rows) for i in range(len(headers))]
    header = "| " + " | ".join(str(value).ljust(widths[i]) for i, value in enumerate(rows[0])) + " |"
    separator = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body = [
        "| " + " | ".join(str(value).ljust(widths[i]) for i, value in enumerate(row)) + " |"
        for row in rows[1:]
    ]
    return "\n".join([header, separator, *body])


def _format_markdown_value(value: object) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def run_q2(graph: nx.Graph, output_dir: Path, config: dict) -> dict[str, object]:
    """Run friend recommendation for S11 and write outputs."""

    output_dir.mkdir(parents=True, exist_ok=True)
    target = config.get("recommend", {}).get("target_user", "S11")
    weights = config.get("recommend", {}).get("weights", {})
    user_features = build_user_feature_frame(graph, None)
    candidates = build_candidate_features(graph, user_features, target)

    if candidates.empty:
        raise ValueError(f"No non-friend candidates available for {target}.")
    if target in set(candidates["candidate"]):
        raise ValueError("Candidate list contains target user itself.")
    bad = [u for u in candidates["candidate"] if graph.has_edge(target, u)]
    if bad:
        raise ValueError(f"Candidate list contains existing friends: {bad[:5]}")

    target_row = user_features.set_index("student_id").loc[target]

    raw_scores, score_columns, native_used, native_reason = _score_with_optional_native(candidates, weights)
    candidates = candidates.copy()
    candidates["raw_score"] = raw_scores
    lo, hi = float(candidates["raw_score"].min()), float(candidates["raw_score"].max())
    if hi > lo:
        candidates["score_0_100"] = (candidates["raw_score"] - lo) / (hi - lo) * 100.0
    else:
        candidates["score_0_100"] = 0.0
    candidates = candidates.sort_values(["score_0_100", "common_neighbors", "candidate_degree"], ascending=False).reset_index(drop=True)
    candidates["rank"] = np.arange(1, len(candidates) + 1)

    top3 = candidates.head(3).copy()
    top3["recommendation_reason"] = top3.apply(lambda row: _recommendation_reason(row, target_row), axis=1)
    top3["possible_not_friend_reason"] = top3.apply(lambda row: _missing_reason(row, target_row), axis=1)
    top3_with_contrib = top3.copy()
    for col in score_columns:
        top3_with_contrib[f"contrib_{col}"] = top3_with_contrib[col].fillna(0.0) * float(weights[col])

    candidates.to_csv(output_dir / "q2_s11_candidates_scored.csv", index=False, encoding="utf-8-sig")
    top3.to_csv(output_dir / "q2_s11_top3.csv", index=False, encoding="utf-8-sig")
    top3_with_contrib.to_csv(output_dir / "q2_s11_top3_with_contrib.csv", index=False, encoding="utf-8-sig")
    _plot_top_candidates(candidates, output_dir)

    summary_stats = friend_pair_summary(graph, user_features)
    top_lines = "\n".join(
        f"- {row.candidate}: 相对得分 {row.score_0_100:.2f}，理由：{row.recommendation_reason}；尚未成为好友的可能原因：{row.possible_not_friend_reason}"
        for row in top3.itertuples(index=False)
    )
    key_metric_columns = [
        "candidate",
        "score_0_100",
        "common_neighbors",
        "same_grade",
        "same_major_category",
        "same_major",
        "same_class",
        "club_jaccard",
        "behavior_cosine",
        "bridge_bonus",
    ]
    top3_key_metrics = top3[key_metric_columns].copy()
    top3_key_metrics["score_0_100"] = top3_key_metrics["score_0_100"].round(2)
    top3_key_metrics_table = _markdown_table(top3_key_metrics)
    summary = f"""# Q2 S11 好友推荐

## 好友之间的共同特征

- 现有好友边数: {summary_stats.get('edge_count', 0):.0f}
- 同年级比例: {summary_stats.get('same_grade_rate', 0):.3f}
- 同专业类别比例: {summary_stats.get('same_major_category_rate', 0):.3f}
- 同具体专业比例: {summary_stats.get('same_major_rate', 0):.3f}
- 同班比例: {summary_stats.get('same_class_rate', 0):.3f}
- 平均社团 Jaccard: {summary_stats.get('avg_club_jaccard', 0):.3f}
- 平均行为余弦相似度: {summary_stats.get('avg_behavior_cosine', 0):.3f}
- 平均共同好友数: {summary_stats.get('avg_common_neighbors', 0):.3f}

## 推荐给 {target} 的 3 位用户

{top_lines}

## Top3 关键指标

{top3_key_metrics_table}

## 排序解释

S2 的共同好友数最高，说明其局部网络距离 S11 较近；但综合排序还同时考虑属性同质性、行为相似度、社团重叠、Adamic-Adar、资源分配和弱关系拓展价值等因素。因此，当其他维度贡献不足时，S2 的综合相对得分可能低于 S19。

## 模型说明

候选人限定为“尚不是 {target} 好友”的用户。综合评分使用属性同质性、共同社团、行为相似度、共同好友、Adamic-Adar、资源分配、最短路径、活跃度和弱关系拓展价值。打分列为：{', '.join(score_columns)}。
相对得分由候选人原始综合得分经 min-max 归一化得到，仅用于候选人内部排序，不表示绝对成为好友概率。

Native 状态: {"C++ 批量打分已启用" if native_used else "使用 Python fallback" + (f" ({native_reason})" if native_reason else "")}
"""
    (output_dir / "q2_summary.md").write_text(summary, encoding="utf-8")

    return {
        "candidates": candidates,
        "top3": top3,
        "summary": summary,
        "native_used": native_used,
    }
