"""Question 1: community discovery and inter-community analysis."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from campus_social.schema import natural_student_key


METRIC_COLUMNS = [
    "community_id",
    "size",
    "internal_edges",
    "internal_density",
    "avg_internal_degree",
    "external_edges",
    "conductance",
    "density_size_score",
    "avg_degree_in_full_graph",
    "avg_clustering",
    "dominant_grades",
    "dominant_major_categories",
    "dominant_majors",
    "dominant_clubs",
    "avg_tech_participation",
    "avg_culture_participation",
    "functional_position",
    "members",
]


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if not text or text.lower() == "nan" else text


def _numeric_attr(graph: nx.Graph, node: str, attr: str, default: float = 0.0) -> float:
    try:
        value = float(graph.nodes[node].get(attr, default))
    except (TypeError, ValueError):
        return default
    return default if np.isnan(value) else value


def _mean_attr(graph: nx.Graph, members: list[str], attr: str) -> float:
    return float(np.mean([_numeric_attr(graph, n, attr) for n in members])) if members else 0.0


def _node_clubs(graph: nx.Graph, node: str) -> list[str]:
    raw = graph.nodes[node].get("clubs", [])
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        values = raw
    elif isinstance(raw, str):
        values = raw.replace("，", ",").replace("；", ",").replace(";", ",").replace("、", ",").split(",")
    else:
        values = [raw]
    return [text for text in (_clean_text(value) for value in values) if text]


def _dominant(values: list[object], top_n: int = 3) -> str:
    clean = [text for text in (_clean_text(v) for v in values) if text]
    if not clean:
        return ""
    return "; ".join(f"{k}({v})" for k, v in Counter(clean).most_common(top_n))


def _dominant_clubs(members: list[str], graph: nx.Graph, top_n: int = 3) -> str:
    clubs: list[str] = []
    for node in members:
        clubs.extend(_node_clubs(graph, node))
    if not clubs:
        return ""
    return "; ".join(f"{k}({v})" for k, v in Counter(clubs).most_common(top_n))


def _functional_position(members: list[str], graph: nx.Graph) -> str:
    tech = _mean_attr(graph, members, "tech_participation")
    culture = _mean_attr(graph, members, "culture_participation")
    interaction = _mean_attr(graph, members, "interaction")
    clubs = _dominant_clubs(members, graph, top_n=1)

    if tech >= culture + 1.0:
        base = "科技学习/竞赛协作型"
    elif culture >= tech + 1.0:
        base = "文化兴趣/社团活动型"
    elif interaction >= 15:
        base = "高互动综合型"
    else:
        base = "综合校园关系型"
    return f"{base}; 代表社团: {clubs or '无明显社团'}"


def _sort_communities(communities: list[set[str]]) -> list[set[str]]:
    communities.sort(key=lambda c: (-len(c), natural_student_key(sorted(c, key=natural_student_key)[0])))
    return communities


def detect_communities_with_method(graph: nx.Graph, config: dict | None = None) -> tuple[list[set[str]], str]:
    """Detect communities with Louvain when available, otherwise greedy modularity."""

    community_cfg = (config or {}).get("community", {}) or {}
    project_cfg = (config or {}).get("project", {}) or {}
    seed = int(community_cfg.get("seed", project_cfg.get("random_seed", 20260430)))
    resolution = float(community_cfg.get("resolution", 1.0))
    method_used = "Louvain" if hasattr(nx.community, "louvain_communities") else "Greedy Modularity"
    if graph.number_of_nodes() == 0:
        return [], method_used
    if graph.number_of_edges() == 0:
        communities = [{node} for node in sorted(graph.nodes, key=natural_student_key)]
        return communities, method_used

    if hasattr(nx.community, "louvain_communities"):
        try:
            communities = [
                set(c)
                for c in nx.community.louvain_communities(
                    graph,
                    seed=seed,
                    resolution=resolution,
                )
            ]
            method_used = "Louvain"
        except (AttributeError, TypeError):
            communities = [set(c) for c in nx.community.greedy_modularity_communities(graph)]
            method_used = "Greedy Modularity"
    else:
        communities = [set(c) for c in nx.community.greedy_modularity_communities(graph)]
        method_used = "Greedy Modularity"

    communities = _sort_communities(communities)
    return communities, method_used


def detect_communities(
    graph: nx.Graph,
    config: dict | None = None,
    *,
    return_method: bool = False,
) -> list[set[str]] | tuple[list[set[str]], str]:
    """Detect communities, preserving the historical list-only return by default."""

    communities, method_used = detect_communities_with_method(graph, config)
    if return_method:
        return communities, method_used
    return communities


def community_metrics(graph: nx.Graph, communities: list[set[str]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for cid, community in enumerate(communities):
        members = sorted(community, key=natural_student_key)
        subgraph = graph.subgraph(members)
        size = len(members)
        internal_edges = subgraph.number_of_edges()
        density = nx.density(subgraph) if size > 1 else 0.0
        community_set = set(members)
        external_edges = sum(
            1
            for node in members
            for neighbor in graph.neighbors(node)
            if neighbor not in community_set
        )
        avg_internal_degree = (2 * internal_edges / size) if size else 0.0
        conductance_denominator = 2 * internal_edges + external_edges
        conductance = external_edges / conductance_denominator if conductance_denominator else 0.0
        density_size_score = float(density * np.log1p(size))
        rows.append(
            {
                "community_id": cid,
                "size": size,
                "internal_edges": internal_edges,
                "internal_density": density,
                "avg_internal_degree": avg_internal_degree,
                "external_edges": external_edges,
                "conductance": conductance,
                "density_size_score": density_size_score,
                "avg_degree_in_full_graph": float(np.mean([graph.degree(n) for n in members])) if members else 0.0,
                "avg_clustering": _mean_attr(graph, members, "clustering"),
                "dominant_grades": _dominant([graph.nodes[n].get("grade", "") for n in members]),
                "dominant_major_categories": _dominant([graph.nodes[n].get("major_category", "") for n in members]),
                "dominant_majors": _dominant([graph.nodes[n].get("major", "") for n in members]),
                "dominant_clubs": _dominant_clubs(members, graph),
                "avg_tech_participation": _mean_attr(graph, members, "tech_participation"),
                "avg_culture_participation": _mean_attr(graph, members, "culture_participation"),
                "functional_position": _functional_position(members, graph),
                "members": ",".join(members),
            }
        )
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def intercommunity_matrices(graph: nx.Graph, communities: list[set[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    membership = {node: cid for cid, community in enumerate(communities) for node in community}
    sizes = [len(c) for c in communities]
    normalized = np.zeros((len(communities), len(communities)), dtype=float)
    raw = np.zeros((len(communities), len(communities)), dtype=int)
    for u, v in graph.edges:
        if u not in membership or v not in membership:
            continue
        cu = membership[u]
        cv = membership[v]
        if cu == cv:
            raw[cu, cu] += 1
        else:
            raw[cu, cv] += 1
            raw[cv, cu] += 1

    for i in range(len(communities)):
        for j in range(len(communities)):
            if i == j:
                possible = sizes[i] * (sizes[i] - 1) / 2
                normalized[i, i] = raw[i, i] / possible if possible else 0.0
            else:
                possible = sizes[i] * sizes[j]
                normalized[i, j] = raw[i, j] / possible if possible else 0.0

    labels = [f"C{i}" for i in range(len(communities))]
    raw_matrix = pd.DataFrame(raw, index=labels, columns=labels)
    normalized_matrix = pd.DataFrame(normalized, index=labels, columns=labels)
    return raw_matrix, normalized_matrix


def intercommunity_matrix(
    graph: nx.Graph,
    communities: list[set[str]],
    *,
    return_raw: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    raw_matrix, normalized_matrix = intercommunity_matrices(graph, communities)
    if return_raw:
        return raw_matrix, normalized_matrix
    return normalized_matrix


def _cosine_from_counter(counter_a: Counter, counter_b: Counter) -> float:
    keys = set(counter_a) | set(counter_b)
    if not keys:
        return 0.0
    numerator = sum(counter_a.get(key, 0) * counter_b.get(key, 0) for key in keys)
    norm_a = np.sqrt(sum(counter_a.get(key, 0) ** 2 for key in keys))
    norm_b = np.sqrt(sum(counter_b.get(key, 0) ** 2 for key in keys))
    denominator = norm_a * norm_b
    return float(numerator / denominator) if denominator else 0.0


def _weighted_jaccard(counter_a: Counter, counter_b: Counter) -> float:
    keys = set(counter_a) | set(counter_b)
    if not keys:
        return 0.0
    numerator = sum(min(counter_a.get(key, 0), counter_b.get(key, 0)) for key in keys)
    denominator = sum(max(counter_a.get(key, 0), counter_b.get(key, 0)) for key in keys)
    return float(numerator / denominator) if denominator else 0.0


def _members_from_value(value: object, graph: nx.Graph) -> list[str]:
    members = [_clean_text(member) for member in str(value).split(",")]
    return [member for member in members if member and member in graph.nodes]


def _community_profile(members: list[str], graph: nx.Graph) -> dict[str, object]:
    club_counter: Counter = Counter()
    for node in members:
        club_counter.update(_node_clubs(graph, node))

    major_counter = Counter(
        text
        for text in (_clean_text(graph.nodes[node].get("major_category", "")) for node in members)
        if text
    )
    grade_counter = Counter(
        text
        for text in (_clean_text(graph.nodes[node].get("grade", "")) for node in members)
        if text
    )
    return {
        "clubs": set(club_counter.keys()),
        "club_counter": club_counter,
        "major_counter": major_counter,
        "grade_counter": grade_counter,
        "avg_tech": _mean_attr(graph, members, "tech_participation"),
        "avg_culture": _mean_attr(graph, members, "culture_participation"),
    }


def _participation_similarity(tech_diff: float, culture_diff: float) -> float:
    avg_diff = (tech_diff + culture_diff) / 2
    return max(0.0, 1.0 - avg_diff / 5.0)


def _overlap_score(
    club_similarity: float,
    major_similarity: float,
    grade_similarity: float,
    participation_similarity: float,
) -> float:
    return (
        0.30 * club_similarity
        + 0.30 * major_similarity
        + 0.20 * grade_similarity
        + 0.20 * participation_similarity
    )


def _overlap_level(score: float) -> str:
    if score >= 0.75:
        return "高度重叠"
    if score >= 0.55:
        return "中度重叠"
    if score >= 0.35:
        return "弱重叠"
    return "区分明显"


def _overlap_reason(
    club_similarity: float,
    major_similarity: float,
    grade_similarity: float,
    participation_similarity: float,
) -> str:
    reasons = []
    if club_similarity >= 0.50:
        reasons.append("社团参与结构相近")
    elif club_similarity >= 0.30:
        reasons.append("存在一定社团交叉")

    if major_similarity >= 0.80:
        reasons.append("专业结构相近")

    if grade_similarity >= 0.80:
        reasons.append("年级结构相近")

    if participation_similarity >= 0.80:
        reasons.append("科技/文化参与水平接近")

    return "，主要原因：" + "、".join(reasons) if reasons else "，各维度相似度均不高"


def _top5_overlap_text(top5: pd.DataFrame, graph: nx.Graph) -> str:
    if top5.empty:
        return "未识别到满足规模阈值的社群。"
    lines = []
    rows = top5.to_dict(orient="records")
    for i, left in enumerate(rows):
        left_members = _members_from_value(left["members"], graph)
        left_profile = _community_profile(left_members, graph)
        for right in rows[i + 1 :]:
            right_members = _members_from_value(right["members"], graph)
            right_profile = _community_profile(right_members, graph)
            club_similarity = _weighted_jaccard(left_profile["club_counter"], right_profile["club_counter"])
            major_similarity = _cosine_from_counter(left_profile["major_counter"], right_profile["major_counter"])
            grade_similarity = _cosine_from_counter(left_profile["grade_counter"], right_profile["grade_counter"])
            tech_diff = abs(float(left_profile["avg_tech"]) - float(right_profile["avg_tech"]))
            culture_diff = abs(float(left_profile["avg_culture"]) - float(right_profile["avg_culture"]))
            participation_sim = _participation_similarity(tech_diff, culture_diff)
            score = _overlap_score(
                club_similarity,
                major_similarity,
                grade_similarity,
                participation_sim,
            )
            level = _overlap_level(score)
            reason = _overlap_reason(
                club_similarity,
                major_similarity,
                grade_similarity,
                participation_sim,
            )
            lines.append(
                f"- C{left['community_id']} 与 C{right['community_id']}: "
                f"社团带权Jaccard={club_similarity:.2f}，"
                f"专业分布相似度={major_similarity:.2f}，"
                f"年级分布相似度={grade_similarity:.2f}，"
                f"参与水平相似度={participation_sim:.2f}，"
                f"综合重叠分数={score:.2f}，"
                f"判定为{level}{reason}。"
            )
    return "\n".join(lines) if lines else "Top 社群数量不足以做两两重叠分析。"


def _plot_community_sizes(metrics: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if metrics.empty:
        ax.text(0.5, 0.5, "No communities", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        ax.bar(metrics["community_id"].astype(str), metrics["size"], color="#2f6f73")
        ax.set_xlabel("Community")
        ax.set_ylabel("Members")
    ax.set_title("Community Size Distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "q1_community_sizes.png", dpi=180)
    plt.close(fig)


def _plot_inter_matrix(matrix: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    if matrix.empty:
        ax.text(0.5, 0.5, "No inter-community matrix", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        im = ax.imshow(matrix.to_numpy(), cmap="viridis")
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(matrix.index)), matrix.index)
        fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Inter-community Strength")
    fig.tight_layout()
    fig.savefig(output_dir / "q1_intercommunity_heatmap.png", dpi=180)
    plt.close(fig)


def _plot_graph(graph: nx.Graph, communities: list[set[str]], output_dir: Path, seed: int) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    if graph.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No graph nodes", ha="center", va="center", transform=ax.transAxes)
    else:
        membership = {node: cid for cid, community in enumerate(communities) for node in community}
        pos = nx.spring_layout(graph, seed=seed, k=0.18, iterations=80)
        colors = [membership.get(node, 0) for node in graph.nodes]
        sizes = [20 + graph.degree(node) * 4 for node in graph.nodes]
        nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#9aa1a6", width=0.35, alpha=0.35)
        nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=colors, node_size=sizes, cmap="tab20", linewidths=0.2)
    ax.set_title("Campus Social Network Communities")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "q1_network_communities.png", dpi=200)
    plt.close(fig)


def _markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "无满足阈值的社群。"
    view = df[columns].copy()
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for _, row in view.iterrows():
        rows.append("| " + " | ".join(_format_md_value(row[col]) for col in columns) + " |")
    return "\n".join([header, sep, *rows])


def _format_md_value(value: object) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def _resolve_min_top_size(graph: nx.Graph, config: dict | None) -> int:
    default_min_size = max(5, int(0.02 * graph.number_of_nodes()))
    raw_value = ((config or {}).get("community", {}) or {}).get("min_top_size", default_min_size)
    if raw_value in (None, ""):
        return default_min_size
    try:
        return int(raw_value)
    except (TypeError, ValueError):
        return default_min_size


def run_q1(graph: nx.Graph, output_dir: Path, config: dict) -> dict[str, object]:
    """Run community discovery and export Q1 artifacts."""

    config = config or {}
    output_dir.mkdir(parents=True, exist_ok=True)
    communities, method_used = detect_communities_with_method(graph, config)
    metrics = community_metrics(graph, communities)
    raw_matrix, normalized_matrix = intercommunity_matrices(graph, communities)

    membership_rows = []
    for cid, community in enumerate(communities):
        for node in sorted(community, key=natural_student_key):
            membership_rows.append({"student_id": node, "community_id": cid})
    communities_df = pd.DataFrame(membership_rows, columns=["student_id", "community_id"])

    min_size = _resolve_min_top_size(graph, config)
    sort_columns = ["internal_density", "density_size_score", "avg_internal_degree", "internal_edges", "size"]
    if metrics.empty:
        top5 = metrics.head(0).copy()
        threshold_note = ""
    else:
        eligible = metrics[metrics["size"] >= min_size]
        threshold_relaxed = len(eligible) < 5
        top_candidates = metrics if threshold_relaxed else eligible
        threshold_note = "满足规模阈值的社群不足，已放宽阈值进行排序。" if threshold_relaxed else ""
        top5 = (
            top_candidates.sort_values(sort_columns, ascending=[False, False, False, False, False])
            .head(5)
            .reset_index(drop=True)
        )

    communities_df.to_csv(output_dir / "q1_communities.csv", index=False, encoding="utf-8-sig")
    top5.to_csv(output_dir / "q1_top5_dense_communities.csv", index=False, encoding="utf-8-sig")
    raw_matrix.to_csv(output_dir / "q1_intercommunity_raw_edges.csv", encoding="utf-8-sig")
    normalized_matrix.to_csv(output_dir / "q1_intercommunity_normalized_strength.csv", encoding="utf-8-sig")
    normalized_matrix.to_csv(output_dir / "q1_intercommunity_matrix.csv", encoding="utf-8-sig")

    _plot_community_sizes(metrics, output_dir)
    _plot_inter_matrix(normalized_matrix, output_dir)
    _plot_graph(graph, communities, output_dir, int(config.get("community", {}).get("layout_seed", 20260430)))

    overlap_text = _top5_overlap_text(top5, graph)
    strongest_pairs = []
    for i in range(len(normalized_matrix.index)):
        for j in range(i + 1, len(normalized_matrix.columns)):
            raw_value = int(raw_matrix.iat[i, j])
            normalized_value = float(normalized_matrix.iat[i, j])
            if raw_value > 0:
                strongest_pairs.append(
                    (normalized_value, raw_value, normalized_matrix.index[i], normalized_matrix.columns[j])
                )
    strongest_pairs.sort(key=lambda item: (item[0], item[1]), reverse=True)
    pair_text = "\n".join(
        f"- {a}-{b}: 原始跨社群边数 = {raw_value}，归一化强度 = {normalized_value:.4f}"
        for normalized_value, raw_value, a, b in strongest_pairs[:5]
    )
    modularity = nx.community.modularity(graph, communities) if communities and graph.number_of_edges() else 0.0
    method_text = method_used
    if graph.number_of_nodes() > 0 and graph.number_of_edges() == 0:
        method_text = f"{method_used}（无边图按单点社群处理）"
    top5_threshold_text = f"Top5 规模阈值: size >= {min_size}。"
    if threshold_note:
        top5_threshold_text += threshold_note

    summary = f"""# Q1 社群发现

- 节点数: {graph.number_of_nodes()}
- 好友边数: {graph.number_of_edges()}
- 使用算法: {method_text}
- 识别社群数: {len(communities)}
- 最大社群规模: {int(metrics['size'].max()) if not metrics.empty else 0}
- 模块度: {modularity:.4f}

## 指标说明

- internal_density：内部连接密度，是筛选 Top5 的核心指标；
- avg_internal_degree：平均内部度，表示社群成员平均连接多少个本社群成员；
- external_edges：社群与外部的连接边数；
- conductance：社群边界清晰度指标，越小表示越独立；
- density_size_score：密度-规模修正分数，用于辅助缓解小社群密度虚高。

## 社群关系强弱

同时展示原始跨社群边数和归一化连接强度。`q1_intercommunity_raw_edges.csv` 的对角线为社群内部边数、非对角线为实际跨社群好友边数；`q1_intercommunity_normalized_strength.csv` 的对角线为社群内部密度、非对角线为“跨社群边数 / 两社群可能连接数”。最强的跨社群关系为：

{pair_text or '- 无跨社群连接'}

## 内部连接密度最大的 5 个社群

{top5_threshold_text}

{_markdown_table(top5, ['community_id', 'size', 'internal_edges', 'internal_density', 'avg_internal_degree', 'external_edges', 'conductance', 'density_size_score', 'dominant_major_categories', 'dominant_clubs', 'functional_position'])}

## Top5 重叠分析

基于社团集合、专业大类分布、年级分布、科技/文化参与度判断功能定位是否重叠。

{overlap_text}
"""
    (output_dir / "q1_summary.md").write_text(summary, encoding="utf-8")

    return {
        "communities": communities,
        "metrics": metrics,
        "top5": top5,
        "raw_matrix": raw_matrix,
        "matrix": normalized_matrix,
        "summary": summary,
        "method_used": method_used,
    }
