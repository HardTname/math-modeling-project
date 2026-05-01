"""Feature engineering shared by recommendation, diffusion and push models."""

from __future__ import annotations

from collections import Counter
from math import log
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd

from campus_social.schema import COL_ID, CampusData, natural_student_key


def minmax(series: pd.Series) -> pd.Series:
    """Min-max normalize a numeric series, returning zeros for constants."""

    s = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
    lo = float(s.min()) if len(s) else 0.0
    hi = float(s.max()) if len(s) else 0.0
    if hi <= lo:
        return pd.Series(np.zeros(len(s)), index=s.index, dtype=float)
    return (s - lo) / (hi - lo)


def normalize_by_max(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
    hi = float(s.max()) if len(s) else 0.0
    if hi <= 0:
        return pd.Series(np.zeros(len(s)), index=s.index, dtype=float)
    return s / hi


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    left = set(a)
    right = set(b)
    if not left and not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def cosine_similarity(values_a: Iterable[float], values_b: Iterable[float]) -> float:
    a = np.asarray(list(values_a), dtype=float)
    b = np.asarray(list(values_b), dtype=float)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def build_user_feature_frame(graph: nx.Graph, data: CampusData) -> pd.DataFrame:
    """Return one row per user with attributes, behavior and graph metrics."""

    rows: list[dict[str, object]] = []
    degrees = dict(graph.degree())
    clustering = nx.clustering(graph)
    try:
        core = nx.core_number(graph)
    except nx.NetworkXError:
        core = {node: 0 for node in graph.nodes}

    for node in sorted(graph.nodes, key=natural_student_key):
        attrs = graph.nodes[node]
        rows.append(
            {
                "student_id": node,
                "grade": attrs.get("grade", ""),
                "major_category": attrs.get("major_category", ""),
                "major": attrs.get("major", ""),
                "class_name": attrs.get("class_name", ""),
                "clubs": attrs.get("clubs", []),
                "clubs_raw": attrs.get("clubs_raw", ""),
                "posts": float(attrs.get("posts", 0.0)),
                "interaction": float(attrs.get("interaction", 0.0)),
                "activity_count": float(attrs.get("activity_count", 0.0)),
                "tech_participation": float(attrs.get("tech_participation", 0.0)),
                "culture_participation": float(attrs.get("culture_participation", 0.0)),
                "active_period": attrs.get("active_period", "全天"),
                "degree": int(degrees.get(node, 0)),
                "clustering": float(clustering.get(node, 0.0)),
                "core_number": int(core.get(node, 0)),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["activity_score"] = (
        minmax(df["posts"]) * 0.25
        + minmax(df["interaction"]) * 0.35
        + minmax(df["activity_count"]) * 0.20
        + minmax(df["tech_participation"] + df["culture_participation"]) * 0.20
    )
    df["activity_score_norm"] = normalize_by_max(df["activity_score"])
    df["degree_norm"] = normalize_by_max(df["degree"])
    return df


def pair_feature_row(graph: nx.Graph, users: pd.DataFrame, target: str, candidate: str) -> dict[str, object]:
    """Compute pairwise recommendation features for one target-candidate pair."""

    target_row = users.loc[target]
    cand_row = users.loc[candidate]
    neigh_t = set(graph.neighbors(target))
    neigh_c = set(graph.neighbors(candidate))
    common = neigh_t & neigh_c
    union = neigh_t | neigh_c

    adamic = 0.0
    resource = 0.0
    for node in common:
        deg = graph.degree(node)
        if deg > 1:
            adamic += 1.0 / log(deg)
            resource += 1.0 / deg

    try:
        dist = nx.shortest_path_length(graph, target, candidate)
        shortest_path_score = 1.0 / dist if dist > 1 else 0.0
    except nx.NetworkXNoPath:
        shortest_path_score = 0.0

    behavior_cols = ["posts", "interaction", "activity_count", "tech_participation", "culture_participation"]
    behavior_cos = cosine_similarity(target_row[behavior_cols], cand_row[behavior_cols])
    same_major_category = float(target_row["major_category"] == cand_row["major_category"])
    club_sim = jaccard(target_row["clubs"], cand_row["clubs"])
    bridge_bonus = float((same_major_category == 0.0 and club_sim > 0.0) or (same_major_category == 1.0 and club_sim == 0.0))

    return {
        "candidate": candidate,
        "common_neighbors": len(common),
        "common_neighbor_ids": ",".join(sorted(common, key=natural_student_key)),
        "graph_jaccard": len(common) / len(union) if union else 0.0,
        "adamic_adar": adamic,
        "resource_allocation": resource,
        "shortest_path_score": shortest_path_score,
        "same_grade": float(target_row["grade"] == cand_row["grade"]),
        "same_major_category": same_major_category,
        "same_major": float(target_row["major"] == cand_row["major"]),
        "same_class": float(target_row["class_name"] == cand_row["class_name"]),
        "club_jaccard": club_sim,
        "behavior_cosine": behavior_cos,
        "candidate_activity_score": float(cand_row["activity_score"]),
        "candidate_degree": int(cand_row["degree"]),
        "bridge_bonus": bridge_bonus,
        "candidate_grade": cand_row["grade"],
        "candidate_major_category": cand_row["major_category"],
        "candidate_major": cand_row["major"],
        "candidate_class": cand_row["class_name"],
        "candidate_clubs": ",".join(cand_row["clubs"]),
        "candidate_active_period": cand_row["active_period"],
    }


def build_candidate_features(graph: nx.Graph, user_features: pd.DataFrame, target: str) -> pd.DataFrame:
    """Build all non-friend candidate rows for the target user."""

    if target not in graph:
        raise ValueError(f"Target user {target} not found in graph.")
    indexed = user_features.set_index("student_id", drop=False)
    friends = set(graph.neighbors(target))
    candidates = [node for node in graph.nodes if node != target and node not in friends]
    rows = [pair_feature_row(graph, indexed, target, cand) for cand in sorted(candidates, key=natural_student_key)]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["common_neighbors_norm"] = normalize_by_max(df["common_neighbors"])
    df["adamic_adar_norm"] = normalize_by_max(df["adamic_adar"])
    df["resource_allocation_norm"] = normalize_by_max(df["resource_allocation"])
    df["activity_score_norm"] = normalize_by_max(df["candidate_activity_score"])
    df["degree_norm"] = normalize_by_max(df["candidate_degree"])
    return df


def score_feature_matrix(df: pd.DataFrame, weights: dict[str, float]) -> tuple[np.ndarray, list[str]]:
    """Create a dense matrix in the same column order as the weights."""

    columns = [col for col in weights if col in df.columns]
    if not columns:
        raise ValueError("No scoring columns from weights are present in the candidate dataframe.")
    matrix = df[columns].fillna(0.0).to_numpy(dtype=float)
    weight_vector = np.asarray([float(weights[col]) for col in columns], dtype=float)
    scores = matrix @ weight_vector
    return scores, columns


def friend_pair_summary(graph: nx.Graph, user_features: pd.DataFrame) -> dict[str, float]:
    """Summarize common traits among existing friends."""

    indexed = user_features.set_index("student_id")
    counters: Counter[str] = Counter()
    total = graph.number_of_edges()
    if total == 0:
        return {"edge_count": 0.0}

    club_sims = []
    behavior_sims = []
    common_neighbors = []
    for u, v in graph.edges:
        ru = indexed.loc[u]
        rv = indexed.loc[v]
        counters["same_grade"] += int(ru["grade"] == rv["grade"])
        counters["same_major_category"] += int(ru["major_category"] == rv["major_category"])
        counters["same_major"] += int(ru["major"] == rv["major"])
        counters["same_class"] += int(ru["class_name"] == rv["class_name"])
        club_sims.append(jaccard(ru["clubs"], rv["clubs"]))
        behavior_sims.append(
            cosine_similarity(
                ru[["posts", "interaction", "activity_count", "tech_participation", "culture_participation"]],
                rv[["posts", "interaction", "activity_count", "tech_participation", "culture_participation"]],
            )
        )
        common_neighbors.append(len(set(graph.neighbors(u)) & set(graph.neighbors(v))))

    return {
        "edge_count": float(total),
        "same_grade_rate": counters["same_grade"] / total,
        "same_major_category_rate": counters["same_major_category"] / total,
        "same_major_rate": counters["same_major"] / total,
        "same_class_rate": counters["same_class"] / total,
        "avg_club_jaccard": float(np.mean(club_sims)),
        "avg_behavior_cosine": float(np.mean(behavior_sims)),
        "avg_common_neighbors": float(np.mean(common_neighbors)),
    }
