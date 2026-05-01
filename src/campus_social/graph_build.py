"""NetworkX graph construction and CSR conversion."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np

from campus_social.schema import (
    COL_ACTIVE_PERIOD,
    COL_ACTIVITY_COUNT,
    COL_CLASS,
    COL_CLUBS,
    COL_CULTURE,
    COL_EDGE_TIME,
    COL_GRADE,
    COL_ID,
    COL_INTERACTION,
    COL_MAJOR,
    COL_MAJOR_CAT,
    COL_POSTS,
    COL_TECH,
    COL_U1,
    COL_U2,
    CampusData,
    natural_student_key,
    split_clubs,
)


def build_social_graph(data: CampusData) -> nx.Graph:
    """Build an undirected graph from users, behavior rows and friend edges."""

    behavior_by_id = data.behavior.set_index(COL_ID).to_dict(orient="index")
    graph = nx.Graph()

    for _, row in data.users.iterrows():
        student_id = row[COL_ID]
        behavior = behavior_by_id.get(student_id, {})
        attrs: dict[str, Any] = {
            "grade": row[COL_GRADE],
            "major_category": row[COL_MAJOR_CAT],
            "major": row[COL_MAJOR],
            "clubs": split_clubs(row[COL_CLUBS]),
            "clubs_raw": row[COL_CLUBS],
            "class_name": row[COL_CLASS],
            "posts": float(behavior.get(COL_POSTS, 0.0)),
            "interaction": float(behavior.get(COL_INTERACTION, 0.0)),
            "activity_count": float(behavior.get(COL_ACTIVITY_COUNT, 0.0)),
            "tech_participation": float(behavior.get(COL_TECH, 0.0)),
            "culture_participation": float(behavior.get(COL_CULTURE, 0.0)),
            "active_period": str(behavior.get(COL_ACTIVE_PERIOD, "全天")),
        }
        graph.add_node(student_id, **attrs)

    for _, row in data.friends.iterrows():
        u = row[COL_U1]
        v = row[COL_U2]
        if u in graph and v in graph and u != v:
            graph.add_edge(u, v, established_at=row.get(COL_EDGE_TIME))

    degree = dict(graph.degree())
    clustering = nx.clustering(graph)
    for node in graph.nodes:
        graph.nodes[node]["degree"] = int(degree.get(node, 0))
        graph.nodes[node]["clustering"] = float(clustering.get(node, 0.0))

    return graph


def sorted_nodes(graph: nx.Graph) -> list[str]:
    """Return naturally sorted node ids."""

    return sorted(graph.nodes, key=natural_student_key)


def graph_to_csr(graph: nx.Graph, nodelist: list[str] | None = None) -> tuple[list[str], dict[str, int], np.ndarray, np.ndarray]:
    """Convert the graph to CSR arrays suitable for the C++ backend."""

    nodes = nodelist or sorted_nodes(graph)
    index = {node: i for i, node in enumerate(nodes)}
    indptr = [0]
    indices: list[int] = []
    for node in nodes:
        neigh = sorted((index[n] for n in graph.neighbors(node) if n in index))
        indices.extend(neigh)
        indptr.append(len(indices))
    return nodes, index, np.asarray(indptr, dtype=np.int32), np.asarray(indices, dtype=np.int32)
