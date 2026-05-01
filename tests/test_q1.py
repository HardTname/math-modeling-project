import pandas as pd

from campus_social.graph_build import build_social_graph
from campus_social.q1_community import community_metrics, detect_communities, intercommunity_matrix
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
    standardize_frames,
)


def _data():
    users = []
    behavior = []
    for i in range(1, 7):
        users.append(
            {
                COL_ID: f"S{i}",
                COL_GRADE: "大一" if i <= 3 else "大二",
                COL_MAJOR_CAT: "工科" if i <= 3 else "文科",
                COL_MAJOR: "计算机科学" if i <= 3 else "法学",
                COL_CLUBS: "编程协会" if i <= 3 else "话剧社",
                COL_CLASS: "A" if i <= 3 else "B",
            }
        )
        behavior.append(
            {
                COL_ID: f"S{i}",
                COL_POSTS: 10,
                COL_INTERACTION: 10,
                COL_ACTIVITY_COUNT: 2,
                COL_TECH: 8 if i <= 3 else 2,
                COL_CULTURE: 2 if i <= 3 else 8,
                COL_ACTIVE_PERIOD: "全天",
            }
        )
    friends = pd.DataFrame(
        [
            {COL_U1: "S1", COL_U2: "S2", COL_EDGE_TIME: 45170},
            {COL_U1: "S2", COL_U2: "S3", COL_EDGE_TIME: 45170},
            {COL_U1: "S1", COL_U2: "S3", COL_EDGE_TIME: 45170},
            {COL_U1: "S4", COL_U2: "S5", COL_EDGE_TIME: 45170},
            {COL_U1: "S5", COL_U2: "S6", COL_EDGE_TIME: 45170},
            {COL_U1: "S4", COL_U2: "S6", COL_EDGE_TIME: 45170},
            {COL_U1: "S3", COL_U2: "S4", COL_EDGE_TIME: 45170},
        ]
    )
    return standardize_frames(friends, pd.DataFrame(users), pd.DataFrame(behavior))


def test_graph_build_and_community_metrics():
    graph = build_social_graph(_data())
    assert graph.number_of_nodes() == 6
    assert graph.number_of_edges() == 7
    communities = detect_communities(graph)
    metrics = community_metrics(graph, communities)
    matrix = intercommunity_matrix(graph, communities)
    assert len(communities) >= 2
    assert metrics["internal_density"].max() == 1.0
    assert matrix.shape[0] == len(communities)
