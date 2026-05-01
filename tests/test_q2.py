import pandas as pd

from campus_social.graph_build import build_social_graph
from campus_social.q2_recommend import run_q2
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


def test_s11_recommendation_prefers_common_neighbors(tmp_path):
    users = pd.DataFrame(
        [
            {COL_ID: "S11", COL_GRADE: "大一", COL_MAJOR_CAT: "工科", COL_MAJOR: "计算机科学", COL_CLUBS: "编程协会", COL_CLASS: "A"},
            {COL_ID: "S1", COL_GRADE: "大一", COL_MAJOR_CAT: "工科", COL_MAJOR: "计算机科学", COL_CLUBS: "编程协会", COL_CLASS: "A"},
            {COL_ID: "S2", COL_GRADE: "大一", COL_MAJOR_CAT: "工科", COL_MAJOR: "计算机科学", COL_CLUBS: "学生会", COL_CLASS: "A"},
            {COL_ID: "S3", COL_GRADE: "大一", COL_MAJOR_CAT: "工科", COL_MAJOR: "计算机科学", COL_CLUBS: "编程协会", COL_CLASS: "A"},
            {COL_ID: "S4", COL_GRADE: "大三", COL_MAJOR_CAT: "文科", COL_MAJOR: "法学", COL_CLUBS: "话剧社", COL_CLASS: "B"},
        ]
    )
    behavior = pd.DataFrame(
        [
            {COL_ID: sid, COL_POSTS: 10, COL_INTERACTION: 12, COL_ACTIVITY_COUNT: 2, COL_TECH: 8, COL_CULTURE: 4, COL_ACTIVE_PERIOD: "全天"}
            for sid in ["S11", "S1", "S2", "S3", "S4"]
        ]
    )
    friends = pd.DataFrame(
        [
            {COL_U1: "S11", COL_U2: "S1", COL_EDGE_TIME: 45170},
            {COL_U1: "S11", COL_U2: "S2", COL_EDGE_TIME: 45170},
            {COL_U1: "S1", COL_U2: "S3", COL_EDGE_TIME: 45170},
            {COL_U1: "S2", COL_U2: "S3", COL_EDGE_TIME: 45170},
            {COL_U1: "S1", COL_U2: "S4", COL_EDGE_TIME: 45170},
        ]
    )
    graph = build_social_graph(standardize_frames(friends, users, behavior))
    cfg = {"recommend": {"target_user": "S11", "weights": {"common_neighbors_norm": 3.0, "same_class": 1.0}}}
    result = run_q2(graph, tmp_path, cfg)
    assert result["top3"].iloc[0]["candidate"] == "S3"
    assert (tmp_path / "q2_s11_top3.csv").exists()
