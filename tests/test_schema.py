import pandas as pd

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
    validate_data,
)


def test_schema_standardizes_and_validates():
    friends = pd.DataFrame({COL_U1: ["s1", "S2"], COL_U2: ["S2", "S3"], COL_EDGE_TIME: [45170, 45171]})
    users = pd.DataFrame(
        {
            COL_ID: ["S1", "S2", "S3"],
            COL_GRADE: ["大一", "大一", "大二"],
            COL_MAJOR_CAT: ["工科", "工科", "文科"],
            COL_MAJOR: ["计算机科学", "计算机科学", "法学"],
            COL_CLUBS: ["编程协会,学生会", "编程协会", "话剧社"],
            COL_CLASS: ["计算机科学 1班", "计算机科学 1班", "法学 1班"],
        }
    )
    behavior = pd.DataFrame(
        {
            COL_ID: ["S1", "S2", "S3"],
            COL_POSTS: [10, 9, 3],
            COL_INTERACTION: [12.0, 11.0, 5.0],
            COL_ACTIVITY_COUNT: [2, 1, 1],
            COL_TECH: [8, 7, 1],
            COL_CULTURE: [2, 3, 9],
            COL_ACTIVE_PERIOD: ["全天", "晚上", "上午"],
        }
    )
    data = standardize_frames(friends, users, behavior)
    validate_data(data)
    assert list(data.friends[COL_U1]) == ["S1", "S2"]
    assert data.behavior[COL_INTERACTION].dtype.kind in {"f", "i"}
