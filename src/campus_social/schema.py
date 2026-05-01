"""Input schema definitions and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from campus_social.exceptions import DataValidationError

SHEET_FRIENDS = "好友关系表"
SHEET_USERS = "用户属性表"
SHEET_BEHAVIOR = "行为数据表"

COL_U1 = "学生1"
COL_U2 = "学生2"
COL_EDGE_TIME = "建立时间"
COL_ID = "学生ID"
COL_GRADE = "年级"
COL_MAJOR_CAT = "专业类别"
COL_MAJOR = "具体专业"
COL_CLUBS = "所属社团"
COL_CLASS = "班级"
COL_POSTS = "动态发布数量"
COL_INTERACTION = "平均互动频率(次/周)"
COL_ACTIVITY_COUNT = "活动参与次数"
COL_TECH = "科技类话题参与度"
COL_CULTURE = "文化类话题参与度"
COL_ACTIVE_PERIOD = "活跃时段"

REQUIRED_SHEETS = [SHEET_FRIENDS, SHEET_USERS, SHEET_BEHAVIOR]
FRIEND_COLUMNS = [COL_U1, COL_U2, COL_EDGE_TIME]
USER_COLUMNS = [COL_ID, COL_GRADE, COL_MAJOR_CAT, COL_MAJOR, COL_CLUBS, COL_CLASS]
BEHAVIOR_COLUMNS = [
    COL_ID,
    COL_POSTS,
    COL_INTERACTION,
    COL_ACTIVITY_COUNT,
    COL_TECH,
    COL_CULTURE,
    COL_ACTIVE_PERIOD,
]
NUMERIC_BEHAVIOR_COLUMNS = [COL_POSTS, COL_INTERACTION, COL_ACTIVITY_COUNT, COL_TECH, COL_CULTURE]


@dataclass(frozen=True)
class CampusData:
    """Container for the three normalized input tables."""

    friends: pd.DataFrame
    users: pd.DataFrame
    behavior: pd.DataFrame


def normalize_student_id(value: object) -> str:
    """Normalize student identifiers such as S11."""

    if pd.isna(value):
        return ""
    text = str(value).strip().upper()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def natural_student_key(student_id: str) -> tuple[int, str]:
    """Sort S1, S2, ... S10 naturally while preserving unknown ids."""

    text = normalize_student_id(student_id)
    if len(text) >= 2 and text[0] == "S" and text[1:].isdigit():
        return (int(text[1:]), text)
    return (10**9, text)


def split_clubs(value: object) -> list[str]:
    """Split the comma-separated club column into a clean list."""

    if pd.isna(value):
        return []
    text = str(value).replace("，", ",")
    return [part.strip() for part in text.split(",") if part.strip()]


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(col).strip() for col in out.columns]
    return out


def _require_columns(df: pd.DataFrame, required: Iterable[str], table_name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(f"{table_name} missing required columns: {missing}")


def standardize_frames(friends: pd.DataFrame, users: pd.DataFrame, behavior: pd.DataFrame) -> CampusData:
    """Clean column names, ids, duplicate rows and numeric behavior columns."""

    friends = _strip_columns(friends).dropna(how="all").copy()
    users = _strip_columns(users).dropna(how="all").copy()
    behavior = _strip_columns(behavior).dropna(how="all").copy()

    _require_columns(friends, FRIEND_COLUMNS, SHEET_FRIENDS)
    _require_columns(users, USER_COLUMNS, SHEET_USERS)
    _require_columns(behavior, BEHAVIOR_COLUMNS, SHEET_BEHAVIOR)

    for col in [COL_U1, COL_U2]:
        friends[col] = friends[col].map(normalize_student_id)
    users[COL_ID] = users[COL_ID].map(normalize_student_id)
    behavior[COL_ID] = behavior[COL_ID].map(normalize_student_id)

    friends = friends[(friends[COL_U1] != "") & (friends[COL_U2] != "")]
    friends = friends[friends[COL_U1] != friends[COL_U2]]

    for col in [COL_GRADE, COL_MAJOR_CAT, COL_MAJOR, COL_CLUBS, COL_CLASS]:
        users[col] = users[col].fillna("").astype(str).str.strip()
    behavior[COL_ACTIVE_PERIOD] = behavior[COL_ACTIVE_PERIOD].fillna("全天").astype(str).str.strip()
    for col in NUMERIC_BEHAVIOR_COLUMNS:
        behavior[col] = pd.to_numeric(behavior[col], errors="coerce").fillna(0.0)

    if pd.api.types.is_numeric_dtype(friends[COL_EDGE_TIME]):
        friends[COL_EDGE_TIME] = pd.to_datetime(
            friends[COL_EDGE_TIME], unit="D", origin="1899-12-30", errors="coerce"
        )
    else:
        friends[COL_EDGE_TIME] = pd.to_datetime(friends[COL_EDGE_TIME], errors="coerce")

    edge_pairs = friends[[COL_U1, COL_U2]].apply(lambda row: tuple(sorted(row)), axis=1)
    friends = friends.assign(_pair=edge_pairs).drop_duplicates("_pair").drop(columns="_pair")
    users = users.drop_duplicates(COL_ID, keep="first")
    behavior = behavior.drop_duplicates(COL_ID, keep="first")

    return CampusData(friends=friends.reset_index(drop=True), users=users.reset_index(drop=True), behavior=behavior.reset_index(drop=True))


def validate_data(data: CampusData) -> None:
    """Validate referential integrity across the three tables."""

    _require_columns(data.friends, FRIEND_COLUMNS, SHEET_FRIENDS)
    _require_columns(data.users, USER_COLUMNS, SHEET_USERS)
    _require_columns(data.behavior, BEHAVIOR_COLUMNS, SHEET_BEHAVIOR)

    user_ids = set(data.users[COL_ID])
    behavior_ids = set(data.behavior[COL_ID])
    if not user_ids:
        raise DataValidationError("用户属性表 is empty.")
    if data.users[COL_ID].duplicated().any():
        raise DataValidationError("用户属性表 contains duplicate 学生ID values.")
    if data.behavior[COL_ID].duplicated().any():
        raise DataValidationError("行为数据表 contains duplicate 学生ID values.")

    missing_behavior = sorted(user_ids - behavior_ids, key=natural_student_key)
    if missing_behavior:
        raise DataValidationError(f"Behavior rows missing for users: {missing_behavior[:10]}")

    edge_ids = set(data.friends[COL_U1]) | set(data.friends[COL_U2])
    unknown = sorted(edge_ids - user_ids, key=natural_student_key)
    if unknown:
        raise DataValidationError(f"Friend edges reference unknown users: {unknown[:10]}")
