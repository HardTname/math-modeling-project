"""Excel loading for the contest workbook."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from campus_social.schema import (
    REQUIRED_SHEETS,
    SHEET_BEHAVIOR,
    SHEET_FRIENDS,
    SHEET_USERS,
    CampusData,
    standardize_frames,
    validate_data,
)


def read_campus_excel(path: str | Path) -> CampusData:
    """Read and validate the workbook with the three required sheets."""

    workbook = Path(path)
    xl = pd.ExcelFile(workbook)
    missing = [sheet for sheet in REQUIRED_SHEETS if sheet not in xl.sheet_names]
    if missing:
        raise ValueError(f"Workbook {workbook} missing sheets: {missing}; found {xl.sheet_names}")

    friends = pd.read_excel(workbook, sheet_name=SHEET_FRIENDS)
    users = pd.read_excel(workbook, sheet_name=SHEET_USERS)
    behavior = pd.read_excel(workbook, sheet_name=SHEET_BEHAVIOR)
    data = standardize_frames(friends, users, behavior)
    validate_data(data)
    return data
