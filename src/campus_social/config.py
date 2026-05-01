"""Configuration loading and path resolution."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG: dict[str, Any] = {
    "project": {"name": "campus_social", "random_seed": 20260430},
    "paths": {"input": "data/校园圈抽样数据.xlsx", "output": "runs/final"},
    "community": {"min_top_size": None, "layout_seed": 20260430},
    "recommend": {"target_user": "S11", "weights": {}},
    "diffusion": {
        "horizon_hours": 48,
        "start_clock_hour": 12,
        "topic": "tech",
        "monte_carlo_iterations": 400,
        "key_user_top_n": 20,
    },
    "push": {
        "topic": "culture",
        "active_quantile": 0.50,
        "daily_quota": 10,
        "days": 2,
        "candidate_pool_size": 45,
        "greedy_iterations_native": 300,
        "greedy_iterations_python": 100,
        "stability_seed_count": 5,
        "stability_iterations_per_seed": 200,
        "final_iterations": 600,
        "slots": [
            {"hour": 0, "label": "D1 12:00"},
            {"hour": 3, "label": "D1 15:00"},
            {"hour": 8, "label": "D1 20:00"},
            {"hour": 22, "label": "D2 10:00"},
            {"hour": 24, "label": "D2 12:00"},
            {"hour": 27, "label": "D2 15:00"},
            {"hour": 32, "label": "D2 20:00"},
            {"hour": 46, "label": "D3 10:00"},
        ],
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries."""

    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration and merge it with defaults."""

    if path is None:
        return deepcopy(DEFAULT_CONFIG)

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    cfg = deep_merge(DEFAULT_CONFIG, loaded)
    cfg["_config_path"] = str(config_path.resolve())
    return cfg


def resolve_existing_path(path: str | Path, *, config_path: str | Path | None = None) -> Path:
    """Resolve a path, also trying the project parent for copied contest data."""

    raw = Path(path)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(Path.cwd() / raw)
        if config_path is not None:
            candidates.append(Path(config_path).resolve().parent / raw)
        candidates.append(PROJECT_ROOT / raw)
        candidates.append(PROJECT_ROOT.parent / raw)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raw_text = str(path).lower()
    if "xlsx" in raw_text or "xls" in raw_text:
        for base in [Path.cwd(), PROJECT_ROOT, PROJECT_ROOT.parent]:
            for folder in [base / "data", base.parent / "data"]:
                matches = sorted(folder.glob("*.xlsx")) if folder.exists() else []
                if matches:
                    return matches[0].resolve()
    if "docx" in raw_text:
        for base in [Path.cwd(), PROJECT_ROOT, PROJECT_ROOT.parent]:
            for folder in [base / "data", base.parent / "data"]:
                matches = sorted(folder.glob("*.docx")) if folder.exists() else []
                if matches:
                    return matches[0].resolve()

    tried = "\n".join(f"- {c}" for c in candidates)
    raise FileNotFoundError(f"Cannot find path {path!s}. Tried:\n{tried}")


def resolve_output_path(path: str | Path) -> Path:
    """Resolve an output path relative to the current working directory."""

    raw = Path(path)
    return raw if raw.is_absolute() else (Path.cwd() / raw)
