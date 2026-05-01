"""Question 4: push strategy optimization for a culture topic."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from campus_social.feature_engineering import build_user_feature_frame, minmax
from campus_social.native_loader import load_native
from campus_social.progress import ProgressBar
from campus_social.q3_diffusion import DiffusionArrays, _stats_from_result, prepare_diffusion_arrays, simulate_diffusion


ProgressCallback = Callable[[float, str], None]
CandidatePair = tuple[str, float, str, int]
PlanRecord = dict[str, object]

PRIORITY_CULTURE_PARTICIPATION_WEIGHT = 0.35
PRIORITY_INTERACTION_WEIGHT = 0.20
PRIORITY_DEGREE_WEIGHT = 0.20
PRIORITY_CORE_NUMBER_WEIGHT = 0.10
PRIORITY_ACTIVITY_SCORE_WEIGHT = 0.15

DEFAULT_ACTIVE_QUANTILE = 0.5
DEFAULT_CANDIDATE_POOL_SIZE = 45
DEFAULT_PUSH_DAYS = 2
DEFAULT_DAILY_QUOTA = 10
DEFAULT_HORIZON_HOURS = 48
DEFAULT_START_CLOCK_HOUR = 12
DEFAULT_PROGRESS_CHUNKS = 20
DEFAULT_GREEDY_NATIVE_ITERATIONS = 300
DEFAULT_GREEDY_MIN_PYTHON_ITERATIONS = 50
DEFAULT_LOCAL_SEARCH_PYTHON_ITERATIONS = 100
DEFAULT_LOCAL_SEARCH_MIN_IMPROVEMENT = 0.5
DEFAULT_PROGRESS_GREEDY_ROUNDS = 4
DEFAULT_PLAN_VALIDATION_TOP_K = 8
DEFAULT_PLAN_VALIDATION_SEED_COUNT = 5
DEFAULT_PLAN_VALIDATION_ITERATIONS = 1000
DEFAULT_FINAL_ITERATIONS = 600
DEFAULT_STABILITY_SEED_COUNT = 5
DEFAULT_STABILITY_MIN_ITERATIONS = 100
DEFAULT_MARKDOWN_MAX_ROWS = 20

HOURS_PER_DAY = 24.0
GREEDY_PROGRESS_CAP = 0.98
PROGRESS_GREEDY_END = 0.35
PROGRESS_LOCAL_SEARCH_END = 0.70
PROGRESS_PLAN_VALIDATION_END = 0.86
PROGRESS_FINAL_SIM_END = 0.90
PROGRESS_STABILITY_END = 0.97
PROGRESS_OUTPUTS = 0.99
Q4_FINAL_SEED_OFFSET = 4000
Q4_STABILITY_SEED_OFFSET = 900000
LOCAL_SEARCH_SEED_OFFSET = 810000
PLAN_VALIDATION_SEED_OFFSET = 1200000
STABILITY_SEED_STRIDE = 15485863
LOCAL_SEARCH_ROUND_SEED_STRIDE = 1000003
PUSH_ORDER_SEED_STRIDE = 104729
PLAN_VALIDATION_SEED_STRIDE = 32452843

PLOT_FIGSIZE = (8, 4.8)
PLOT_DPI = 180


def active_users(user_features: pd.DataFrame, quantile: float) -> pd.DataFrame:
    """Select users considered active enough to receive pushes."""

    if user_features.empty:
        return user_features
    threshold = float(user_features["activity_score"].quantile(float(quantile)))
    return user_features[user_features["activity_score"] >= threshold].copy()


def _candidate_priority(df: pd.DataFrame) -> pd.Series:
    """Culture-topic priority used only to prune the active-user candidate pool."""

    return (
        minmax(df["culture_participation"]) * PRIORITY_CULTURE_PARTICIPATION_WEIGHT
        + minmax(df["interaction"]) * PRIORITY_INTERACTION_WEIGHT
        + minmax(df["degree"]) * PRIORITY_DEGREE_WEIGHT
        + minmax(df["core_number"]) * PRIORITY_CORE_NUMBER_WEIGHT
        + minmax(df["activity_score"]) * PRIORITY_ACTIVITY_SCORE_WEIGHT
    )


def _candidate_pool(graph: nx.Graph, config: dict) -> pd.DataFrame:
    """Return the active candidate pool used by greedy and local search."""

    pcfg = config.get("push", {})
    user_features = build_user_feature_frame(graph, None)
    active = active_users(user_features, float(pcfg.get("active_quantile", DEFAULT_ACTIVE_QUANTILE))).copy()
    if active.empty:
        return active
    active["priority"] = _candidate_priority(active)
    pool_size = int(pcfg.get("candidate_pool_size", DEFAULT_CANDIDATE_POOL_SIZE))
    pool = active.sort_values(["priority", "degree", "culture_participation"], ascending=False).head(pool_size).copy()
    return pool.set_index("student_id", drop=False)


def legal_push_candidates(config: dict, horizon_hours: float) -> list[dict[str, object]]:
    """Return configured push times that fall strictly inside [0, horizon)."""

    pcfg = config.get("push", {})
    raw_candidates = pcfg.get("push_time_candidates", pcfg.get("slots", []))
    days = int(pcfg.get("days", DEFAULT_PUSH_DAYS))
    candidates: list[dict[str, object]] = []
    for item in raw_candidates:
        hour = float(item["hour"])
        if not (0.0 <= hour < horizon_hours):
            continue
        day_window = int(hour // HOURS_PER_DAY) + 1
        if not (1 <= day_window <= days):
            continue
        label = str(item.get("label", f"day{day_window}+{hour:g}h"))
        if label.upper().startswith("D3"):
            continue
        candidates.append({"hour": hour, "label": label, "day_window": day_window})
    candidates.sort(key=lambda x: (float(x["hour"]), str(x["label"])))
    return candidates


def _native_graph_arrays(arrays: DiffusionArrays) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.ascontiguousarray(arrays.indptr, dtype=np.int32),
        np.ascontiguousarray(arrays.indices, dtype=np.int32),
        np.ascontiguousarray(arrays.participation, dtype=np.float64),
        np.ascontiguousarray(arrays.interaction, dtype=np.float64),
        np.ascontiguousarray(arrays.active_slot, dtype=np.int32),
    )


def _event_arrays(events: list[tuple[float, int]]) -> tuple[np.ndarray, np.ndarray]:
    if not events:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)
    return (
        np.ascontiguousarray([float(t) for t, _ in events], dtype=np.float64),
        np.ascontiguousarray([int(u) for _, u in events], dtype=np.int32),
    )


def _seed_user_array(seed_users: list[int]) -> np.ndarray:
    return np.ascontiguousarray([int(u) for u in seed_users], dtype=np.int32)


def _evaluate_marginals_native(
    arrays: DiffusionArrays,
    seed_users: list[int],
    base_events: list[tuple[float, int]],
    candidate_events: list[tuple[float, int]],
    horizon_hours: float,
    iterations: int,
    seed: int,
    start_clock_hour: int,
    show_progress: bool = False,
    progress_label: str = "Q4 greedy",
    progress_chunks: int = DEFAULT_PROGRESS_CHUNKS,
    progress_callback: ProgressCallback | None = None,
) -> list[float] | None:
    backend = load_native()
    if not backend.available:
        return None

    indptr, indices, participation, interaction, active_slot = _native_graph_arrays(arrays)
    seed_user_values = _seed_user_array(seed_users)
    base_push_times, base_push_users = _event_arrays(base_events)

    def evaluate_chunk(events: list[tuple[float, int]]) -> list[float]:
        candidate_push_times, candidate_push_users = _event_arrays(events)
        return list(
            backend.module.evaluate_push_marginals(
                indptr,
                indices,
                participation,
                interaction,
                active_slot,
                seed_user_values,
                base_push_times,
                base_push_users,
                candidate_push_times,
                candidate_push_users,
                float(horizon_hours),
                int(iterations),
                int(seed),
                int(start_clock_hour),
            )
        )

    try:
        if not show_progress or len(candidate_events) <= 1:
            values = evaluate_chunk(candidate_events)
            if progress_callback:
                progress_callback(1.0, f"{progress_label}: {len(candidate_events)} candidates")
            return values

        values: list[float] = []
        chunks = max(1, min(int(progress_chunks), len(candidate_events)))
        chunk_size = max(1, int(math.ceil(len(candidate_events) / chunks)))
        for start in range(0, len(candidate_events), chunk_size):
            stop = min(start + chunk_size, len(candidate_events))
            values.extend(evaluate_chunk(candidate_events[start:stop]))
            if progress_callback:
                progress_callback(stop / len(candidate_events), f"{progress_label}: {stop}/{len(candidate_events)}")
        return values
    except Exception:
        return None


def _expected_spread_native(
    arrays: DiffusionArrays,
    seed_users: list[int],
    push_events: list[tuple[float, int]],
    horizon_hours: float,
    iterations: int,
    seed: int,
    start_clock_hour: int,
) -> float | None:
    backend = load_native()
    if not backend.available:
        return None
    try:
        indptr, indices, participation, interaction, active_slot = _native_graph_arrays(arrays)
        push_times, push_users = _event_arrays(push_events)
        result = backend.module.simulate_diffusion(
            indptr,
            indices,
            participation,
            interaction,
            active_slot,
            _seed_user_array(seed_users),
            push_times,
            push_users,
            float(horizon_hours),
            int(iterations),
            int(seed),
            int(start_clock_hour),
        )
        return float(np.mean(np.asarray(dict(result)["final_reached_counts"], dtype=float)))
    except Exception:
        return None


def _expected_spread(
    arrays: DiffusionArrays,
    seed_users: list[int],
    push_events: list[tuple[float, int]],
    horizon_hours: float,
    iterations: int,
    seed: int,
    start_clock_hour: int,
) -> float:
    result = simulate_diffusion(arrays, seed_users, push_events, horizon_hours, iterations, seed, start_clock_hour)
    return float(np.mean(np.asarray(result["final_reached_counts"], dtype=float)))


def _evaluate_marginals_py(
    arrays: DiffusionArrays,
    seed_users: list[int],
    base_events: list[tuple[float, int]],
    candidate_events: list[tuple[float, int]],
    base_expected: float,
    horizon_hours: float,
    iterations: int,
    seed: int,
    start_clock_hour: int,
    show_progress: bool = False,
    progress_label: str = "Q4 greedy python",
    progress_callback: ProgressCallback | None = None,
) -> list[float]:
    gains: list[float] = []
    for idx, candidate in enumerate(candidate_events, start=1):
        expected = _expected_spread(
            arrays,
            seed_users,
            [*base_events, candidate],
            horizon_hours,
            iterations,
            seed,
            start_clock_hour,
        )
        gains.append(expected - base_expected)
        if progress_callback:
            progress_callback(idx / max(1, len(candidate_events)), f"{progress_label}: {idx}/{len(candidate_events)}")
    return gains


def _markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = DEFAULT_MARKDOWN_MAX_ROWS) -> str:
    if df.empty:
        return "No push action selected."
    view = df[columns].head(max_rows)
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = ["| " + " | ".join(str(row[col]) for col in columns) + " |" for _, row in view.iterrows()]
    return "\n".join([header, sep, *rows])


def _array_summary(values: list[float] | np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {"mean": 0.0, "std": 0.0, "p05": 0.0, "p95": 0.0}
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "p05": float(np.quantile(array, 0.05)),
        "p95": float(np.quantile(array, 0.95)),
    }


def _stability_check(
    arrays: DiffusionArrays,
    push_events: list[tuple[float, int]],
    horizon_hours: float,
    iterations_per_seed: int,
    seed_count: int,
    seed: int,
    start_clock_hour: int,
    show_progress: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, object]:
    safe_seed_count = max(1, int(seed_count))
    safe_iterations = max(1, int(iterations_per_seed))
    seeds = [int(seed + (idx + 1) * STABILITY_SEED_STRIDE) for idx in range(safe_seed_count)]
    all_reached: list[float] = []
    per_seed: list[dict[str, object]] = []
    native_flags: list[bool] = []
    native_reasons: list[str] = []

    for idx, check_seed in enumerate(seeds, start=1):
        result = simulate_diffusion(arrays, [], push_events, horizon_hours, safe_iterations, check_seed, start_clock_hour)
        reached = np.asarray(result["final_reached_counts"], dtype=float)
        all_reached.extend(float(value) for value in reached)
        summary = _array_summary(reached)
        per_seed.append(
            {
                "seed": check_seed,
                "mean_final_reached": summary["mean"],
                "std_final_reached": summary["std"],
                "p05_final_reached": summary["p05"],
                "p95_final_reached": summary["p95"],
                "native_used": bool(result.get("native_used", False)),
            }
        )
        native_flags.append(bool(result.get("native_used", False)))
        reason = str(result.get("native_reason", ""))
        if reason:
            native_reasons.append(reason)
        if progress_callback:
            progress_callback(idx / safe_seed_count, f"Q4 stability: {idx}/{safe_seed_count}")

    overall = _array_summary(all_reached)
    return {
        "seed_count": safe_seed_count,
        "iterations_per_seed": safe_iterations,
        "seeds": seeds,
        "final_reached_mean": overall["mean"],
        "final_reached_std": overall["std"],
        "final_reached_p05": overall["p05"],
        "final_reached_p95": overall["p95"],
        "native_used_all_runs": bool(native_flags and all(native_flags)),
        "native_reason": native_reasons[0] if native_reasons else "",
        "per_seed": per_seed,
    }


def _marginal_gain_check(plan: pd.DataFrame, threshold: float) -> dict[str, object]:
    if plan.empty or "marginal_gain" not in plan.columns:
        return {
            "threshold": float(threshold),
            "min_selected_marginal_gain": 0.0,
            "selected_above_threshold_count": 0,
            "selected_count": 0,
            "all_selected_above_threshold": True,
        }
    gains = plan["marginal_gain"].astype(float).dropna().to_numpy()
    if not len(gains):
        return {
            "threshold": float(threshold),
            "min_selected_marginal_gain": 0.0,
            "selected_above_threshold_count": 0,
            "selected_count": int(len(plan)),
            "all_selected_above_threshold": True,
        }
    return {
        "threshold": float(threshold),
        "min_selected_marginal_gain": float(gains.min()),
        "selected_above_threshold_count": int(np.sum(gains > float(threshold))),
        "selected_count": int(len(gains)),
        "all_selected_above_threshold": bool(np.all(gains > float(threshold))),
    }


def _plan_events(plan: pd.DataFrame, arrays: DiffusionArrays) -> list[tuple[float, int]]:
    return [(float(row.relative_hour), int(arrays.index[row.student_id])) for row in plan.itertuples(index=False)]


def _make_plan_row(
    order: int,
    student_id: str,
    hour: float,
    label: str,
    day_window: int,
    pool_row: pd.Series,
    base_expected: float,
    expected_after_select: float,
    initial_source: str,
) -> dict[str, object]:
    return {
        "push_order": int(order),
        "day_window": int(day_window),
        "relative_hour": float(hour),
        "slot_label": str(label),
        "student_id": str(student_id),
        "active_period": pool_row["active_period"],
        "culture_participation": float(pool_row["culture_participation"]),
        "tech_participation": float(pool_row["tech_participation"]),
        "interaction": float(pool_row["interaction"]),
        "degree": int(pool_row["degree"]),
        "activity_score": float(pool_row["activity_score"]),
        "marginal_gain": float(expected_after_select) - float(base_expected),
        "expected_spread_before_select": float(base_expected),
        "expected_spread_after_select": float(expected_after_select),
        "initial_source": initial_source,
    }


def _evaluate_candidate_totals(
    arrays: DiffusionArrays,
    base_events: list[tuple[float, int]],
    candidate_events: list[tuple[float, int]],
    horizon_hours: float,
    native_iterations: int,
    python_iterations: int,
    seed: int,
    start_clock_hour: int,
    show_progress: bool,
    progress_label: str,
    progress_chunks: int,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list[float], bool]:
    native_totals = _evaluate_marginals_native(
        arrays,
        [],
        base_events,
        candidate_events,
        horizon_hours,
        native_iterations,
        seed,
        start_clock_hour,
        show_progress=show_progress,
        progress_label=progress_label,
        progress_chunks=progress_chunks,
        progress_callback=progress_callback,
    )
    if native_totals is not None:
        return [float(value) for value in native_totals], True

    base_expected = _expected_spread(
        arrays,
        [],
        base_events,
        horizon_hours,
        python_iterations,
        seed,
        start_clock_hour,
    )
    gains = _evaluate_marginals_py(
        arrays,
        [],
        base_events,
        candidate_events,
        base_expected,
        horizon_hours,
        python_iterations,
        seed,
        start_clock_hour,
        show_progress=show_progress,
        progress_label=f"{progress_label} py",
        progress_callback=progress_callback,
    )
    return [float(base_expected) + float(gain) for gain in gains], False


def _plan_events_from_records(records: list[PlanRecord], arrays: DiffusionArrays) -> list[tuple[float, int]]:
    return [(float(record["relative_hour"]), int(arrays.index[str(record["student_id"])])) for record in records]


def _day_counts_from_records(records: list[PlanRecord], days: int) -> dict[int, int]:
    counts = {day: 0 for day in range(1, days + 1)}
    for record in records:
        day_window = int(record["day_window"])
        counts[day_window] = counts.get(day_window, 0) + 1
    return counts


def _greedy_candidate_pairs(
    pool: pd.DataFrame,
    selected_users: set[str],
    available_slots: list[dict[str, object]],
) -> list[CandidatePair]:
    candidate_pairs: list[CandidatePair] = []
    for student_id in pool.index:
        student_key = str(student_id)
        if student_key in selected_users:
            continue
        for slot in available_slots:
            candidate_pairs.append(
                (student_key, float(slot["hour"]), str(slot["label"]), int(slot["day_window"]))
            )
    return candidate_pairs


def _local_replacement_candidate_pairs(
    pool: pd.DataFrame,
    slots: list[dict[str, object]],
    selected: PlanRecord,
    base_records: list[PlanRecord],
    days: int,
    daily_quota: int,
) -> tuple[list[CandidatePair], int | None]:
    selected_id = str(selected["student_id"])
    base_selected_users = {str(record["student_id"]) for record in base_records}
    base_day_counts = _day_counts_from_records(base_records, days)
    candidate_pairs: list[CandidatePair] = []
    original_idx: int | None = None

    for student_id in pool.index:
        student_key = str(student_id)
        if student_key in base_selected_users:
            continue
        for slot in slots:
            day_window = int(slot["day_window"])
            if base_day_counts.get(day_window, 0) >= daily_quota:
                continue
            candidate = (student_key, float(slot["hour"]), str(slot["label"]), day_window)
            if (
                student_key == selected_id
                and abs(float(slot["hour"]) - float(selected["relative_hour"])) <= 1e-9
                and str(slot["label"]) == str(selected["slot_label"])
            ):
                original_idx = len(candidate_pairs)
            candidate_pairs.append(candidate)

    return candidate_pairs, original_idx


def _local_search_seed(seed_base: int, round_idx: int, push_order: int) -> int:
    return int(seed_base + round_idx * LOCAL_SEARCH_ROUND_SEED_STRIDE + push_order * PUSH_ORDER_SEED_STRIDE)


def _evaluate_single_round_candidates(
    arrays: DiffusionArrays,
    seed_users: list[int],
    selected_events: list[tuple[float, int]],
    candidate_pairs: list[CandidatePair],
    horizon_hours: float,
    native_iterations: int,
    python_iterations: int,
    eval_seed: int,
    start_clock_hour: int,
    show_progress: bool,
    progress_label: str,
    progress_chunks: int,
    progress_callback: ProgressCallback | None = None,
) -> tuple[float, list[float], list[float], bool]:
    candidate_events = [(hour, int(arrays.index[student_id])) for student_id, hour, _, _ in candidate_pairs]
    native_totals = _evaluate_marginals_native(
        arrays,
        seed_users,
        selected_events,
        candidate_events,
        horizon_hours,
        native_iterations,
        eval_seed,
        start_clock_hour,
        show_progress=show_progress,
        progress_label=progress_label,
        progress_chunks=progress_chunks,
        progress_callback=progress_callback,
    )
    if native_totals is not None:
        native_base_expected = _expected_spread_native(
            arrays,
            seed_users,
            selected_events,
            horizon_hours,
            native_iterations,
            eval_seed,
            start_clock_hour,
        )
        if native_base_expected is not None:
            base_expected = native_base_expected
            expected_after_values = [float(total) for total in native_totals]
            gains = [total - base_expected for total in expected_after_values]
            return base_expected, gains, expected_after_values, True

    base_expected = _expected_spread(
        arrays,
        seed_users,
        selected_events,
        horizon_hours,
        python_iterations,
        eval_seed,
        start_clock_hour,
    )
    gains = _evaluate_marginals_py(
        arrays,
        seed_users,
        selected_events,
        candidate_events,
        base_expected,
        horizon_hours,
        python_iterations,
        eval_seed,
        start_clock_hour,
        show_progress=show_progress,
        progress_label=f"{progress_label} py",
        progress_callback=progress_callback,
    )
    expected_after_values = [base_expected + float(gain) for gain in gains]
    return base_expected, gains, expected_after_values, False


def _evaluate_local_replacement_candidates(
    arrays: DiffusionArrays,
    current_records: list[PlanRecord],
    row_pos: int,
    round_idx: int,
    candidate_pairs: list[CandidatePair],
    original_idx: int,
    horizon_hours: float,
    native_iterations: int,
    python_iterations: int,
    eval_seed: int,
    start_clock_hour: int,
    show_progress: bool,
    progress_label: str,
    progress_chunks: int,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list[PlanRecord], PlanRecord | None, bool]:
    selected = current_records[row_pos]
    selected_id = str(selected["student_id"])
    base_records = current_records[:row_pos] + current_records[row_pos + 1 :]
    base_events = _plan_events_from_records(base_records, arrays)
    candidate_events = [(hour, int(arrays.index[student_id])) for student_id, hour, _, _ in candidate_pairs]

    def row_progress(fraction: float, detail: str) -> None:
        if progress_callback:
            progress_callback((row_pos + fraction) / max(1, len(current_records)), detail)

    totals, native_used = _evaluate_candidate_totals(
        arrays,
        base_events,
        candidate_events,
        horizon_hours,
        native_iterations,
        python_iterations,
        eval_seed,
        start_clock_hour,
        show_progress,
        progress_label,
        progress_chunks,
        progress_callback=row_progress,
    )
    original_total = float(totals[original_idx])
    base_expected = _expected_spread_native(
        arrays,
        [],
        base_events,
        horizon_hours,
        native_iterations if native_used else python_iterations,
        eval_seed,
        start_clock_hour,
    )
    if base_expected is None:
        base_expected = _expected_spread(
            arrays,
            [],
            base_events,
            horizon_hours,
            python_iterations,
            eval_seed,
            start_clock_hour,
        )

    audit_rows: list[PlanRecord] = []
    best: PlanRecord | None = None
    for candidate_idx, (student_id, hour, label, day_window) in enumerate(candidate_pairs):
        total = float(totals[candidate_idx])
        improvement = total - original_total
        audit_rows.append(
            {
                "round": round_idx,
                "replace_push_order": int(selected["push_order"]),
                "old_student_id": selected_id,
                "old_slot_label": str(selected["slot_label"]),
                "old_relative_hour": float(selected["relative_hour"]),
                "new_student_id": student_id,
                "new_slot_label": label,
                "new_relative_hour": hour,
                "new_day_window": day_window,
                "expected_spread_original": original_total,
                "expected_spread_after_swap": total,
                "improvement": improvement,
                "native_used": native_used,
            }
        )
        if best is None or improvement > float(best["improvement"]):
            best = {
                "row_pos": row_pos,
                "replace_push_order": int(selected["push_order"]),
                "old_student_id": selected_id,
                "old_slot_label": str(selected["slot_label"]),
                "old_relative_hour": float(selected["relative_hour"]),
                "student_id": student_id,
                "hour": hour,
                "label": label,
                "day_window": day_window,
                "base_expected": float(base_expected),
                "expected_after_select": total,
                "improvement": improvement,
                "native_used": native_used,
            }
    return audit_rows, best, native_used


def _local_replacement_search(
    graph: nx.Graph,
    arrays: DiffusionArrays,
    plan: pd.DataFrame,
    config: dict,
    initial_source: str,
    progress_callback: ProgressCallback | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Improve a greedy plan by checking one-action replacements."""

    pcfg = config.get("push", {})
    enabled = bool(pcfg.get("local_search_enabled", False))
    if not enabled or plan.empty:
        return plan, pd.DataFrame(), {
            "enabled": enabled,
            "adopted_count": 0,
            "best_improvement": 0.0,
            "reason": "disabled" if not enabled else "empty_plan",
        }

    horizon = float(config.get("diffusion", {}).get("horizon_hours", DEFAULT_HORIZON_HOURS))
    start_clock = int(config.get("diffusion", {}).get("start_clock_hour", DEFAULT_START_CLOCK_HOUR))
    seed_base = int(config.get("project", {}).get("random_seed", 20260430)) + LOCAL_SEARCH_SEED_OFFSET
    daily_quota = int(pcfg.get("daily_quota", DEFAULT_DAILY_QUOTA))
    days = int(pcfg.get("days", DEFAULT_PUSH_DAYS))
    native_iterations = int(
        pcfg.get(
            "local_search_iterations_native",
            pcfg.get("greedy_iterations_native", DEFAULT_GREEDY_NATIVE_ITERATIONS),
        )
    )
    python_iterations = int(
        pcfg.get(
            "local_search_iterations_python",
            pcfg.get("greedy_iterations_python", DEFAULT_LOCAL_SEARCH_PYTHON_ITERATIONS),
        )
    )
    min_improvement = float(pcfg.get("local_search_min_improvement", DEFAULT_LOCAL_SEARCH_MIN_IMPROVEMENT))
    max_rounds = max(1, int(pcfg.get("local_search_max_rounds", 1)))
    progress_chunks = int(pcfg.get("progress_chunks", DEFAULT_PROGRESS_CHUNKS))
    show_progress = bool(config.get("project", {}).get("progress", False))

    pool = _candidate_pool(graph, config)
    slots = legal_push_candidates(config, horizon)
    current_records: list[PlanRecord] = plan.reset_index(drop=True).to_dict("records")
    audit_rows: list[PlanRecord] = []
    adopted_rows: list[PlanRecord] = []
    native_used_any = False

    for round_idx in range(1, max_rounds + 1):
        if not current_records:
            break

        round_best: PlanRecord | None = None
        for row_pos, selected in enumerate(current_records):
            base_records = current_records[:row_pos] + current_records[row_pos + 1 :]
            candidate_pairs, original_idx = _local_replacement_candidate_pairs(
                pool,
                slots,
                selected,
                base_records,
                days,
                daily_quota,
            )
            if not candidate_pairs or original_idx is None:
                continue

            eval_seed = _local_search_seed(seed_base, round_idx, int(selected["push_order"]))
            row_audit, row_best, native_used = _evaluate_local_replacement_candidates(
                arrays,
                current_records,
                row_pos,
                round_idx,
                candidate_pairs,
                original_idx,
                horizon,
                native_iterations,
                python_iterations,
                eval_seed,
                start_clock,
                show_progress,
                f"Q4 local r{round_idx} o{int(selected['push_order'])}",
                progress_chunks,
                progress_callback=progress_callback,
            )
            audit_rows.extend(row_audit)
            native_used_any = native_used_any or native_used
            if row_best is not None and (
                round_best is None or float(row_best["improvement"]) > float(round_best["improvement"])
            ):
                round_best = row_best

        if round_best is None or float(round_best["improvement"]) <= min_improvement:
            break

        row_pos = int(round_best["row_pos"])
        student_id = str(round_best["student_id"])
        pool_row = pool.loc[student_id]
        replacement_row = _make_plan_row(
            int(round_best["replace_push_order"]),
            student_id,
            float(round_best["hour"]),
            str(round_best["label"]),
            int(round_best["day_window"]),
            pool_row,
            float(round_best["base_expected"]),
            float(round_best["expected_after_select"]),
            initial_source,
        )
        replacement_row.update(
            {
                "local_search_replaced": True,
                "local_search_round": round_idx,
                "local_search_original_student_id": round_best["old_student_id"],
                "local_search_original_slot_label": round_best["old_slot_label"],
                "local_search_original_relative_hour": round_best["old_relative_hour"],
                "local_search_improvement": float(round_best["improvement"]),
            }
        )
        updated_record = dict(current_records[row_pos])
        updated_record.update(replacement_row)
        current_records[row_pos] = updated_record
        adopted_rows.append(replacement_row)

    audit = pd.DataFrame(audit_rows)
    if not audit.empty:
        audit = audit.sort_values(["improvement", "expected_spread_after_swap"], ascending=False).reset_index(drop=True)
        audit["rank"] = np.arange(1, len(audit) + 1)
    stats = {
        "enabled": True,
        "iterations_native": native_iterations,
        "iterations_python": python_iterations,
        "min_improvement": min_improvement,
        "max_rounds": max_rounds,
        "adopted_count": len(adopted_rows),
        "best_improvement": float(audit["improvement"].max()) if not audit.empty else 0.0,
        "native_used": native_used_any,
        "adopted": adopted_rows,
    }
    current = pd.DataFrame(current_records)
    return current.sort_values("push_order").reset_index(drop=True), audit, stats


def _plan_signature(plan: pd.DataFrame) -> tuple[tuple[int, str, float, str], ...]:
    if plan.empty:
        return tuple()
    ordered = plan.sort_values("push_order")
    return tuple(
        (int(row.push_order), str(row.student_id), float(row.relative_hour), str(row.slot_label))
        for row in ordered.itertuples(index=False)
    )


def _replace_plan_action(
    plan: pd.DataFrame,
    audit_row: pd.Series,
    pool: pd.DataFrame,
    initial_source: str,
) -> pd.DataFrame | None:
    student_id = str(audit_row["new_student_id"])
    if student_id not in pool.index:
        return None
    push_order = int(audit_row["replace_push_order"])
    variant = plan.copy().reset_index(drop=True)
    row_idx = variant.index[variant["push_order"].astype(int) == push_order]
    if len(row_idx) != 1:
        return None
    pool_row = pool.loc[student_id]
    replacement = _make_plan_row(
        push_order,
        student_id,
        float(audit_row["new_relative_hour"]),
        str(audit_row["new_slot_label"]),
        int(audit_row["new_day_window"]),
        pool_row,
        np.nan,
        float(audit_row["expected_spread_after_swap"]),
        initial_source,
    )
    replacement.update(
        {
            "validation_candidate_from": "local_swap_audit",
            "validation_original_student_id": str(audit_row["old_student_id"]),
            "validation_swap_improvement": float(audit_row["improvement"]),
        }
    )
    for key, value in replacement.items():
        variant.loc[row_idx[0], key] = value
    return variant.sort_values("push_order").reset_index(drop=True)


def _candidate_plan_variants(
    graph: nx.Graph,
    config: dict,
    greedy_plan: pd.DataFrame,
    local_plan: pd.DataFrame,
    local_search_audit: pd.DataFrame,
    initial_source: str,
) -> list[tuple[str, str, pd.DataFrame]]:
    pcfg = config.get("push", {})
    top_k = max(0, int(pcfg.get("plan_validation_top_k", DEFAULT_PLAN_VALIDATION_TOP_K)))
    pool = _candidate_pool(graph, config)
    variants: list[tuple[str, str, pd.DataFrame]] = []
    seen: set[tuple[tuple[int, str, float, str], ...]] = set()

    def add(plan_id: str, source: str, plan: pd.DataFrame) -> None:
        signature = _plan_signature(plan)
        if signature in seen:
            return
        seen.add(signature)
        tagged = plan.copy().reset_index(drop=True)
        tagged["plan_candidate_id"] = plan_id
        tagged["plan_candidate_source"] = source
        variants.append((plan_id, source, tagged))

    add("greedy", "greedy", greedy_plan)
    add("local_search", "local_search", local_plan)

    if not local_search_audit.empty and top_k > 0:
        for idx, audit_row in local_search_audit.sort_values("improvement", ascending=False).head(top_k).iterrows():
            variant = _replace_plan_action(greedy_plan, audit_row, pool, initial_source)
            if variant is not None:
                add(f"swap_{int(idx) + 1}", "local_swap_audit", variant)
    return variants


def _validate_candidate_plans(
    arrays: DiffusionArrays,
    variants: list[tuple[str, str, pd.DataFrame]],
    config: dict,
    progress_callback: ProgressCallback | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    pcfg = config.get("push", {})
    enabled = bool(pcfg.get("plan_validation_enabled", True))
    if not enabled or not variants:
        selected_plan = variants[0][2] if variants else pd.DataFrame()
        return selected_plan, pd.DataFrame(), {
            "enabled": enabled,
            "selected_plan_id": variants[0][0] if variants else "",
            "candidate_count": len(variants),
            "reason": "disabled" if not enabled else "no_candidates",
        }

    horizon = float(config.get("diffusion", {}).get("horizon_hours", DEFAULT_HORIZON_HOURS))
    start_clock = int(config.get("diffusion", {}).get("start_clock_hour", DEFAULT_START_CLOCK_HOUR))
    seed_base = int(config.get("project", {}).get("random_seed", 20260430)) + PLAN_VALIDATION_SEED_OFFSET
    seed_count = max(1, int(pcfg.get("plan_validation_seed_count", DEFAULT_PLAN_VALIDATION_SEED_COUNT)))
    iterations = max(
        1,
        int(
            pcfg.get(
                "plan_validation_iterations_per_seed",
                pcfg.get("final_iterations", DEFAULT_PLAN_VALIDATION_ITERATIONS),
            )
        ),
    )
    seeds = [int(seed_base + (idx + 1) * PLAN_VALIDATION_SEED_STRIDE) for idx in range(seed_count)]
    rows: list[dict[str, object]] = []
    native_flags: list[bool] = []

    for plan_idx, (plan_id, source, plan) in enumerate(variants, start=1):
        reached_all: list[float] = []
        sharers_all: list[float] = []
        share_events_all: list[float] = []
        exposure_events_all: list[float] = []
        events = _plan_events(plan, arrays)
        for seed_idx, check_seed in enumerate(seeds, start=1):
            result = simulate_diffusion(arrays, [], events, horizon, iterations, check_seed, start_clock)
            reached_all.extend(float(value) for value in np.asarray(result["final_reached_counts"], dtype=float))
            sharers_all.extend(float(value) for value in np.asarray(result["final_unique_sharer_counts"], dtype=float))
            share_events_all.extend(float(value) for value in np.asarray(result["final_share_event_counts"], dtype=float))
            exposure_events_all.extend(float(value) for value in np.asarray(result["final_exposure_event_counts"], dtype=float))
            native_flags.append(bool(result.get("native_used", False)))
            if progress_callback:
                total_steps = len(variants) * seed_count
                done = (plan_idx - 1) * seed_count + seed_idx
                progress_callback(done / max(1, total_steps), f"Q4 validation: {done}/{total_steps}")

        reached_summary = _array_summary(reached_all)
        sharer_summary = _array_summary(sharers_all)
        rows.append(
            {
                "plan_id": plan_id,
                "source": source,
                "student_ids": ",".join(str(row.student_id) for row in plan.sort_values("push_order").itertuples(index=False)),
                "slot_labels": ",".join(str(row.slot_label) for row in plan.sort_values("push_order").itertuples(index=False)),
                "iterations_per_seed": iterations,
                "seed_count": seed_count,
                "total_iterations": iterations * seed_count,
                "mean_final_reached": reached_summary["mean"],
                "std_final_reached": reached_summary["std"],
                "p05_final_reached": reached_summary["p05"],
                "p95_final_reached": reached_summary["p95"],
                "mean_final_unique_sharers": sharer_summary["mean"],
                "std_final_unique_sharers": sharer_summary["std"],
                "mean_final_share_events": _array_summary(share_events_all)["mean"],
                "mean_final_exposure_events": _array_summary(exposure_events_all)["mean"],
            }
        )

    validation = pd.DataFrame(rows)
    validation = validation.sort_values(
        ["mean_final_reached", "mean_final_unique_sharers", "std_final_reached"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    validation["rank"] = np.arange(1, len(validation) + 1)
    best_id = str(validation.iloc[0]["plan_id"])
    selected = next(plan for plan_id, _, plan in variants if plan_id == best_id).copy().reset_index(drop=True)
    selected["validation_selected"] = True
    selected["validation_plan_id"] = best_id
    stats = {
        "enabled": True,
        "candidate_count": len(variants),
        "iterations_per_seed": iterations,
        "seed_count": seed_count,
        "selected_plan_id": best_id,
        "selected_source": str(validation.iloc[0]["source"]),
        "selected_mean_final_reached": float(validation.iloc[0]["mean_final_reached"]),
        "selected_mean_final_unique_sharers": float(validation.iloc[0]["mean_final_unique_sharers"]),
        "native_used_all_runs": bool(native_flags and all(native_flags)),
    }
    return selected, validation, stats


def _native_reason_summary(used: bool, reason: str) -> str:
    if used or not reason:
        return ""
    if reason.startswith("native simulation missing event fields"):
        return "（native 输出缺少事件字段，已使用 Python fallback）"
    return f"（{reason}）"


def build_push_plan(
    graph: nx.Graph,
    arrays: DiffusionArrays,
    config: dict,
    progress_callback: ProgressCallback | None = None,
) -> tuple[pd.DataFrame, str, bool]:
    """Build a simulation-based greedy push plan under daily quota constraints."""

    pcfg = config.get("push", {})
    seed = int(config.get("project", {}).get("random_seed", 20260430))
    horizon = float(config.get("diffusion", {}).get("horizon_hours", DEFAULT_HORIZON_HOURS))
    start_clock = int(config.get("diffusion", {}).get("start_clock_hour", DEFAULT_START_CLOCK_HOUR))
    daily_quota = int(pcfg.get("daily_quota", DEFAULT_DAILY_QUOTA))
    days = int(pcfg.get("days", DEFAULT_PUSH_DAYS))
    min_marginal_gain = float(pcfg.get("min_marginal_gain", 0.0))
    push_candidates = legal_push_candidates(config, horizon)
    show_progress = bool(config.get("project", {}).get("progress", False))
    progress_chunks = int(pcfg.get("progress_chunks", DEFAULT_PROGRESS_CHUNKS))

    pool = _candidate_pool(graph, config)

    initial_source = "system_push"
    seed_users: list[int] = []
    quota_used = {day: 0 for day in range(1, days + 1)}
    selected_users: set[str] = set()
    selected_events: list[tuple[float, int]] = []
    rows: list[dict[str, object]] = []
    native_used_for_greedy = False

    total_quota = daily_quota * days
    for order in range(1, total_quota + 1):
        available_slots = [
            slot for slot in push_candidates if quota_used[int(slot["day_window"])] < daily_quota
        ]
        if not available_slots:
            break

        candidate_pairs = _greedy_candidate_pairs(pool, selected_users, available_slots)
        if not candidate_pairs:
            break

        greedy_iterations = int(pcfg.get("greedy_iterations_native", DEFAULT_GREEDY_NATIVE_ITERATIONS))
        python_iterations = int(
            pcfg.get("greedy_iterations_python", max(DEFAULT_GREEDY_MIN_PYTHON_ITERATIONS, greedy_iterations // 3))
        )
        eval_seed = seed + order * PUSH_ORDER_SEED_STRIDE

        def order_progress(fraction: float, detail: str, order: int = order) -> None:
            if progress_callback:
                estimated_rounds = max(1, int(pcfg.get("progress_greedy_rounds", DEFAULT_PROGRESS_GREEDY_ROUNDS)))
                progress_callback(min(GREEDY_PROGRESS_CAP, (order - 1 + fraction) / estimated_rounds), detail)

        base_expected, gains, expected_after_values, native_used = _evaluate_single_round_candidates(
            arrays,
            seed_users,
            selected_events,
            candidate_pairs,
            horizon,
            greedy_iterations,
            python_iterations,
            eval_seed,
            start_clock,
            show_progress,
            f"Q4 greedy {order}/{total_quota}",
            progress_chunks,
            progress_callback=order_progress,
        )
        native_used_for_greedy = native_used_for_greedy or native_used

        best_idx = int(np.argmax(gains))
        marginal_gain = float(gains[best_idx])
        expected_after_select = float(expected_after_values[best_idx])
        if marginal_gain <= min_marginal_gain:
            break

        student_id, hour, label, day_window = candidate_pairs[best_idx]
        row = pool.loc[student_id]
        selected_users.add(student_id)
        quota_used[day_window] += 1
        selected_events.append((hour, arrays.index[student_id]))
        plan_row = _make_plan_row(
            order,
            student_id,
            hour,
            label,
            day_window,
            row,
            base_expected,
            expected_after_select,
            initial_source,
        )
        plan_row["marginal_gain"] = marginal_gain
        rows.append(plan_row)

    return pd.DataFrame(rows), initial_source, native_used_for_greedy


def _plot_push_timeline(timeline: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)
    ax.plot(timeline["hour"], timeline["mean_reached"], color="#3f6f9f", linewidth=2, label="Reached users")
    ax.plot(
        timeline["hour"],
        timeline["mean_unique_sharers"],
        color="#9a6b37",
        linewidth=2,
        label="Unique reposted users",
    )
    if "mean_share_events" in timeline.columns:
        ax.plot(
            timeline["hour"],
            timeline["mean_share_events"],
            color="#257a59",
            linewidth=2,
            linestyle="--",
            label="Repost events",
        )
    ax.set_xlabel("Hours since post")
    ax.set_ylabel("Expected users")
    ax.set_title("Culture Topic Push Strategy Simulation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "q4_push_simulation_timeline.png", dpi=PLOT_DPI)
    plt.close(fig)


def run_q4(
    graph: nx.Graph,
    output_dir: Path,
    config: dict,
    progress: ProgressBar | None = None,
    progress_start: int = 0,
    progress_end: int = 100,
) -> dict[str, object]:
    """Optimize and simulate a 48-hour culture-topic push plan."""

    output_dir.mkdir(parents=True, exist_ok=True)
    pcfg = config.get("push", {})
    dcfg = config.get("diffusion", {})
    horizon = float(dcfg.get("horizon_hours", DEFAULT_HORIZON_HOURS))
    start_clock = int(dcfg.get("start_clock_hour", DEFAULT_START_CLOCK_HOUR))
    iterations = int(pcfg.get("final_iterations", DEFAULT_FINAL_ITERATIONS))
    seed = int(config.get("project", {}).get("random_seed", 20260430)) + Q4_FINAL_SEED_OFFSET
    show_progress = bool(config.get("project", {}).get("progress", False))

    def q4_progress(fraction: float, detail: str) -> None:
        if progress is None:
            return
        span = max(1, progress_end - progress_start)
        progress.update(progress_start + int(span * min(1.0, max(0.0, fraction))), detail)

    def phase(start: float, end: float) -> ProgressCallback:
        def callback(fraction: float, detail: str) -> None:
            q4_progress(start + (end - start) * min(1.0, max(0.0, fraction)), detail)

        return callback

    arrays = prepare_diffusion_arrays(graph, "culture")
    greedy_plan, initial_source, native_greedy = build_push_plan(
        graph,
        arrays,
        config,
        progress_callback=phase(0.0, PROGRESS_GREEDY_END) if show_progress else None,
    )
    q4_progress(PROGRESS_GREEDY_END, "Q4 greedy")
    plan, local_search_audit, local_search = _local_replacement_search(
        graph,
        arrays,
        greedy_plan,
        config,
        initial_source,
        progress_callback=phase(PROGRESS_GREEDY_END, PROGRESS_LOCAL_SEARCH_END) if show_progress else None,
    )
    q4_progress(PROGRESS_LOCAL_SEARCH_END, "Q4 local search")
    variants = _candidate_plan_variants(graph, config, greedy_plan, plan, local_search_audit, initial_source)
    plan, plan_validation, validation_stats = _validate_candidate_plans(
        arrays,
        variants,
        config,
        progress_callback=phase(PROGRESS_LOCAL_SEARCH_END, PROGRESS_PLAN_VALIDATION_END) if show_progress else None,
    )
    q4_progress(PROGRESS_PLAN_VALIDATION_END, "Q4 plan validation")
    push_events = _plan_events(plan, arrays)
    result = simulate_diffusion(arrays, [], push_events, horizon, iterations, seed, start_clock)
    q4_progress(PROGRESS_FINAL_SIM_END, "Q4 final simulation")

    timeline = pd.DataFrame(
        {
            "hour": result["hour"],
            "mean_reached": result["mean_reached_by_hour"],
            "mean_unique_sharers": result["mean_unique_sharers_by_hour"],
            "mean_share_events": result["mean_share_events_by_hour"],
            "mean_exposure_events": result["mean_exposure_events_by_hour"],
        }
    )
    stats = _stats_from_result(result)
    stability_iterations = int(
        pcfg.get("stability_iterations_per_seed", max(DEFAULT_STABILITY_MIN_ITERATIONS, iterations // 3))
    )
    stability_seed_count = int(pcfg.get("stability_seed_count", DEFAULT_STABILITY_SEED_COUNT))
    stability = _stability_check(
        arrays,
        push_events,
        horizon,
        stability_iterations,
        stability_seed_count,
        seed + Q4_STABILITY_SEED_OFFSET,
        start_clock,
        show_progress=show_progress,
        progress_callback=phase(PROGRESS_FINAL_SIM_END, PROGRESS_STABILITY_END) if show_progress else None,
    )
    q4_progress(PROGRESS_STABILITY_END, "Q4 stability")
    min_marginal_gain = float(pcfg.get("min_marginal_gain", 0.0))
    marginal_check = _marginal_gain_check(plan, min_marginal_gain)
    greedy_iterations = int(pcfg.get("greedy_iterations_native", DEFAULT_GREEDY_NATIVE_ITERATIONS))
    stats.update(
        {
            "topic": "culture",
            "initial_source": initial_source,
            "push_count": int(len(plan)),
            "iterations": iterations,
            "horizon_hours": horizon,
            "expected_final_reached": stats["mean_final_reached"],
            "estimated_final_reached": stats["mean_final_reached"],
            "expected_reposted_users": stats["mean_final_unique_sharers"],
            "native_greedy_used": bool(native_greedy),
            "daily_quota": int(pcfg.get("daily_quota", DEFAULT_DAILY_QUOTA)),
            "days": int(pcfg.get("days", DEFAULT_PUSH_DAYS)),
            "min_marginal_gain": min_marginal_gain,
            "greedy_iterations_native": greedy_iterations,
            "greedy_iterations_python": int(
                pcfg.get("greedy_iterations_python", max(DEFAULT_GREEDY_MIN_PYTHON_ITERATIONS, greedy_iterations // 3))
            ),
            "stability_check": stability,
            "marginal_gain_check": marginal_check,
            "local_search": local_search,
            "plan_validation": validation_stats,
        }
    )

    plan.to_csv(output_dir / "q4_push_plan.csv", index=False, encoding="utf-8-sig")
    greedy_plan.to_csv(output_dir / "q4_push_plan_greedy.csv", index=False, encoding="utf-8-sig")
    if not local_search_audit.empty:
        local_search_audit.to_csv(output_dir / "q4_local_search_candidates.csv", index=False, encoding="utf-8-sig")
    if not plan_validation.empty:
        plan_validation.to_csv(output_dir / "q4_plan_validation.csv", index=False, encoding="utf-8-sig")
    timeline.to_csv(output_dir / "q4_push_simulation_timeline.csv", index=False, encoding="utf-8-sig")
    (output_dir / "q4_spread_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_push_timeline(timeline, output_dir)
    q4_progress(PROGRESS_OUTPUTS, "Q4 outputs")

    daily_quota = int(pcfg.get("daily_quota", DEFAULT_DAILY_QUOTA))
    days = int(pcfg.get("days", DEFAULT_PUSH_DAYS))
    day_counts = plan.groupby("day_window").size().to_dict() if not plan.empty else {}
    quota_text = "；".join(f"第 {day} 天最多 {daily_quota} 次" for day in range(1, days + 1))
    usage_text = "；".join(f"第 {day} 天实际 {int(day_counts.get(day, 0))} 次" for day in range(1, days + 1))
    final_native_text = "是" if stats["native_used"] else "否"
    final_native_reason = _native_reason_summary(bool(stats["native_used"]), str(stats["native_reason"]))
    stability_native_text = "是" if stability["native_used_all_runs"] else "否"
    stability_native_reason = _native_reason_summary(
        bool(stability["native_used_all_runs"]),
        str(stability["native_reason"]),
    )
    marginal_text = (
        f"最小边际收益 {marginal_check['min_selected_marginal_gain']:.2f}，"
        f"{marginal_check['selected_above_threshold_count']}/{marginal_check['selected_count']} 个选择高于阈值"
    )
    local_search_text = (
        f"启用；迭代次数 {local_search.get('iterations_native', 0)}；"
        f"采纳替换 {local_search.get('adopted_count', 0)} 次；"
        f"最佳提升 {float(local_search.get('best_improvement', 0.0)):.2f}"
        if local_search.get("enabled")
        else "未启用"
    )
    validation_text = (
        f"启用；候选方案 {validation_stats.get('candidate_count', 0)} 个；"
        f"{validation_stats.get('seed_count', 0)} 个 seed × "
        f"{validation_stats.get('iterations_per_seed', 0)} 次；"
        f"最终选择 {validation_stats.get('selected_plan_id', '')}"
        if validation_stats.get("enabled")
        else "未启用"
    )

    summary = f"""# Q4 文化类话题推送优化

- 初始来源: {initial_source}；不额外假设文化关键用户自动发帖扩散
- 实际推送人数: {len(plan)}
- 每天 quota: {quota_text}；{usage_text}
- 贪心停止阈值: marginal_gain <= {min_marginal_gain:.2f} 时停止
- 推送时间窗口: [0, {horizon:g}) 小时，候选时刻仅来自配置 `push_time_candidates`
- 48 小时预计触达人数 reached_users: {stats['expected_final_reached']:.2f}
- 48 小时预计转发用户数 reposted_users: {stats['expected_reposted_users']:.2f}
- 触达人数 5%-95% 区间: {stats['p05_final_reached']:.0f} - {stats['p95_final_reached']:.0f}
- 贪心边际评估使用 C++ native simulation: {"是" if native_greedy else "否"}
- 最终 Monte Carlo 使用 C++ native simulation: {final_native_text}{final_native_reason}
- 贪心后局部替换校验: {local_search_text}
- 候选方案统一复评: {validation_text}
- 稳定性验证: {stability['seed_count']} 个 seed × {stability['iterations_per_seed']} 次模拟，final reached_users mean={stability['final_reached_mean']:.2f}, std={stability['final_reached_std']:.2f}, p05={stability['final_reached_p05']:.0f}, p95={stability['final_reached_p95']:.0f}；使用 C++ native simulation: {stability_native_text}{stability_native_reason}
- 边际收益检查: {marginal_text}

## 推送计划

{_markdown_table(plan, ['push_order', 'slot_label', 'relative_hour', 'student_id', 'active_period', 'culture_participation', 'interaction', 'degree', 'marginal_gain', 'expected_spread_after_select'])}

策略约束：候选动作仍为“活跃用户 × 合法推送时刻”；推送时刻必须来自配置 `push_time_candidates` 且严格小于 48 小时；第 1 天 [0,24) 和第 2 天 [24,48) 各最多 {daily_quota} 次推送；同一用户 48 小时内最多主动推送一次。被推送用户在推送时刻立刻看到；好友只能在自己的下一次活跃时段看到；文化类话题使用 `culture_participation` 作为主题参与度。
"""
    (output_dir / "q4_summary.md").write_text(summary, encoding="utf-8")

    return {
        "plan": plan,
        "greedy_plan": greedy_plan,
        "local_search_audit": local_search_audit,
        "plan_validation": plan_validation,
        "timeline": timeline,
        "stats": stats,
        "summary": summary,
    }
