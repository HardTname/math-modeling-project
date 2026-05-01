"""Question 3: information diffusion for a technology topic."""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from campus_social.feature_engineering import build_user_feature_frame, minmax
from campus_social.graph_build import graph_to_csr, sorted_nodes
from campus_social.native_loader import load_native


_DIFFUSION_EVENT_RESULT_FIELDS = {
    "mean_reached_by_hour",
    "mean_unique_sharers_by_hour",
    "mean_share_events_by_hour",
    "mean_exposure_events_by_hour",
    "final_reached_counts",
    "final_unique_sharer_counts",
    "final_share_event_counts",
    "final_exposure_event_counts",
}
_NATIVE_DIFFUSION_FALLBACK_REASON: str | None = None


def p_share(participation: float, interaction: float, delta_t: float) -> float:
    """Forwarding probability from the formula in the problem statement."""

    z = -3.5 + 3.0 * float(participation) / 10.0 + 2.0 * float(interaction) / 25.0 - 0.08 * float(delta_t)
    return float(1.0 / (1.0 + np.exp(-z)))


def active_slot_hour(active_period: object) -> int:
    """Map active period text to the hour used in the diffusion model."""

    text = str(active_period)
    if "上午" in text:
        return 10
    if "下午" in text:
        return 15
    if "晚上" in text:
        return 20
    return 0


def next_seen_time(current_time: float, slot_hour: int, start_clock_hour: int = 12) -> float:
    """Return the next relative time when a user with this active slot sees a post."""

    if slot_hour == 0:
        return float(current_time)
    absolute = start_clock_hour + current_time
    day = np.floor(absolute / 24.0)
    candidate = day * 24.0 + slot_hour
    if candidate < absolute - 1e-9:
        candidate += 24.0
    return float(candidate - start_clock_hour)


@dataclass(frozen=True)
class DiffusionArrays:
    nodes: list[str]
    index: dict[str, int]
    indptr: np.ndarray
    indices: np.ndarray
    participation: np.ndarray
    interaction: np.ndarray
    active_slot: np.ndarray


def prepare_diffusion_arrays(graph: nx.Graph, topic: str) -> DiffusionArrays:
    """Prepare CSR graph arrays and per-node diffusion parameters."""

    nodes, index, indptr, indices = graph_to_csr(graph, sorted_nodes(graph))
    participation_col = "tech_participation" if topic == "tech" else "culture_participation"
    participation = np.asarray([float(graph.nodes[n].get(participation_col, 0.0)) for n in nodes], dtype=float)
    interaction = np.asarray([float(graph.nodes[n].get("interaction", 0.0)) for n in nodes], dtype=float)
    active_slot = np.asarray([active_slot_hour(graph.nodes[n].get("active_period", "全天")) for n in nodes], dtype=np.int32)
    return DiffusionArrays(nodes, index, indptr, indices, participation, interaction, active_slot)


def _neighbors(indptr: np.ndarray, indices: np.ndarray, user_idx: int) -> np.ndarray:
    return indices[indptr[user_idx] : indptr[user_idx + 1]]


def _event_counts_by_hour(event_times: list[float], hours: np.ndarray) -> np.ndarray:
    if not event_times:
        return np.zeros(len(hours), dtype=float)
    sorted_times = np.sort(np.asarray(event_times, dtype=float))
    return np.searchsorted(sorted_times, hours.astype(float) + 1e-9, side="right").astype(float)


def _simulate_one(
    arrays: DiffusionArrays,
    seed_users: list[int],
    push_events: list[tuple[float, int]],
    horizon_hours: float,
    rng: np.random.Generator,
    start_clock_hour: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
    n = len(arrays.nodes)
    reached = np.zeros(n, dtype=bool)
    unique_sharer = np.zeros(n, dtype=bool)
    first_seen = np.full(n, np.inf, dtype=float)
    first_share_time = np.full(n, np.inf, dtype=float)
    exposure_event_times: list[float] = []
    share_event_times: list[float] = []
    event_heap: list[tuple[float, int, int]] = []
    queued_exposures: set[tuple[int, float]] = set()
    source_users: set[int] = set()
    counter = 0

    def enqueue(time: float, user: int) -> None:
        nonlocal counter
        if 0 <= user < n and 0.0 <= time < horizon_hours:
            key = (int(user), round(float(time), 9))
            if key in queued_exposures:
                return
            queued_exposures.add(key)
            heapq.heappush(event_heap, (float(time), counter, int(user)))
            counter += 1

    def record_exposure(user: int, time: float) -> None:
        exposure_event_times.append(float(time))
        if not reached[user]:
            reached[user] = True
            first_seen[user] = float(time)
        else:
            first_seen[user] = min(first_seen[user], float(time))

    def record_share_event(user: int, time: float) -> None:
        share_event_times.append(float(time))
        if not unique_sharer[user]:
            unique_sharer[user] = True
            first_share_time[user] = float(time)
        else:
            first_share_time[user] = min(first_share_time[user], float(time))
        spread_from(user, time)

    def spread_from(user: int, time: float) -> None:
        for neighbor in _neighbors(arrays.indptr, arrays.indices, user):
            seen_time = next_seen_time(time, int(arrays.active_slot[neighbor]), start_clock_hour)
            enqueue(seen_time, int(neighbor))

    for user in seed_users:
        if 0 <= user < n:
            source_users.add(int(user))
            key = (int(user), 0.0)
            if key in queued_exposures:
                continue
            queued_exposures.add(key)
            record_exposure(int(user), 0.0)
            spread_from(int(user), 0.0)

    for time, user in push_events:
        enqueue(float(time), int(user))

    while event_heap:
        time, _, user = heapq.heappop(event_heap)
        if time >= horizon_hours:
            continue
        record_exposure(user, time)
        if user in source_users:
            continue
        prob = p_share(arrays.participation[user], arrays.interaction[user], time)
        if rng.random() < prob:
            record_share_event(user, time)

    hours = np.arange(0, int(horizon_hours) + 1)
    reached_by_hour = np.asarray([(first_seen <= h + 1e-9).sum() for h in hours], dtype=float)
    unique_sharers_by_hour = np.asarray([(first_share_time <= h + 1e-9).sum() for h in hours], dtype=float)
    share_events_by_hour = _event_counts_by_hour(share_event_times, hours)
    exposure_events_by_hour = _event_counts_by_hour(exposure_event_times, hours)
    return (
        reached_by_hour,
        unique_sharers_by_hour,
        share_events_by_hour,
        exposure_events_by_hour,
        int(reached.sum()),
        int(unique_sharer.sum()),
        int(len(share_event_times)),
        int(len(exposure_event_times)),
    )


def _add_legacy_diffusion_aliases(result: dict[str, object]) -> dict[str, object]:
    if "mean_unique_sharers_by_hour" in result:
        result.setdefault("mean_sharers_by_hour", result["mean_unique_sharers_by_hour"])
    if "final_unique_sharer_counts" in result:
        result.setdefault("final_sharer_counts", result["final_unique_sharer_counts"])
    return result


def _missing_event_fields(result: dict[str, object]) -> list[str]:
    return sorted(field for field in _DIFFUSION_EVENT_RESULT_FIELDS if field not in result)


def _validate_diffusion_result(result: dict[str, object], node_count: int) -> None:
    def series(name: str) -> np.ndarray:
        return np.asarray(result.get(name, []), dtype=float)

    monotonic_fields = [
        "mean_reached_by_hour",
        "mean_unique_sharers_by_hour",
        "mean_share_events_by_hour",
        "mean_exposure_events_by_hour",
    ]
    for field in monotonic_fields:
        values = series(field)
        if len(values) and np.any(np.diff(values) < -1e-9):
            raise ValueError(f"{field} must be non-decreasing")

    mean_reached = series("mean_reached_by_hour")
    mean_unique_sharers = series("mean_unique_sharers_by_hour")
    if len(mean_reached) == len(mean_unique_sharers) and np.any(mean_unique_sharers - mean_reached > 1e-9):
        raise ValueError("mean_unique_sharers_by_hour must not exceed mean_reached_by_hour")

    final_reached = series("final_reached_counts")
    final_unique_sharers = series("final_unique_sharer_counts")
    final_share_events = series("final_share_event_counts")
    final_exposure_events = series("final_exposure_event_counts")
    if len(final_reached) and np.any(final_reached - float(node_count) > 1e-9):
        raise ValueError("final_unique_reached must not exceed graph.number_of_nodes()")
    if len(final_reached) == len(final_unique_sharers) and np.any(final_unique_sharers - final_reached > 1e-9):
        raise ValueError("final_unique_sharers must not exceed final_unique_reached")
    if len(final_share_events) == len(final_exposure_events) and np.any(final_share_events - final_exposure_events > 1e-9):
        raise ValueError("final_share_events must not exceed final_exposure_events")


def simulate_diffusion_py(
    arrays: DiffusionArrays,
    seed_users: list[int],
    push_events: list[tuple[float, int]] | None = None,
    horizon_hours: float = 48,
    iterations: int = 300,
    seed: int = 20260430,
    start_clock_hour: int = 12,
) -> dict[str, object]:
    """Pure Python Monte Carlo diffusion simulation."""

    push_events = push_events or []
    hours = np.arange(0, int(horizon_hours) + 1)
    mean_reached = np.zeros(len(hours), dtype=float)
    mean_unique_sharers = np.zeros(len(hours), dtype=float)
    mean_share_events = np.zeros(len(hours), dtype=float)
    mean_exposure_events = np.zeros(len(hours), dtype=float)
    final_reached: list[int] = []
    final_unique_sharers: list[int] = []
    final_share_events: list[int] = []
    final_exposure_events: list[int] = []

    for i in range(int(iterations)):
        rng = np.random.default_rng(seed + i * 7919)
        (
            reached_t,
            unique_sharer_t,
            share_event_t,
            exposure_event_t,
            reached_final,
            unique_sharer_final,
            share_event_final,
            exposure_event_final,
        ) = _simulate_one(
            arrays, seed_users, push_events, horizon_hours, rng, start_clock_hour
        )
        mean_reached += reached_t
        mean_unique_sharers += unique_sharer_t
        mean_share_events += share_event_t
        mean_exposure_events += exposure_event_t
        final_reached.append(reached_final)
        final_unique_sharers.append(unique_sharer_final)
        final_share_events.append(share_event_final)
        final_exposure_events.append(exposure_event_final)

    mean_reached /= max(iterations, 1)
    mean_unique_sharers /= max(iterations, 1)
    mean_share_events /= max(iterations, 1)
    mean_exposure_events /= max(iterations, 1)
    result = {
        "hour": hours.tolist(),
        "mean_reached_by_hour": mean_reached.tolist(),
        "mean_unique_sharers_by_hour": mean_unique_sharers.tolist(),
        "mean_share_events_by_hour": mean_share_events.tolist(),
        "mean_exposure_events_by_hour": mean_exposure_events.tolist(),
        "final_reached_counts": final_reached,
        "final_unique_sharer_counts": final_unique_sharers,
        "final_share_event_counts": final_share_events,
        "final_exposure_event_counts": final_exposure_events,
        "native_used": False,
    }
    _add_legacy_diffusion_aliases(result)
    _validate_diffusion_result(result, len(arrays.nodes))
    return result


def simulate_diffusion(
    arrays: DiffusionArrays,
    seed_users: list[int],
    push_events: list[tuple[float, int]] | None = None,
    horizon_hours: float = 48,
    iterations: int = 300,
    seed: int = 20260430,
    start_clock_hour: int = 12,
) -> dict[str, object]:
    """Use C++ simulation when available; otherwise run Python fallback."""

    global _NATIVE_DIFFUSION_FALLBACK_REASON
    push_events = push_events or []
    backend = load_native()
    if backend.available and _NATIVE_DIFFUSION_FALLBACK_REASON is None:
        try:
            push_times = np.ascontiguousarray([float(t) for t, _ in push_events], dtype=np.float64)
            push_users = np.ascontiguousarray([int(u) for _, u in push_events], dtype=np.int32)
            result = backend.module.simulate_diffusion(
                np.ascontiguousarray(arrays.indptr, dtype=np.int32),
                np.ascontiguousarray(arrays.indices, dtype=np.int32),
                np.ascontiguousarray(arrays.participation, dtype=np.float64),
                np.ascontiguousarray(arrays.interaction, dtype=np.float64),
                np.ascontiguousarray(arrays.active_slot, dtype=np.int32),
                np.ascontiguousarray([int(u) for u in seed_users], dtype=np.int32),
                push_times,
                push_users,
                float(horizon_hours),
                int(iterations),
                int(seed),
                int(start_clock_hour),
            )
            result = dict(result)
            result["hour"] = list(range(0, int(horizon_hours) + 1))
            result["native_used"] = True
            missing_fields = _missing_event_fields(result)
            if missing_fields:
                _NATIVE_DIFFUSION_FALLBACK_REASON = "native simulation missing event fields: " + ", ".join(missing_fields)
            else:
                _add_legacy_diffusion_aliases(result)
                _validate_diffusion_result(result, len(arrays.nodes))
                return result
        except Exception as exc:
            _NATIVE_DIFFUSION_FALLBACK_REASON = f"native simulation failed: {exc}"

    if backend.available:
        result = simulate_diffusion_py(arrays, seed_users, push_events, horizon_hours, iterations, seed, start_clock_hour)
        result["native_reason"] = _NATIVE_DIFFUSION_FALLBACK_REASON or ""
        return result

    result = simulate_diffusion_py(arrays, seed_users, push_events, horizon_hours, iterations, seed, start_clock_hour)
    result["native_reason"] = backend.reason
    return result


def rank_key_users(graph: nx.Graph, topic: str, top_n: int = 20) -> pd.DataFrame:
    """Rank key users for a topic using centrality and topic affinity."""

    df = build_user_feature_frame(graph, None)
    if df.empty:
        return df
    degree_cent = nx.degree_centrality(graph)
    betweenness = nx.betweenness_centrality(graph, normalized=True, seed=20260430)
    df["degree_centrality"] = df["student_id"].map(degree_cent).fillna(0.0)
    df["betweenness"] = df["student_id"].map(betweenness).fillna(0.0)
    topic_col = "tech_participation" if topic == "tech" else "culture_participation"
    df["topic_participation"] = df[topic_col]
    df["key_score"] = (
        minmax(df["degree_centrality"]) * 0.30
        + minmax(df["betweenness"]) * 0.20
        + minmax(df["core_number"]) * 0.15
        + minmax(df["topic_participation"]) * 0.20
        + minmax(df["interaction"]) * 0.10
        + minmax(df["activity_score"]) * 0.05
    )
    ranked = df.sort_values(["key_score", "degree", "topic_participation"], ascending=False).head(top_n).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    return ranked


def _stats_from_result(result: dict[str, object]) -> dict[str, object]:
    final_reached = np.asarray(result["final_reached_counts"], dtype=float)
    final_unique_sharers = np.asarray(
        result.get("final_unique_sharer_counts", result.get("final_sharer_counts", [])), dtype=float
    )
    final_share_events = np.asarray(result.get("final_share_event_counts", []), dtype=float)
    final_exposure_events = np.asarray(result.get("final_exposure_event_counts", []), dtype=float)

    def mean(values: np.ndarray) -> float:
        return float(values.mean()) if len(values) else 0.0

    def std(values: np.ndarray) -> float:
        return float(values.std(ddof=0)) if len(values) else 0.0

    def quantile(values: np.ndarray, q: float) -> float:
        return float(np.quantile(values, q)) if len(values) else 0.0

    return {
        "mean_final_reached": mean(final_reached),
        "std_final_reached": std(final_reached),
        "p05_final_reached": quantile(final_reached, 0.05),
        "p50_final_reached": quantile(final_reached, 0.50),
        "p95_final_reached": quantile(final_reached, 0.95),
        "mean_final_unique_sharers": mean(final_unique_sharers),
        "std_final_unique_sharers": std(final_unique_sharers),
        "p05_final_unique_sharers": quantile(final_unique_sharers, 0.05),
        "p50_final_unique_sharers": quantile(final_unique_sharers, 0.50),
        "p95_final_unique_sharers": quantile(final_unique_sharers, 0.95),
        "mean_final_share_events": mean(final_share_events),
        "std_final_share_events": std(final_share_events),
        "p05_final_share_events": quantile(final_share_events, 0.05),
        "p50_final_share_events": quantile(final_share_events, 0.50),
        "p95_final_share_events": quantile(final_share_events, 0.95),
        "mean_final_exposure_events": mean(final_exposure_events),
        "std_final_exposure_events": std(final_exposure_events),
        "mean_final_sharers": mean(final_unique_sharers),
        "native_used": bool(result.get("native_used", False)),
        "native_reason": str(result.get("native_reason", "")),
    }


def _plot_timeline(timeline: pd.DataFrame, output_dir: Path, filename: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(timeline["hour"], timeline["mean_reached"], label="Reached users", color="#257a59", linewidth=2)
    ax.plot(
        timeline["hour"],
        timeline["mean_unique_sharers"],
        label="Unique sharers",
        color="#8a5a44",
        linewidth=2,
    )
    if "mean_share_events" in timeline.columns:
        ax.plot(
            timeline["hour"],
            timeline["mean_share_events"],
            label="Share events",
            color="#3f6f9f",
            linewidth=2,
            linestyle="--",
        )
    ax.set_xlabel("Hours since post")
    ax.set_ylabel("Expected users")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=180)
    plt.close(fig)


def _candidate_diffusion_validation(
    ranked: pd.DataFrame,
    arrays: DiffusionArrays,
    horizon_hours: float,
    iterations: int,
    seed: int,
    start_clock_hour: int,
    primary_user: str,
    primary_result: dict[str, object] | None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, row in ranked.head(20).iterrows():
        student_id = str(row["student_id"])
        if student_id not in arrays.index:
            continue
        rank = int(row["rank"])
        if student_id == primary_user and primary_result is not None:
            result = primary_result
        else:
            result = simulate_diffusion(
                arrays,
                [arrays.index[student_id]],
                [],
                horizon_hours,
                iterations,
                seed + rank * 104729,
                start_clock_hour,
            )
        stats = _stats_from_result(result)
        rows.append(
            {
                "rank": rank,
                "student_id": student_id,
                "key_score": float(row["key_score"]),
                "degree": int(row["degree"]),
                "topic_participation": float(row["topic_participation"]),
                "interaction": float(row["interaction"]),
                "mean_final_reached": stats["mean_final_reached"],
                "mean_final_unique_sharers": stats["mean_final_unique_sharers"],
                "mean_final_share_events": stats["mean_final_share_events"],
                "p05_final_reached": stats["p05_final_reached"],
                "p95_final_reached": stats["p95_final_reached"],
            }
        )
    return pd.DataFrame(rows)


def run_q3(graph: nx.Graph, output_dir: Path, config: dict) -> dict[str, object]:
    """Run key-user selection and 48-hour technology-topic diffusion."""

    output_dir.mkdir(parents=True, exist_ok=True)
    qcfg = config.get("diffusion", {})
    topic = qcfg.get("topic", "tech")
    horizon = float(qcfg.get("horizon_hours", 48))
    iterations = int(qcfg.get("monte_carlo_iterations", 400))
    seed = int(config.get("project", {}).get("random_seed", 20260430))
    start_clock = int(qcfg.get("start_clock_hour", 12))

    ranked = rank_key_users(graph, topic, int(qcfg.get("key_user_top_n", 20)))
    key_user = str(ranked.iloc[0]["student_id"])
    arrays = prepare_diffusion_arrays(graph, topic)
    result = simulate_diffusion(arrays, [arrays.index[key_user]], [], horizon, iterations, seed, start_clock)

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
    stats.update({"topic": topic, "key_user": key_user, "iterations": iterations, "horizon_hours": horizon})
    candidate_iterations = int(qcfg.get("candidate_validation_iterations", iterations))
    primary_candidate_result = result if candidate_iterations == iterations else None
    candidate_diffusion = _candidate_diffusion_validation(
        ranked,
        arrays,
        horizon,
        candidate_iterations,
        seed + 7000,
        start_clock,
        key_user,
        primary_candidate_result,
    )

    ranked.to_csv(output_dir / "q3_key_users_ranked.csv", index=False, encoding="utf-8-sig")
    candidate_diffusion.to_csv(output_dir / "q3_candidate_diffusion.csv", index=False, encoding="utf-8-sig")
    timeline.to_csv(output_dir / "q3_spread_timeline.csv", index=False, encoding="utf-8-sig")
    (output_dir / "q3_spread_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_timeline(timeline, output_dir, "q3_spread_timeline.png", "Technology Topic Diffusion")

    top_user = ranked.iloc[0]
    native_text = (
        "C++ Monte Carlo 已启用"
        if stats["native_used"]
        else "使用 Python fallback" + (f" ({stats['native_reason']})" if stats["native_reason"] else "")
    )
    summary = f"""# Q3 科技类话题信息传播
- 关键用户: {key_user}
- 关键用户得分: {float(top_user['key_score']):.4f}
- 关键用户度数: {int(top_user['degree'])}
- 科技类话题参与度: {float(top_user['tech_participation']):.2f}
- 平均互动频率: {float(top_user['interaction']):.2f} 次/周
- 48 小时平均唯一触达人数: {stats['mean_final_reached']:.2f}
- 48 小时平均唯一转发用户数: {stats['mean_final_unique_sharers']:.2f}
- 48 小时平均转发事件次数: {stats['mean_final_share_events']:.2f}
- 48 小时平均看到事件次数: {stats['mean_final_exposure_events']:.2f}
- 触达人数 5%-95% 区间: {stats['p05_final_reached']:.0f} - {stats['p95_final_reached']:.0f}
- 转发事件次数 5%-95% 区间: {stats['p05_final_share_events']:.0f} - {stats['p95_final_share_events']:.0f}
- Native 状态: {native_text}

传播规则按题面概率公式实现：A_u 使用用户对应话题参与度，F_u 使用用户自身平均互动频率，Delta t_u 使用当前看到时间距离原帖发布时间的小时数。初始发布者只作为原帖来源启动传播，不计入唯一转发用户数或转发事件次数。同一用户可多次看到帖子；每次看到均按题面公式独立判定是否发生转发事件。统计时同时区分唯一触达用户数、唯一转发用户数和转发事件次数。

Top 20 候选用户扩散验证已输出到 `q3_candidate_diffusion.csv`。最终关键用户仍按原综合评分选取，同时可用该文件检查 S6 等候选人的模拟传播效果是否排在前列。
"""
    (output_dir / "q3_summary.md").write_text(summary, encoding="utf-8")

    return {
        "ranked": ranked,
        "candidate_diffusion": candidate_diffusion,
        "timeline": timeline,
        "stats": stats,
        "arrays": arrays,
        "summary": summary,
    }
