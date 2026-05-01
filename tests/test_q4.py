import numpy as np
import pandas as pd

from campus_social.graph_build import build_social_graph
from campus_social.q3_diffusion import prepare_diffusion_arrays, simulate_diffusion_py
from campus_social.q4_push_opt import build_push_plan, legal_push_candidates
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


def _small_graph():
    users = []
    behavior = []
    periods = ["\u5168\u5929", "\u4e0b\u5348", "\u665a\u4e0a", "\u4e0a\u5348", "\u5168\u5929", "\u4e0b\u5348"]
    for i in range(1, 7):
        users.append(
            {
                COL_ID: f"S{i}",
                COL_GRADE: "\u5927\u4e00",
                COL_MAJOR_CAT: "\u6587\u79d1" if i % 2 else "\u5de5\u79d1",
                COL_MAJOR: "\u6cd5\u5b66" if i % 2 else "\u8ba1\u7b97\u673a\u79d1\u5b66",
                COL_CLUBS: "\u8bdd\u5267\u793e" if i % 2 else "\u7f16\u7a0b\u534f\u4f1a",
                COL_CLASS: f"C{i % 2}",
            }
        )
        behavior.append(
            {
                COL_ID: f"S{i}",
                COL_POSTS: 5 + i,
                COL_INTERACTION: 8 + i,
                COL_ACTIVITY_COUNT: i % 3,
                COL_TECH: 20 if i == 2 else 1,
                COL_CULTURE: 20 if i == 3 else 2,
                COL_ACTIVE_PERIOD: periods[i - 1],
            }
        )
    friends = pd.DataFrame(
        [
            {COL_U1: "S1", COL_U2: "S2", COL_EDGE_TIME: 45170},
            {COL_U1: "S2", COL_U2: "S3", COL_EDGE_TIME: 45170},
            {COL_U1: "S3", COL_U2: "S4", COL_EDGE_TIME: 45170},
            {COL_U1: "S4", COL_U2: "S5", COL_EDGE_TIME: 45170},
            {COL_U1: "S5", COL_U2: "S6", COL_EDGE_TIME: 45170},
        ]
    )
    return build_social_graph(standardize_frames(friends, pd.DataFrame(users), pd.DataFrame(behavior)))


def test_push_candidates_exclude_48h_and_d3_slots():
    cfg = {
        "push": {
            "days": 2,
            "push_time_candidates": [
                {"hour": 0, "label": "D1 12:00"},
                {"hour": 32, "label": "D2 20:00"},
                {"hour": 46, "label": "D3 10:00"},
                {"hour": 48, "label": "D3 12:00"},
            ],
        }
    }
    candidates = legal_push_candidates(cfg, 48)
    assert [c["hour"] for c in candidates] == [0.0, 32.0]
    assert all(not str(c["label"]).startswith("D3") for c in candidates)


def test_push_strategy_respects_window_quota_unique_users_and_marginals():
    graph = _small_graph()
    arrays = prepare_diffusion_arrays(graph, "culture")
    cfg = {
        "project": {"random_seed": 1},
        "diffusion": {"horizon_hours": 48, "start_clock_hour": 12},
        "push": {
            "active_quantile": 0.0,
            "daily_quota": 2,
            "days": 2,
            "candidate_pool_size": 5,
            "greedy_iterations_native": 3,
            "greedy_iterations_python": 2,
            "min_marginal_gain": 0.0,
            "push_time_candidates": [
                {"hour": 0, "label": "D1 12:00"},
                {"hour": 3, "label": "D1 15:00"},
                {"hour": 24, "label": "D2 12:00"},
                {"hour": 27, "label": "D2 15:00"},
                {"hour": 48, "label": "D3 12:00"},
            ],
        },
    }
    plan, initial_source, _ = build_push_plan(graph, arrays, cfg)
    assert initial_source == "system_push"
    assert (plan["relative_hour"] < 48).all()
    assert not plan["slot_label"].astype(str).str.startswith("D3").any()
    assert plan.groupby("day_window").size().max() <= 2
    assert plan["student_id"].is_unique
    assert {"marginal_gain", "expected_spread_after_select"}.issubset(plan.columns)


def test_diffusion_drops_push_events_at_or_after_48h():
    graph = _small_graph()
    arrays = prepare_diffusion_arrays(graph, "culture")
    event_at_48 = [(48.0, arrays.index["S1"])]
    result = simulate_diffusion_py(arrays, [], event_at_48, horizon_hours=48, iterations=5, seed=7)
    assert np.mean(result["final_reached_counts"]) == 0


def test_q4_uses_culture_participation_not_tech():
    graph = _small_graph()
    arrays = prepare_diffusion_arrays(graph, "culture")
    assert arrays.participation[arrays.index["S3"]] == 20
    assert arrays.participation[arrays.index["S2"]] == 2
