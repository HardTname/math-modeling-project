import numpy as np
import pytest

from campus_social.native_loader import load_native
from campus_social.q3_diffusion import DiffusionArrays, next_seen_time, p_share, simulate_diffusion_py


def test_share_probability_monotonic_in_time_and_activity():
    early = p_share(participation=8, interaction=15, delta_t=2)
    late = p_share(participation=8, interaction=15, delta_t=24)
    low_activity = p_share(participation=1, interaction=2, delta_t=2)
    assert 0 < late < early < 1
    assert early > low_activity
    assert np.isclose(next_seen_time(0, 10, 12), 22.0)
    assert np.isclose(next_seen_time(1, 15, 12), 3.0)


def test_repeated_exposures_create_independent_share_events():
    arrays = DiffusionArrays(
        nodes=["S1", "S2", "S3", "S4"],
        index={"S1": 0, "S2": 1, "S3": 2, "S4": 3},
        indptr=np.asarray([0, 2, 4, 6, 8], dtype=np.int32),
        indices=np.asarray([1, 2, 0, 3, 0, 3, 1, 2], dtype=np.int32),
        participation=np.asarray([100.0, 100.0, 100.0, 100.0], dtype=float),
        interaction=np.asarray([100.0, 100.0, 100.0, 100.0], dtype=float),
        active_slot=np.asarray([0, 0, 15, 0], dtype=np.int32),
    )
    result = simulate_diffusion_py(arrays, [0], horizon_hours=8, iterations=1, seed=1, start_clock_hour=12)
    assert result["final_reached_counts"] == [4]
    assert result["final_unique_sharer_counts"] == [3]
    assert result["final_exposure_event_counts"] == [7]
    assert result["final_share_event_counts"] == [5]
    assert result["final_share_event_counts"][0] > result["final_unique_sharer_counts"][0]


def test_initial_publisher_is_not_counted_as_share_event():
    arrays = DiffusionArrays(
        nodes=["S1", "S2"],
        index={"S1": 0, "S2": 1},
        indptr=np.asarray([0, 1, 2], dtype=np.int32),
        indices=np.asarray([1, 0], dtype=np.int32),
        participation=np.asarray([100.0, 100.0], dtype=float),
        interaction=np.asarray([100.0, 100.0], dtype=float),
        active_slot=np.asarray([0, 15], dtype=np.int32),
    )
    result = simulate_diffusion_py(arrays, [0], horizon_hours=8, iterations=1, seed=1, start_clock_hour=12)
    assert result["final_unique_sharer_counts"] == [1]
    assert result["final_share_event_counts"] == [1]


def test_native_diffusion_matches_event_count_schema_when_available():
    backend = load_native()
    if not backend.available:
        pytest.skip(f"native extension unavailable: {backend.reason}")

    arrays = DiffusionArrays(
        nodes=["S1", "S2", "S3", "S4"],
        index={"S1": 0, "S2": 1, "S3": 2, "S4": 3},
        indptr=np.asarray([0, 2, 4, 6, 8], dtype=np.int32),
        indices=np.asarray([1, 2, 0, 3, 0, 3, 1, 2], dtype=np.int32),
        participation=np.asarray([1000.0, 1000.0, 1000.0, 1000.0], dtype=float),
        interaction=np.asarray([1000.0, 1000.0, 1000.0, 1000.0], dtype=float),
        active_slot=np.asarray([0, 0, 15, 0], dtype=np.int32),
    )
    result = dict(
        backend.module.simulate_diffusion(
            arrays.indptr.astype(np.int32).tolist(),
            arrays.indices.astype(np.int32).tolist(),
            arrays.participation.astype(float).tolist(),
            arrays.interaction.astype(float).tolist(),
            arrays.active_slot.astype(np.int32).tolist(),
            [0],
            [],
            [],
            8.0,
            1,
            1,
            12,
        )
    )

    assert {
        "mean_reached_by_hour",
        "mean_unique_sharers_by_hour",
        "mean_share_events_by_hour",
        "mean_exposure_events_by_hour",
        "final_reached_counts",
        "final_unique_sharer_counts",
        "final_share_event_counts",
        "final_exposure_event_counts",
    }.issubset(result)
    assert result["final_reached_counts"] == [4]
    assert result["final_unique_sharer_counts"] == [3]
    assert result["final_exposure_event_counts"] == [7]
    assert result["final_share_event_counts"] == [5]
