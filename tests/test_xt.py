"""Tests for the 12x8 Markov Expected Threat (xT) module."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from football_match_analytics.events import extract_carries, extract_passes
from football_match_analytics.xt import (
    XT_N_X,
    XT_N_Y,
    load_xt_grid,
    location_to_cell,
    save_xt_grid,
    score_xt,
    summarize_xt_contributors,
    train_xt_grid,
)


def _synthetic_xt_events() -> list[dict]:
    """Create synthetic events linking build-up zones to high-scoring shots near goal."""
    events: list[dict] = []
    # Shots near opponent goal (x=114, y=40) with goals, and own-half shots (x=15, y=40) with saves
    for i in range(6):
        events.append(
            {
                "id": f"s-goal-{i}",
                "period": 1,
                "type": {"name": "Shot"},
                "team": {"name": "Home FC"},
                "player": {"name": "Striker"},
                "location": [114.0, 40.0],
                "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.5},
            }
        )
    for i in range(4):
        events.append(
            {
                "id": f"s-miss-{i}",
                "period": 1,
                "type": {"name": "Shot"},
                "team": {"name": "Home FC"},
                "player": {"name": "Striker"},
                "location": [114.0, 40.0],
                "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.3},
            }
        )
    for i in range(5):
        events.append(
            {
                "id": f"s-own-{i}",
                "period": 1,
                "type": {"name": "Shot"},
                "team": {"name": "Home FC"},
                "player": {"name": "Defender"},
                "location": [15.0, 40.0],
                "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.01},
            }
        )

    # Shootout goal in own box should be excluded from xT training
    events.append(
        {
            "id": "s-shootout",
            "period": 5,
            "type": {"name": "Shot"},
            "team": {"name": "Home FC"},
            "player": {"name": "Keeper"},
            "location": [5.0, 40.0],
            "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.78},
        }
    )

    # Completed passes and carries from midfield (75, 40) -> box edge (105, 40) -> (114, 40)
    for i in range(8):
        events.append(
            {
                "id": f"p-mid-{i}",
                "minute": i,
                "type": {"name": "Pass"},
                "team": {"name": "Home FC"},
                "player": {"name": "Playmaker"},
                "location": [75.0, 40.0],
                "pass": {"end_location": [105.0, 40.0]},
            }
        )
        events.append(
            {
                "id": f"c-box-{i}",
                "minute": i,
                "type": {"name": "Carry"},
                "team": {"name": "Home FC"},
                "player": {"name": "Winger"},
                "location": [105.0, 40.0],
                "carry": {"end_location": [114.0, 40.0]},
            }
        )

    # Add sideways/incomplete passes so midfield & box-edge zones have realistic <100% progression
    for i in range(4):
        events.append(
            {
                "id": f"p-mid-inc-{i}",
                "minute": i,
                "type": {"name": "Pass"},
                "team": {"name": "Home FC"},
                "player": {"name": "Midfielder"},
                "location": [75.0, 40.0],
                "pass": {"end_location": [75.0, 20.0], "outcome": {"name": "Incomplete"}},
            }
        )
        events.append(
            {
                "id": f"p-box-inc-{i}",
                "minute": i,
                "type": {"name": "Pass"},
                "team": {"name": "Home FC"},
                "player": {"name": "Winger"},
                "location": [105.0, 40.0],
                "pass": {"end_location": [105.0, 20.0], "outcome": {"name": "Incomplete"}},
            }
        )

    # Uncompleted pass from own goal should not leak threat forward
    events.append(
        {
            "id": "p-inc-own",
            "minute": 10,
            "type": {"name": "Pass"},
            "team": {"name": "Home FC"},
            "player": {"name": "Defender"},
            "location": [5.0, 40.0],
            "pass": {"end_location": [114.0, 40.0], "outcome": {"name": "Incomplete"}},
        }
    )
    return events


def test_location_to_cell_clamps_boundaries() -> None:
    assert location_to_cell(0.0, 0.0) == (0, 0)
    assert location_to_cell(120.0, 80.0) == (XT_N_Y - 1, XT_N_X - 1)
    assert location_to_cell(-5.0, 95.0) == (XT_N_Y - 1, 0)


def test_train_xt_grid_converges_non_negative_and_higher_near_goal() -> None:
    events = _synthetic_xt_events()
    grid, info = train_xt_grid(events, max_iter=100, tol=1e-8)

    assert grid.shape == (XT_N_Y, XT_N_X)
    assert info["converged"] is True
    assert info["iterations"] >= 1
    assert info["max_delta"] < 1e-8
    assert np.all(np.isfinite(grid))
    assert np.all(grid >= 0.0)

    own_goal_cell = location_to_cell(5.0, 40.0)
    opp_goal_cell = location_to_cell(114.0, 40.0)
    mid_cell = location_to_cell(75.0, 40.0)
    assert grid[opp_goal_cell] > grid[mid_cell] > grid[own_goal_cell]
    assert math.isclose(grid[own_goal_cell], 0.0, abs_tol=1e-9)


def test_save_and_load_xt_grid_roundtrip_and_validation(tmp_path: Path) -> None:
    grid, _ = train_xt_grid(_synthetic_xt_events())
    out_file = tmp_path / "xt_grid.json"
    saved = save_xt_grid(grid, out_file)
    loaded = load_xt_grid(saved)

    assert np.allclose(loaded, grid)
    with pytest.raises(FileNotFoundError):
        load_xt_grid(tmp_path / "missing.json")
    with pytest.raises(ValueError):
        save_xt_grid(np.array([[-0.1, 0.2]]), tmp_path / "bad.json")


def test_score_xt_and_summarize_contributors() -> None:
    events = _synthetic_xt_events()
    grid, _ = train_xt_grid(events)
    passes = extract_passes(events)
    carries = extract_carries(events)
    actions = pd.concat([passes, carries], ignore_index=True)

    scored = score_xt(actions, grid)
    assert "xt_added" in scored.columns
    incomplete = scored.loc[scored["completed"].eq(False)]
    assert len(incomplete) == 9
    assert np.allclose(incomplete["xt_added"], 0.0, atol=1e-9)

    carries_scored = scored.loc[scored["completed"].isna()]
    assert len(carries_scored) == 8
    assert (carries_scored["xt_added"] > 0).all()

    summary = summarize_xt_contributors(scored, top_n=5)
    assert list(summary.columns) == ["team", "player", "actions", "total_xt", "mean_xt"]
    assert set(summary["player"]) == {"Playmaker", "Winger"}
    assert (summary["total_xt"] > 0).all()

    empty_scored = score_xt(pd.DataFrame(columns=carries.columns), grid)
    assert empty_scored.empty
    assert "xt_added" in empty_scored.columns
    assert summarize_xt_contributors(empty_scored).empty


def test_train_xt_grid_rejects_non_positive_tol_and_handles_nulls() -> None:
    events = _synthetic_xt_events()
    with pytest.raises(ValueError, match="tol must be positive"):
        train_xt_grid(events, tol=0.0)
    with pytest.raises(ValueError, match="tol must be positive"):
        train_xt_grid(events, tol=-1e-5)

    events_with_nulls = [
        *events,
        {
            "id": "p-null-outcome",
            "type": {"name": "Pass"},
            "location": [75.0, 40.0],
            "pass": {"end_location": [105.0, 40.0], "outcome": None},
        },
        {
            "id": "p-nan-loc",
            "type": {"name": "Pass"},
            "location": [float("nan"), 40.0],
            "pass": {"end_location": [105.0, 40.0]},
        },
        {
            "id": "c-inf-loc",
            "type": {"name": "Carry"},
            "location": [75.0, 40.0],
            "carry": {"end_location": [float("inf"), 40.0]},
        },
        {
            "id": "s-none-loc",
            "type": {"name": "Shot"},
            "location": [110.0, None],
            "shot": {"outcome": {"name": "Goal"}},
        },
    ]
    grid, info = train_xt_grid(events_with_nulls)
    assert np.all(np.isfinite(grid))
    assert info["n_moves"] > 0


def test_score_xt_and_summarize_emit_no_future_warning() -> None:
    import warnings

    events = _synthetic_xt_events()
    grid, _ = train_xt_grid(events)
    passes = extract_passes(events)
    carries = extract_carries(events)
    actions = pd.concat([passes, carries], ignore_index=True)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        scored = score_xt(actions, grid)
        summary = summarize_xt_contributors(scored, top_n=5)
    assert not summary.empty


def test_xt_rejects_nonfinite_coords_and_handles_nullable_boolean() -> None:
    import warnings

    with pytest.raises(ValueError, match="finite"):
        location_to_cell(float("nan"), 40.0)
    with pytest.raises(ValueError, match="finite"):
        location_to_cell(60.0, float("inf"))

    grid, _ = train_xt_grid(_synthetic_xt_events())
    actions = pd.DataFrame(
        {
            "team": ["Home FC", "Home FC", "Home FC"],
            "player": ["Playmaker", "Winger", "BadCoord"],
            "x": [75.0, 105.0, 105.0],
            "y": [40.0, 40.0, 40.0],
            "end_x": [105.0, 114.0, float("nan")],
            "end_y": [40.0, 40.0, 40.0],
            "completed": pd.array([True, pd.NA, True], dtype="boolean"),
        }
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("error", FutureWarning)
        scored = score_xt(actions, grid)
        summary = summarize_xt_contributors(scored, top_n=5)

    assert scored.loc[0, "xt_added"] > 0.0
    assert scored.loc[1, "xt_added"] > 0.0
    assert math.isnan(scored.loc[2, "xt_added"])
    assert set(summary["player"]) == {"Playmaker", "Winger"}


def test_xt_rejects_nan_tol_and_summarizes_object_string_xt() -> None:
    events = _synthetic_xt_events()
    with pytest.raises(ValueError, match="tol must be positive"):
        train_xt_grid(events, tol=float("nan"))
    with pytest.raises(ValueError, match="tol must be positive"):
        train_xt_grid(events, tol=float("inf"))

    actions = pd.DataFrame(
        {
            "team": ["Home FC", "Home FC"],
            "player": ["Playmaker", "Playmaker"],
            "xt_added": pd.Series(["0.1", "0.2"], dtype="object"),
        }
    )
    summary = summarize_xt_contributors(actions, top_n=5)
    assert len(summary) == 1
    assert math.isclose(float(summary.loc[0, "total_xt"]), 0.3, abs_tol=1e-6)
