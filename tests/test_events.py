"""Tests for shot/pass extraction and match summaries."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from football_match_analytics.events import (
    compute_freeze_frame_features,
    compute_shot_geometry,
    extract_carries,
    extract_passes,
    extract_shots,
    summarize_match,
)
from football_match_analytics.loader import load_events_from_file

FIXTURE = Path(__file__).parent / "fixtures" / "sample_match_events.json"


def test_compute_shot_geometry_penalty_spot() -> None:
    dist, angle = compute_shot_geometry(108.0, 40.0)
    assert math.isclose(dist, 12.0, abs_tol=1e-6)
    expected_angle = 2 * math.atan(4.0 / 12.0)
    assert math.isclose(angle, expected_angle, abs_tol=1e-6)


def test_compute_shot_geometry_narrower_from_wide() -> None:
    _, angle_center = compute_shot_geometry(105.0, 40.0)
    _, angle_wide = compute_shot_geometry(105.0, 20.0)
    assert angle_center > angle_wide


def test_extract_shots_and_passes() -> None:
    events = load_events_from_file(FIXTURE)
    shots = extract_shots(events)
    passes = extract_passes(events)

    assert len(shots) == 36
    assert set(shots["team"]) == {"Home FC", "Away FC"}
    assert shots["is_goal"].isin([0, 1]).all()
    assert (shots["distance"] > 0).all()

    assert len(passes) == 30
    assert "progressive" in passes.columns
    assert passes["completed"].dtype == bool
    assert "recipient" in passes.columns


def test_extract_pass_recipient_and_missing_recipient() -> None:
    events = [
        {
            "type": {"name": "Pass"},
            "location": [30, 40],
            "pass": {"end_location": [40, 40], "recipient": {"name": "Receiver"}},
        },
        {
            "type": {"name": "Pass"},
            "location": [40, 40],
            "pass": {"end_location": [50, 40], "recipient": None},
        },
    ]

    passes = extract_passes(events)

    assert passes["recipient"].iloc[0] == "Receiver"
    assert pd.isna(passes["recipient"].iloc[1])


def test_summarize_match() -> None:
    events = load_events_from_file(FIXTURE)
    summary = summarize_match(events)
    assert list(summary["team"]) == ["Away FC", "Home FC"]
    assert len(summary.columns) == 7
    assert summary["shots"].sum() == 36
    assert summary["passes"].sum() == 30
    assert ((summary["pass_accuracy"] >= 0.0) & (summary["pass_accuracy"] <= 1.0)).all()


def _shot_event(period: int | None = None, outcome: str = "Saved") -> dict:
    event = {
        "type": {"name": "Shot"},
        "location": [108, 40],
        "team": {"name": "Home FC"},
        "shot": {"outcome": {"name": outcome}, "statsbomb_xg": 0.5},
    }
    if period is not None:
        event["period"] = period
    return event


def test_extract_shots_period_defaults_to_one_when_missing_or_none() -> None:
    shots = extract_shots([_shot_event(), {**_shot_event(), "period": None}])

    assert shots["period"].tolist() == [1, 1]
    assert shots["is_shootout"].tolist() == [False, False]


def test_summarize_match_separates_shootout_shots_by_default() -> None:
    events = [_shot_event(outcome="Goal"), _shot_event(period=5, outcome="Goal")]

    summary = summarize_match(events)
    home = summary.iloc[0]
    assert home["shots"] == 1
    assert home["goals"] == 1
    assert home["statsbomb_xg"] == 0.5
    assert home["shootout_goals"] == 1
    assert summarize_match(events, include_shootout=True).iloc[0]["shots"] == 2
    assert summarize_match(events, include_shootout=True).iloc[0]["goals"] == 2
    assert summarize_match(events, include_shootout=True).iloc[0]["statsbomb_xg"] == 1.0


def test_summarize_match_empty_and_shootout_only_team() -> None:
    empty = summarize_match([])
    assert empty.empty
    assert list(empty.columns) == [
        "team",
        "shots",
        "goals",
        "statsbomb_xg",
        "passes",
        "pass_accuracy",
        "progressive_passes",
    ]

    only_so = summarize_match([_shot_event(period=5, outcome="Goal")])
    assert len(only_so) == 1
    assert only_so.iloc[0]["shots"] == 0
    assert only_so.iloc[0]["shootout_goals"] == 1


def test_compute_freeze_frame_features_missing_returns_nan() -> None:
    feats = compute_freeze_frame_features(108.0, 40.0, None)
    assert all(math.isnan(v) for v in feats.values())
    feats_empty = compute_freeze_frame_features(108.0, 40.0, [])
    assert all(math.isnan(v) for v in feats_empty.values())


def test_compute_freeze_frame_features_synthetic_geometry() -> None:
    freeze_frame = [
        {"location": [118.0, 43.0], "teammate": False, "position": {"name": "Goalkeeper"}},
        {"location": [114.0, 40.0], "teammate": False, "position": {"name": "Center Back"}},
        {"location": [109.0, 30.0], "teammate": False, "position": {"name": "Right Back"}},
        {"location": [112.0, 40.0], "teammate": True, "position": {"name": "Center Forward"}},
    ]
    feats = compute_freeze_frame_features(108.0, 40.0, freeze_frame)

    assert feats["defenders_in_triangle"] == 1.0
    assert math.isclose(feats["gk_dist_to_goal"], math.hypot(2.0, -3.0), abs_tol=1e-6)
    assert math.isclose(feats["gk_angle_offset"], math.atan2(3.0, 10.0), abs_tol=1e-6)
    assert math.isclose(feats["closest_defender_dist"], 6.0, abs_tol=1e-6)


def test_extract_shots_freeze_frame_mixed_and_missing() -> None:
    with_ff = _shot_event(outcome="Saved")
    with_ff["shot"]["freeze_frame"] = [
        {"location": [119.0, 40.0], "teammate": False, "position": {"name": "Goalkeeper"}},
        {"location": [113.0, 40.0], "teammate": False, "position": {"name": "Center Back"}},
    ]
    without_ff = _shot_event(outcome="Goal")
    shots = extract_shots([with_ff, without_ff])

    assert shots.loc[0, "defenders_in_triangle"] == 1.0
    assert shots.loc[0, "gk_dist_to_goal"] == 1.0
    assert shots.loc[0, "gk_angle_offset"] == 0.0
    assert shots.loc[0, "closest_defender_dist"] == 5.0
    assert math.isnan(shots.loc[1, "defenders_in_triangle"])
    assert math.isnan(shots.loc[1, "gk_dist_to_goal"])


def test_extract_carries_handles_valid_and_empty() -> None:
    empty = extract_carries([])
    assert empty.empty
    assert "end_x" in empty.columns

    events = [
        {
            "id": "c-1",
            "minute": 12,
            "type": {"name": "Carry"},
            "team": {"name": "Home FC"},
            "player": {"name": "Runner"},
            "location": [50.0, 40.0],
            "carry": {"end_location": [72.0, 40.0]},
        },
        {
            "id": "c-2",
            "minute": 15,
            "type": {"name": "Carry"},
            "team": {"name": "Home FC"},
            "player": {"name": "Holder"},
            "location": [30.0, 40.0],
            "carry": {"end_location": [25.0, 40.0]},
        },
    ]
    carries = extract_carries(events)
    assert len(carries) == 2
    assert math.isclose(carries.loc[0, "length"], 22.0, abs_tol=1e-6)
    assert bool(carries.loc[0, "progressive"]) is True
    assert bool(carries.loc[1, "progressive"]) is False


def test_extract_passes_explicit_null_outcome_is_completed() -> None:
    events = [
        {
            "id": "p-null",
            "minute": None,
            "type": {"name": "Pass"},
            "team": {"name": "Home FC"},
            "player": {"name": "Midfielder"},
            "location": [40.0, 40.0],
            "pass": {"end_location": [60.0, 40.0], "outcome": None},
        }
    ]
    passes = extract_passes(events)
    assert len(passes) == 1
    assert bool(passes.loc[0, "completed"]) is True
    assert int(passes.loc[0, "minute"]) == 0

    summary = summarize_match(events)
    assert float(summary.loc[0, "pass_accuracy"]) == 1.0


def test_extract_events_handle_explicit_null_nested_fields() -> None:
    events = [
        {"type": None, "location": [100.0, 40.0]},
        {
            "id": "s-nulls",
            "minute": None,
            "second": None,
            "period": None,
            "type": {"name": "Shot"},
            "team": None,
            "player": {"name": None},
            "location": [108.0, 40.0],
            "shot": {
                "outcome": None,
                "body_part": {"name": None},
                "type": None,
                "statsbomb_xg": None,
            },
        },
        {
            "id": "s-nan",
            "type": {"name": "Shot"},
            "location": [float("nan"), 40.0],
            "shot": {"outcome": {"name": "Goal"}},
        },
        {
            "id": "p-inf",
            "type": {"name": "Pass"},
            "location": [40.0, 40.0],
            "pass": {"end_location": [float("inf"), 40.0]},
        },
        {
            "id": "c-none",
            "type": {"name": "Carry"},
            "location": [40.0, None],
            "carry": {"end_location": [50.0, 40.0]},
        },
    ]
    shots = extract_shots(events)
    assert len(shots) == 1
    row = shots.iloc[0]
    assert row["team"] == "Unknown"
    assert row["player"] == "Unknown"
    assert row["outcome"] == "Unknown"
    assert row["body_part"] == "Unknown"
    assert row["shot_type"] == "Open Play"
    assert row["minute"] == 0
    assert row["second"] == 0
    assert row["statsbomb_xg"] == 0.0
    assert "None" not in row.values

    assert extract_passes(events).empty
    assert extract_carries(events).empty


def test_compute_freeze_frame_features_ignores_malformed_and_nonfinite_entries() -> None:
    freeze_frame = [
        None,
        {"location": [None, 40.0], "teammate": False, "position": {"name": "Center Back"}},
        {"location": [float("nan"), 40.0], "teammate": False, "position": {"name": "Center Back"}},
        {"location": [float("inf"), 40.0], "teammate": False, "position": {"name": "Goalkeeper"}},
        {"location": [119.0, 40.0], "teammate": False, "position": {"name": "Goalkeeper"}},
        {"location": [114.0, 40.0], "teammate": False, "position": {"name": "Center Back"}},
    ]
    feats = compute_freeze_frame_features(108.0, 40.0, freeze_frame)
    assert feats["defenders_in_triangle"] == 1.0
    assert math.isclose(feats["gk_dist_to_goal"], 1.0, abs_tol=1e-6)
    assert math.isclose(feats["closest_defender_dist"], 6.0, abs_tol=1e-6)


def test_malformed_type_and_nonfinite_numeric_fields_do_not_crash() -> None:
    from football_match_analytics.similarity import build_player_feature_vectors
    from football_match_analytics.xt import train_xt_grid

    events = [
        {"type": "Shot", "location": [108.0, 40.0]},
        {"type": 123, "location": [60.0, 40.0]},
        {
            "id": "s-bad-nums",
            "type": {"name": "Shot"},
            "period": float("nan"),
            "minute": float("inf"),
            "second": "bad",
            "team": {"name": "Home FC"},
            "player": {"name": "Striker"},
            "location": [108.0, 40.0],
            "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": "bad"},
        },
        {
            "id": "p-bad-nums",
            "type": {"name": "Pass"},
            "period": "bad",
            "minute": float("nan"),
            "team": {"name": "Home FC"},
            "player": {"name": "Midfielder"},
            "location": [40.0, 40.0],
            "pass": {"end_location": [60.0, 40.0]},
        },
        {
            "id": "c-bad-nums",
            "type": {"name": "Carry"},
            "period": float("inf"),
            "minute": "bad",
            "team": {"name": "Home FC"},
            "player": {"name": "Winger"},
            "location": [50.0, 40.0],
            "carry": {"end_location": [65.0, 40.0]},
        },
    ]
    shots = extract_shots(events)
    assert len(shots) == 1
    assert shots.iloc[0]["period"] == 1
    assert shots.iloc[0]["minute"] == 0
    assert shots.iloc[0]["statsbomb_xg"] == 0.0

    assert len(extract_passes(events)) == 1
    assert len(extract_carries(events)) == 1
    assert not summarize_match(events).empty
    grid, _ = train_xt_grid(events)
    assert grid.shape == (8, 12)
    vectors = build_player_feature_vectors(events)
    assert not vectors.empty
