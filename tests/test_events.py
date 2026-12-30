"""Tests for shot/pass extraction and match summaries."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from football_match_analytics.events import (
    compute_shot_geometry,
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
    assert summary["shots"].sum() == 36
    assert summary["passes"].sum() == 30
    assert ((summary["pass_accuracy"] >= 0.0) & (summary["pass_accuracy"] <= 1.0)).all()
