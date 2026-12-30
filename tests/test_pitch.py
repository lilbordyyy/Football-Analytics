"""Tests for dark-mode pitch shot-map renderer."""

from __future__ import annotations

from pathlib import Path

from football_match_analytics.events import extract_shots
from football_match_analytics.loader import load_events_from_file
from football_match_analytics.pitch import render_calibration_curve, render_shot_map

FIXTURE = Path(__file__).parent / "fixtures" / "sample_match_events.json"


def test_render_shot_map_writes_png(tmp_path: Path) -> None:
    shots = extract_shots(load_events_from_file(FIXTURE))
    out = tmp_path / "shot_map.png"
    result = render_shot_map(shots, out, title="Home FC vs Away FC")
    assert result == out
    assert out.is_file()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_render_shot_map_handles_empty(tmp_path: Path) -> None:
    shots = extract_shots(load_events_from_file(FIXTURE)).iloc[0:0]
    out = tmp_path / "empty.png"
    render_shot_map(shots, out, title="Empty Shot Map")
    assert out.is_file()
    assert out.stat().st_size > 1000


def test_render_shot_map_excludes_shootouts_unless_requested(tmp_path: Path) -> None:
    shots = extract_shots(load_events_from_file(FIXTURE)).head(2).copy()
    shots["is_shootout"] = [False, True]
    default_path = tmp_path / "default.png"
    filtered_path = tmp_path / "filtered.png"
    included_path = tmp_path / "included.png"

    render_shot_map(shots, default_path)
    render_shot_map(shots.iloc[[0]], filtered_path)
    render_shot_map(shots, included_path, include_shootout=True)

    assert default_path.read_bytes() == filtered_path.read_bytes()
    assert included_path.read_bytes() != default_path.read_bytes()


def test_render_shot_map_supports_legacy_frames_without_shootout_column(
    tmp_path: Path,
) -> None:
    shots = extract_shots(load_events_from_file(FIXTURE)).drop(
        columns="is_shootout", errors="ignore"
    )

    out = tmp_path / "legacy.png"
    render_shot_map(shots, out)
    assert out.is_file()


def test_render_calibration_curve_writes_png(tmp_path: Path) -> None:
    shots = extract_shots(load_events_from_file(FIXTURE))
    out = tmp_path / "calibration.png"
    result = render_calibration_curve(
        shots["is_goal"],
        shots["statsbomb_xg"] * 0.9,
        out,
        statsbomb_xg=shots["statsbomb_xg"],
        title="Calibration Test",
    )
    assert result == out
    assert out.is_file()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_render_calibration_curve_handles_empty_and_single_class(tmp_path: Path) -> None:
    empty_out = tmp_path / "cal_empty.png"
    render_calibration_curve([], [], empty_out)
    assert empty_out.is_file()
    assert empty_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    single_out = tmp_path / "cal_single.png"
    render_calibration_curve([0, 0, 0], [0.1, 0.2, 0.3], single_out)
    assert single_out.is_file()
    assert single_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
