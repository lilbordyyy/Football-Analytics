"""Tests for dark-mode pitch shot-map renderer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from football_match_analytics import pitch
from football_match_analytics.events import extract_shots
from football_match_analytics.loader import load_events_from_file
from football_match_analytics.pitch import (
    render_calibration_curve,
    render_pass_network,
    render_shot_map,
    render_xg_timeline,
)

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


def test_render_xg_timeline_writes_png_and_handles_empty(tmp_path: Path) -> None:
    out = tmp_path / "timeline.png"
    shots = pd.DataFrame(
        [{"minute": 12, "team": "Home FC", "statsbomb_xg": 0.3, "is_goal": 0}]
    )
    render_xg_timeline(shots, out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    empty_out = tmp_path / "empty_timeline.png"
    render_xg_timeline(pd.DataFrame(), empty_out)
    assert empty_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_render_xg_timeline_excludes_shootout_shots(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def capture_figure(fig, output_path):
        captured["figure"] = fig
        return Path(output_path)

    monkeypatch.setattr(pitch, "_save_figure_atomic", capture_figure)
    shots = pd.DataFrame(
        [
            {"minute": 10, "team": "Home FC", "statsbomb_xg": 0.2, "is_goal": 0, "period": 1},
            {"minute": 25, "team": "Home FC", "statsbomb_xg": 0.3, "is_goal": 1, "period": 1},
            {"minute": 70, "team": "Home FC", "statsbomb_xg": 0.8, "is_goal": 1, "period": 5},
            {
                "minute": 80,
                "team": "Home FC",
                "statsbomb_xg": 0.9,
                "is_goal": 1,
                "period": 1,
                "is_shootout": True,
            },
        ]
    )

    render_xg_timeline(shots, tmp_path / "ignored.png")

    ax = captured["figure"].axes[0]
    line = ax.lines[0]
    assert max(line.get_xdata()) == 25
    assert abs(max(line.get_ydata()) - 0.5) < 1e-9
    goal_offsets = ax.collections[0].get_offsets()
    assert len(goal_offsets) == 1
    assert abs(float(goal_offsets[0][1]) - 0.5) < 1e-9


def test_render_pass_network_writes_png_and_handles_empty(tmp_path: Path) -> None:
    passes = pd.DataFrame(
        [
            {"team": "Home FC", "completed": True, "player": "A", "recipient": "B",
             "x": 20, "y": 30},
            {"team": "Home FC", "completed": True, "player": "B", "recipient": "A",
             "x": 60, "y": 40},
        ]
    )
    out = tmp_path / "network.png"
    render_pass_network(passes, out, team="Home FC")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    empty_out = tmp_path / "empty_network.png"
    render_pass_network(pd.DataFrame(), empty_out, team="Home FC")
    assert empty_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_render_pass_network_draws_recipient_edges(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def capture_figure(fig, output_path):
        captured["figure"] = fig
        return Path(output_path)

    monkeypatch.setattr(pitch, "_save_figure_atomic", capture_figure)
    passes = pd.DataFrame(
        [
            {"team": "Home FC", "completed": True, "player": "A", "recipient": "B",
             "x": 20, "y": 30},
            {"team": "Home FC", "completed": True, "player": "A", "recipient": "B",
             "x": 22, "y": 32},
            {"team": "Home FC", "completed": True, "player": "B", "recipient": "A",
             "x": 60, "y": 40},
        ]
    )

    render_pass_network(passes, tmp_path / "ignored.png", team="Home FC", min_passes=2)

    arrows = [
        patch
        for patch in captured["figure"].axes[0].patches
        if patch.__class__.__name__ == "FancyArrowPatch"
    ]
    assert len(arrows) == 1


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
