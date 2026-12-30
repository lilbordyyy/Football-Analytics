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


def test_render_xg_timeline_monotonic_across_period_stoppage(monkeypatch, tmp_path: Path) -> None:
    captured = {}

    def capture_figure(fig, output_path):
        captured["figure"] = fig
        return Path(output_path)

    monkeypatch.setattr(pitch, "_save_figure_atomic", capture_figure)
    shots = pd.DataFrame(
        [
            {
                "period": 2,
                "minute": 45,
                "second": 0,
                "team": "Home FC",
                "statsbomb_xg": 0.2,
                "is_goal": 0,
            },
            {
                "period": 1,
                "minute": 46,
                "second": 0,
                "team": "Home FC",
                "statsbomb_xg": 0.3,
                "is_goal": 0,
            },
        ]
    )
    render_xg_timeline(shots, tmp_path / "ignored.png")
    xs = list(captured["figure"].axes[0].lines[0].get_xdata())
    assert all(b >= a for a, b in zip(xs, xs[1:], strict=False))


def test_render_shot_map_nullable_object_shootout_and_nan_goal(tmp_path: Path) -> None:
    shots = pd.DataFrame(
        [
            {
                "x": 108.0,
                "y": 40.0,
                "statsbomb_xg": "0.3",
                "is_goal": 1.0,
                "is_shootout": None,
            },
            {
                "x": 104.0,
                "y": 35.0,
                "statsbomb_xg": None,
                "is_goal": float("nan"),
                "is_shootout": False,
            },
            {
                "x": 108.0,
                "y": 40.0,
                "statsbomb_xg": 0.78,
                "is_goal": 1.0,
                "is_shootout": True,
            },
        ]
    )
    shots["is_shootout"] = shots["is_shootout"].astype("object")
    out = tmp_path / "nullable_shots.png"
    render_shot_map(shots, out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_render_pass_network_validates_min_passes_and_caps_sizes(
    monkeypatch, tmp_path: Path
) -> None:
    import pytest

    with pytest.raises(ValueError, match="min_passes must be >= 1"):
        render_pass_network(pd.DataFrame(), tmp_path / "x.png", team="Home FC", min_passes=0)

    captured = {}

    def capture_figure(fig, output_path):
        captured["figure"] = fig
        return Path(output_path)

    monkeypatch.setattr(pitch, "_save_figure_atomic", capture_figure)
    passes = pd.DataFrame(
        [
            {
                "team": "Home FC",
                "completed": True,
                "player": "A",
                "recipient": "B",
                "x": 40.0,
                "y": 40.0,
            }
            for _ in range(100)
        ]
        + [
            {
                "team": "Home FC",
                "completed": True,
                "player": "B",
                "recipient": "A",
                "x": 80.0,
                "y": 40.0,
            }
        ]
    )
    render_pass_network(passes, tmp_path / "ignored.png", team="Home FC", min_passes=1)
    ax = captured["figure"].axes[0]
    node_sizes = ax.collections[0].get_sizes()
    assert max(node_sizes) <= 650.0
    arrows = [p for p in ax.patches if p.__class__.__name__ == "FancyArrowPatch"]
    assert max(a.get_linewidth() for a in arrows) <= 6.0


def test_render_shot_map_excludes_period5_and_preserves_nullable_na(
    monkeypatch, tmp_path: Path
) -> None:
    captured = {}

    def capture_figure(fig, output_path):
        captured["figure"] = fig
        return Path(output_path)

    monkeypatch.setattr(pitch, "_save_figure_atomic", capture_figure)

    # Legacy frame with period=5 and no is_shootout column excludes shootout by default
    legacy = pd.DataFrame(
        [
            {"x": 108.0, "y": 40.0, "statsbomb_xg": 0.4, "is_goal": 1, "period": 1},
            {"x": 108.0, "y": 40.0, "statsbomb_xg": 0.78, "is_goal": 1, "period": 5},
        ]
    )
    render_shot_map(legacy, tmp_path / "ignored.png")
    footer = " ".join(t.get_text() for t in captured["figure"].texts)
    assert "Shots: 1" in footer

    # Nullable boolean is_shootout keeps pd.NA (unknown) rows and drops only True
    nullable = pd.DataFrame(
        {
            "x": [108.0, 104.0, 108.0],
            "y": [40.0, 35.0, 40.0],
            "statsbomb_xg": [0.3, 0.2, 0.78],
            "is_goal": [1, 0, 1],
            "is_shootout": pd.array([False, pd.NA, True], dtype="boolean"),
        }
    )
    render_shot_map(nullable, tmp_path / "ignored2.png")
    footer2 = " ".join(t.get_text() for t in captured["figure"].texts)
    assert "Shots: 2" in footer2


def test_render_xg_timeline_handles_null_team_without_warning(
    monkeypatch, tmp_path: Path
) -> None:
    import warnings

    captured = {}

    def capture_figure(fig, output_path):
        captured["figure"] = fig
        return Path(output_path)

    monkeypatch.setattr(pitch, "_save_figure_atomic", capture_figure)
    shots = pd.DataFrame(
        [{"period": 1, "minute": 10, "team": None, "statsbomb_xg": 0.2, "is_goal": 0}]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        render_xg_timeline(shots, tmp_path / "ignored.png")
    assert len(captured["figure"].axes[0].lines) == 1
