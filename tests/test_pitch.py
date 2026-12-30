"""Tests for dark-mode pitch shot-map renderer."""

from __future__ import annotations

from pathlib import Path

from football_match_analytics.events import extract_shots
from football_match_analytics.loader import load_events_from_file
from football_match_analytics.pitch import render_shot_map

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
