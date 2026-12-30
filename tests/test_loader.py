"""Tests for cached StatsBomb JSON loader."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from football_match_analytics.loader import fetch_json_cached, load_events_from_file


def test_load_events_from_file_valid(tmp_path: Path) -> None:
    p = tmp_path / "events.json"
    p.write_text(json.dumps([{"id": "1", "type": {"name": "Shot"}}]), encoding="utf-8")
    events = load_events_from_file(p)
    assert len(events) == 1
    assert events[0]["id"] == "1"


def test_load_events_from_file_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_events_from_file(tmp_path / "missing.json")


def test_load_events_from_file_invalid_empty(tmp_path: Path) -> None:
    p = tmp_path / "empty.json"
    p.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_events_from_file(p)


def test_fetch_json_cached_uses_cache_without_network(tmp_path: Path) -> None:
    cached = tmp_path / "events" / "999.json"
    cached.parent.mkdir(parents=True)
    cached.write_text(json.dumps([{"id": "cached-1"}]), encoding="utf-8")

    with patch("football_match_analytics.loader.urllib.request.urlopen") as mock_open:
        data = fetch_json_cached("events/999.json", cache_dir=tmp_path)
    mock_open.assert_not_called()
    assert data == [{"id": "cached-1"}]


def test_fetch_json_cached_downloads_and_persists(tmp_path: Path) -> None:
    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps([{"id": "remote-1"}]).encode("utf-8")

    with patch("football_match_analytics.loader.urllib.request.urlopen", return_value=_FakeResp()):
        data = fetch_json_cached("events/123.json", cache_dir=tmp_path)
    assert data == [{"id": "remote-1"}]
    assert (tmp_path / "events" / "123.json").is_file()
