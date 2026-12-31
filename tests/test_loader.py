"""Tests for cached StatsBomb JSON loader."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from football_match_analytics.loader import (
    INDEX_DB_FILENAME,
    _write_json_atomic,
    fetch_competition_events,
    fetch_json_cached,
    fetch_match_events,
    fetch_matches,
    load_events_from_file,
    search_cached_competitions,
    search_cached_matches,
)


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


def _sample_matches_payload() -> list[dict]:
    return [
        {
            "match_id": 1001,
            "match_date": "2022-12-18",
            "competition": {"competition_id": 43, "competition_name": "FIFA World Cup"},
            "season": {"season_id": 106, "season_name": "2022"},
            "home_team": {"home_team_name": "Argentina"},
            "away_team": {"away_team_name": "France"},
            "home_score": 3,
            "away_score": 3,
        },
        {
            "match_id": 1002,
            "match_date": "2022-12-17",
            "competition": {"competition_id": 43, "competition_name": "FIFA World Cup"},
            "season": {"season_id": 106, "season_name": "2022"},
            "home_team": {"home_team_name": "Croatia"},
            "away_team": {"away_team_name": "Morocco"},
            "home_score": 2,
            "away_score": 1,
        },
    ]


def test_write_json_atomic_cleans_temp_on_error(tmp_path: Path) -> None:
    target = tmp_path / "atomic.json"
    target.write_text(json.dumps([{"ok": True}]), encoding="utf-8")

    with pytest.raises(TypeError):
        _write_json_atomic(target, [{"bad": object()}])

    assert json.loads(target.read_text(encoding="utf-8")) == [{"ok": True}]
    assert [p.name for p in tmp_path.iterdir()] == ["atomic.json"]


def test_fetch_competition_events_parallel_and_skips_cached(tmp_path: Path) -> None:
    cached_event = tmp_path / "events" / "1001.json"
    cached_event.parent.mkdir(parents=True)
    cached_event.write_text(json.dumps([{"id": "cached-1001"}]), encoding="utf-8")

    matches_payload = _sample_matches_payload()
    requested_urls: list[str] = []

    class _FakeResp:
        def __init__(self, body: list[dict]) -> None:
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps(self._body).encode("utf-8")

    def fake_urlopen(req, timeout=20):
        url = req.full_url
        requested_urls.append(url)
        if url.endswith("matches/43/106.json"):
            return _FakeResp(matches_payload)
        if url.endswith("events/1002.json"):
            return _FakeResp([{"id": "remote-1002"}])
        raise AssertionError(f"Unexpected URL: {url}")

    with patch("football_match_analytics.loader.urllib.request.urlopen", side_effect=fake_urlopen):
        summary = fetch_competition_events(43, 106, cache_dir=tmp_path, max_workers=2)

    assert summary["total_matches"] == 2
    assert summary["fetched"] == 1
    assert summary["skipped"] == 1
    assert (tmp_path / INDEX_DB_FILENAME).is_file()
    assert (tmp_path / "events" / "1002.json").is_file()
    assert any(u.endswith("matches/43/106.json") for u in requested_urls)
    assert any(u.endswith("events/1002.json") for u in requested_urls)
    assert not any(u.endswith("events/1001.json") for u in requested_urls)


def test_fetch_competition_events_invalid_workers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_workers"):
        fetch_competition_events(43, 106, cache_dir=tmp_path, max_workers=0)


def test_search_cached_matches_and_competitions_offline(tmp_path: Path) -> None:
    matches_file = tmp_path / "matches" / "43" / "106.json"
    matches_file.parent.mkdir(parents=True)
    matches_file.write_text(json.dumps(_sample_matches_payload()), encoding="utf-8")

    event_1001 = tmp_path / "events" / "1001.json"
    event_1001.parent.mkdir(parents=True)
    event_1001.write_text(json.dumps([{"id": "e1"}]), encoding="utf-8")

    comps_file = tmp_path / "competitions.json"
    comps_file.write_text(
        json.dumps(
            [
                {
                    "competition_id": 43,
                    "season_id": 106,
                    "competition_name": "FIFA World Cup",
                    "season_name": "2022",
                    "country_name": "International",
                }
            ]
        ),
        encoding="utf-8",
    )

    by_team = search_cached_matches("argentina", cache_dir=tmp_path)
    assert len(by_team) == 1
    assert int(by_team.iloc[0]["match_id"]) == 1001
    assert by_team.iloc[0]["score"] == "3 - 3"
    assert bool(by_team.iloc[0]["cached"]) is True

    by_comp = search_cached_matches("world cup", cache_dir=tmp_path)
    assert len(by_comp) == 2
    assert list(by_comp["match_id"]) == [1001, 1002]
    assert bool(by_comp.iloc[1]["cached"]) is False

    comps = search_cached_competitions("world cup", cache_dir=tmp_path)
    assert len(comps) == 1
    assert int(comps.iloc[0]["competition_id"]) == 43


def test_search_cached_matches_empty_cache(tmp_path: Path) -> None:
    df = search_cached_matches("Argentina", cache_dir=tmp_path)
    assert df.empty
    assert "match_id" in df.columns


def test_search_cached_matches_incremental_sync_tracks_changes_and_deletions(
    tmp_path: Path, monkeypatch
) -> None:
    matches_file = tmp_path / "matches" / "43" / "106.json"
    matches_file.parent.mkdir(parents=True)
    matches_file.write_text(json.dumps(_sample_matches_payload()), encoding="utf-8")

    first = search_cached_matches("argentina", cache_dir=tmp_path)
    assert len(first) == 1

    # Unchanged files must not re-parse JSON on subsequent searches
    monkeypatch.setattr(
        "football_match_analytics.loader.load_events_from_file",
        lambda _p: (_ for _ in ()).throw(AssertionError("should not re-read unchanged JSON")),
    )
    second = search_cached_matches("croatia", cache_dir=tmp_path)
    assert len(second) == 1
    assert int(second.iloc[0]["match_id"]) == 1002

    # Deleting the cached file removes stale matches from the SQLite index
    matches_file.unlink()
    after_delete = search_cached_matches("argentina", cache_dir=tmp_path)
    assert after_delete.empty


def test_sync_upgrades_legacy_index_and_tracks_edits(tmp_path: Path) -> None:
    import sqlite3

    matches_file = tmp_path / "matches" / "43" / "106.json"
    matches_file.parent.mkdir(parents=True)
    matches_file.write_text(json.dumps(_sample_matches_payload()), encoding="utf-8")

    # Simulate legacy cache_index.sqlite created before index_sources existed with a stale row
    db_path = tmp_path / INDEX_DB_FILENAME
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE matches (
                    match_id INTEGER PRIMARY KEY,
                    competition_id INTEGER,
                    season_id INTEGER,
                    competition TEXT NOT NULL,
                    season TEXT NOT NULL,
                    match_date TEXT NOT NULL,
                    home_team TEXT NOT NULL,
                    away_team TEXT NOT NULL,
                    home_score INTEGER,
                    away_score INTEGER
                )
                """
            )
            conn.execute(
                """
                INSERT INTO matches (
                    match_id, competition_id, season_id, competition, season,
                    match_date, home_team, away_team, home_score, away_score
                ) VALUES (9999, 1, 1, 'Old', '2000', '2000-01-01', 'X', 'Y', 0, 0)
                """
            )
    finally:
        conn.close()

    upgraded = search_cached_matches("", cache_dir=tmp_path)
    assert list(upgraded["match_id"]) == [1001, 1002]

    # Appending a match on disk triggers re-indexing
    updated_payload = _sample_matches_payload()
    updated_payload.append(
        {
            "match_id": 1003,
            "match_date": "2022-12-14",
            "competition": {"competition_id": 43, "competition_name": "FIFA World Cup"},
            "season": {"season_id": 106, "season_name": "2022"},
            "home_team": {"home_team_name": "France"},
            "away_team": {"away_team_name": "Morocco"},
            "home_score": 2,
            "away_score": 0,
        }
    )
    matches_file.write_text(json.dumps(updated_payload), encoding="utf-8")
    refreshed = search_cached_matches("1003", cache_dir=tmp_path)
    assert list(refreshed["match_id"]) == [1003]

    # Removing matches from the cached file purges stale rows from SQLite
    matches_file.write_text(json.dumps([_sample_matches_payload()[0]]), encoding="utf-8")
    after_prune = search_cached_matches("", cache_dir=tmp_path)
    assert list(after_prune["match_id"]) == [1001]


def test_fetch_matches_syncs_consistently_and_purges_stale_rows(
    tmp_path: Path, monkeypatch
) -> None:
    import sqlite3

    class _FakeResp:
        def __init__(self, body: list[dict]) -> None:
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps(self._body).encode("utf-8")

    # Seed a legacy DB with a stale row and no index_sources table before fetch_matches runs
    db_path = tmp_path / INDEX_DB_FILENAME
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE matches (
                    match_id INTEGER PRIMARY KEY,
                    competition_id INTEGER,
                    season_id INTEGER,
                    competition TEXT NOT NULL,
                    season TEXT NOT NULL,
                    match_date TEXT NOT NULL,
                    home_team TEXT NOT NULL,
                    away_team TEXT NOT NULL,
                    home_score INTEGER,
                    away_score INTEGER
                )
                """
            )
            conn.execute(
                """
                INSERT INTO matches (
                    match_id, competition_id, season_id, competition, season,
                    match_date, home_team, away_team, home_score, away_score
                ) VALUES (9999, 1, 1, 'Old', '2000', '2000-01-01', 'X', 'Y', 0, 0)
                """
            )
    finally:
        conn.close()

    full_payload = _sample_matches_payload()
    with patch(
        "football_match_analytics.loader.urllib.request.urlopen",
        return_value=_FakeResp(full_payload),
    ):
        fetch_matches(43, 106, cache_dir=tmp_path, force=True)

    # Legacy stale row must already be purged in SQLite
    conn = sqlite3.connect(db_path)
    try:
        indexed_ids = [r[0] for r in conn.execute("SELECT match_id FROM matches ORDER BY 1")]
    finally:
        conn.close()
    assert indexed_ids == [1001, 1002]

    # Force-refetch with fewer matches must purge removed match_id immediately
    pruned_payload = [full_payload[0]]
    with patch(
        "football_match_analytics.loader.urllib.request.urlopen",
        return_value=_FakeResp(pruned_payload),
    ):
        fetch_matches(43, 106, cache_dir=tmp_path, force=True)

    conn = sqlite3.connect(db_path)
    try:
        indexed_after = [r[0] for r in conn.execute("SELECT match_id FROM matches ORDER BY 1")]
    finally:
        conn.close()
    assert indexed_after == [1001]

    # Subsequent search must not re-parse unchanged JSON on disk (consistent stat metadata)
    monkeypatch.setattr(
        "football_match_analytics.loader.load_events_from_file",
        lambda _p: (_ for _ in ()).throw(AssertionError("should not re-read unchanged JSON")),
    )
    found = search_cached_matches("argentina", cache_dir=tmp_path)
    assert list(found["match_id"]) == [1001]


def test_search_cached_handles_unicode_casefold_and_null_metadata(tmp_path: Path) -> None:
    matches_file = tmp_path / "matches" / "7" / "27.json"
    matches_file.parent.mkdir(parents=True)
    matches_file.write_text(
        json.dumps(
            [
                {
                    "match_id": 2001,
                    "match_date": "2015-08-15",
                    "competition": {"competition_id": 7, "competition_name": "Ligue 1"},
                    "season": {"season_id": 27, "season_name": "2015/2016"},
                    "home_team": {"home_team_name": "Saint-Étienne"},
                    "away_team": {"away_team_name": "Évian Thonon Gaillard"},
                    "home_score": 2,
                    "away_score": 1,
                },
                {
                    "match_id": 2002,
                    "match_date": None,
                    "competition": {"competition_id": 7, "competition_name": None},
                    "season": {"season_id": 27, "season_name": None},
                    "home_team": {"home_team_name": None},
                    "away_team": {"away_team_name": "Lyon"},
                    "home_score": None,
                    "away_score": None,
                },
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "competitions.json").write_text(
        json.dumps(
            [
                {
                    "competition_id": 7,
                    "season_id": 27,
                    "competition_name": "Élite Ligue",
                    "season_name": None,
                    "country_name": None,
                }
            ]
        ),
        encoding="utf-8",
    )

    assert list(search_cached_matches("Saint-Étienne", cache_dir=tmp_path)["match_id"]) == [2001]
    assert list(search_cached_matches("saint-étienne", cache_dir=tmp_path)["match_id"]) == [2001]
    assert list(search_cached_matches("ÉVIAN", cache_dir=tmp_path)["match_id"]) == [2001]
    assert search_cached_matches("none", cache_dir=tmp_path).empty

    lyon = search_cached_matches("lyon", cache_dir=tmp_path).iloc[0]
    assert lyon["date"] == ""
    assert lyon["competition"] == ""
    assert lyon["season"] == ""
    assert lyon["home_team"] == ""

    assert len(search_cached_competitions("élite", cache_dir=tmp_path)) == 1
    assert search_cached_competitions("none", cache_dir=tmp_path).empty
    comp_row = search_cached_competitions("élite", cache_dir=tmp_path).iloc[0]
    assert comp_row["season"] == ""
    assert comp_row["country"] == ""


@pytest.mark.parametrize("bad_id", [0, -5])
def test_fetch_helpers_reject_non_positive_ids(tmp_path: Path, bad_id: int) -> None:
    with patch("football_match_analytics.loader.urllib.request.urlopen") as mock_open:
        with pytest.raises(ValueError, match=">= 1"):
            fetch_match_events(bad_id, cache_dir=tmp_path)
        with pytest.raises(ValueError, match=">= 1"):
            fetch_matches(bad_id, 106, cache_dir=tmp_path)
        with pytest.raises(ValueError, match=">= 1"):
            fetch_matches(43, bad_id, cache_dir=tmp_path)
        with pytest.raises(ValueError, match=">= 1"):
            fetch_competition_events(bad_id, 106, cache_dir=tmp_path)
        with pytest.raises(ValueError, match=">= 1"):
            fetch_competition_events(43, bad_id, cache_dir=tmp_path)
    mock_open.assert_not_called()


@pytest.mark.parametrize(
    "bad_rel",
    [
        "",
        "../secret.json",
        "events/../../secret.json",
        "events\\123.json",
        "C:/Windows/System32/config",
        "events/123.json?foo=1",
        "events/123.json#frag",
        "events/123 .json",
        "/events/123.json",
    ],
)
def test_fetch_json_cached_rejects_invalid_relative_paths(tmp_path: Path, bad_rel: str) -> None:
    with patch("football_match_analytics.loader.urllib.request.urlopen") as mock_open:
        with pytest.raises(ValueError, match="Invalid relative path"):
            fetch_json_cached(bad_rel, cache_dir=tmp_path)
    mock_open.assert_not_called()


def test_scan_match_files_ignores_dotfiles(tmp_path: Path) -> None:
    matches_dir = tmp_path / "matches" / "43"
    matches_dir.mkdir(parents=True)
    (matches_dir / ".tmp_partial.json").write_text("[]", encoding="utf-8")
    (matches_dir / "106.json").write_text(json.dumps(_sample_matches_payload()), encoding="utf-8")

    df = search_cached_matches("", cache_dir=tmp_path)
    assert len(df) == 2


def test_fetch_competition_events_deduplicates_match_ids(tmp_path: Path) -> None:
    dup_matches = [_sample_matches_payload()[0], _sample_matches_payload()[0]]
    requested: list[str] = []

    class _FakeResp:
        def __init__(self, body: list[dict]) -> None:
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps(self._body).encode("utf-8")

    def fake_urlopen(req, timeout=20):
        requested.append(req.full_url)
        if req.full_url.endswith("matches/43/106.json"):
            return _FakeResp(dup_matches)
        if req.full_url.endswith("events/1001.json"):
            return _FakeResp([{"id": "e1"}])
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    with patch("football_match_analytics.loader.urllib.request.urlopen", side_effect=fake_urlopen):
        summary = fetch_competition_events(43, 106, cache_dir=tmp_path, max_workers=2)

    assert summary["total_matches"] == 1
    assert summary["fetched"] == 1
    assert sum(1 for u in requested if u.endswith("events/1001.json")) == 1


@pytest.mark.parametrize("bad_limit", [0, -1])
def test_search_cached_matches_rejects_non_positive_limit(tmp_path: Path, bad_limit: int) -> None:
    with pytest.raises(ValueError, match="limit must be >= 1"):
        search_cached_matches("Argentina", cache_dir=tmp_path, limit=bad_limit)


def test_corrupt_sqlite_index_rebuilds_automatically(tmp_path: Path) -> None:
    from football_match_analytics.loader import sync_cache_index

    matches_file = tmp_path / "matches" / "43" / "106.json"
    matches_file.parent.mkdir(parents=True)
    matches_file.write_text(json.dumps(_sample_matches_payload()), encoding="utf-8")

    db_path = tmp_path / INDEX_DB_FILENAME
    db_path.write_bytes(b"corrupted sqlite bytes")

    found = search_cached_matches("argentina", cache_dir=tmp_path)
    assert list(found["match_id"]) == [1001]

    # Corrupt again and verify sync_cache_index also self-heals
    db_path.write_bytes(b"not a database")
    sync_cache_index(tmp_path)
    assert list(search_cached_matches("croatia", cache_dir=tmp_path)["match_id"]) == [1002]

    # Corrupt index with no cached matches returns an empty DataFrame cleanly
    matches_file.unlink()
    db_path.write_bytes(b"corrupted sqlite bytes")
    assert search_cached_matches("argentina", cache_dir=tmp_path).empty


def test_load_and_fetch_reject_non_dict_json_items(tmp_path: Path) -> None:
    for payload in ("[1, 2]", "[null]"):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match="objects"):
            load_events_from_file(bad_file)

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return b"[1, 2]"

    with patch("football_match_analytics.loader.urllib.request.urlopen", return_value=_FakeResp()):
        with pytest.raises(ValueError, match="objects"):
            fetch_json_cached("events/555.json", cache_dir=tmp_path)
    assert not (tmp_path / "events" / "555.json").exists()


def test_locked_sqlite_index_is_not_deleted(tmp_path: Path, monkeypatch) -> None:
    import sqlite3

    from football_match_analytics.loader import sync_cache_index

    db_path = tmp_path / INDEX_DB_FILENAME
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE sentinel (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    def raise_locked(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("football_match_analytics.loader._sync_cache_index_conn", raise_locked)
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        search_cached_matches("argentina", cache_dir=tmp_path)
    assert db_path.is_file()

    with pytest.raises(sqlite3.OperationalError, match="locked"):
        sync_cache_index(tmp_path)
    assert db_path.is_file()
