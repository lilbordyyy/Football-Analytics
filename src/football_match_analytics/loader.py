"""Cached StatsBomb Open Data JSON loader using stdlib urllib."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

STATSBOMB_BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
INDEX_DB_FILENAME = "cache_index.sqlite"


def load_events_from_file(path: Path | str) -> list[dict[str, Any]]:
    """Load and validate a StatsBomb JSON array from disk."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"JSON file not found: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected a non-empty JSON list in {file_path}")
    return data


def _write_json_atomic(path: Path, data: list[dict[str, Any]]) -> None:
    """Atomically write JSON to disk using a temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def fetch_json_cached(
    relative_path: str,
    cache_dir: Path | str = Path("data/raw"),
    force: bool = False,
    timeout: int = 20,
) -> list[dict[str, Any]]:
    """Fetch a StatsBomb Open Data JSON file and cache it locally."""
    rel = relative_path.lstrip("/")
    target = Path(cache_dir) / rel
    if target.is_file() and not force:
        return load_events_from_file(target)

    url = f"{STATSBOMB_BASE_URL}/{rel}"
    req = urllib.request.Request(url, headers={"User-Agent": "football-match-analytics/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read().decode("utf-8")

    data = json.loads(payload)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected a non-empty JSON list from {url}")
    _write_json_atomic(target, data)
    return data


def fetch_competitions(
    cache_dir: Path | str = Path("data/raw"),
    force: bool = False,
) -> list[dict[str, Any]]:
    """Fetch StatsBomb Open Data competitions list."""
    return fetch_json_cached("competitions.json", cache_dir=cache_dir, force=force)


def fetch_matches(
    competition_id: int,
    season_id: int,
    cache_dir: Path | str = Path("data/raw"),
    force: bool = False,
) -> list[dict[str, Any]]:
    """Fetch matches for a StatsBomb competition and season."""
    matches = fetch_json_cached(
        f"matches/{competition_id}/{season_id}.json",
        cache_dir=cache_dir,
        force=force,
    )
    _upsert_matches_index(cache_dir, matches)
    return matches


def fetch_match_events(
    match_id: int,
    cache_dir: Path | str = Path("data/raw"),
    force: bool = False,
) -> list[dict[str, Any]]:
    """Fetch events JSON for a StatsBomb match ID."""
    return fetch_json_cached(f"events/{match_id}.json", cache_dir=cache_dir, force=force)


def _index_db_path(cache_dir: Path | str) -> Path:
    return Path(cache_dir) / INDEX_DB_FILENAME


def _ensure_index_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS matches (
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


def _extract_match_row(match: dict[str, Any]) -> tuple[Any, ...] | None:
    match_id = match.get("match_id")
    if match_id is None:
        return None
    comp = match.get("competition") or {}
    season = match.get("season") or {}
    home = match.get("home_team") or {}
    away = match.get("away_team") or {}
    return (
        int(match_id),
        comp.get("competition_id") if isinstance(comp, dict) else None,
        season.get("season_id") if isinstance(season, dict) else None,
        str(comp.get("competition_name", "") if isinstance(comp, dict) else comp),
        str(season.get("season_name", "") if isinstance(season, dict) else season),
        str(match.get("match_date", "")),
        str(home.get("home_team_name", "") if isinstance(home, dict) else home),
        str(away.get("away_team_name", "") if isinstance(away, dict) else away),
        match.get("home_score"),
        match.get("away_score"),
    )


def _upsert_matches_index(cache_dir: Path | str, matches: list[dict[str, Any]]) -> Path:
    """Persist StatsBomb match metadata rows into the local SQLite index."""
    db_path = _index_db_path(cache_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [row for row in (_extract_match_row(m) for m in matches) if row is not None]
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            _ensure_index_schema(conn)
            if rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO matches (
                        match_id, competition_id, season_id, competition, season,
                        match_date, home_team, away_team, home_score, away_score
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
    finally:
        conn.close()
    return db_path


def sync_cache_index(cache_dir: Path | str = Path("data/raw")) -> Path:
    """Rebuild/update the SQLite match index from cached matches/*/*.json files."""
    base = Path(cache_dir)
    matches_dir = base / "matches"
    all_matches: list[dict[str, Any]] = []
    if matches_dir.is_dir():
        for json_file in sorted(matches_dir.glob("*/*.json")):
            all_matches.extend(load_events_from_file(json_file))
    return _upsert_matches_index(base, all_matches)


def fetch_competition_events(
    competition_id: int,
    season_id: int,
    cache_dir: Path | str = Path("data/raw"),
    max_workers: int = 4,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch all match event JSONs for a competition season in parallel."""
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")

    base = Path(cache_dir)
    matches = fetch_matches(competition_id, season_id, cache_dir=base, force=force)
    match_ids = [int(m["match_id"]) for m in matches if m.get("match_id") is not None]

    to_fetch: list[int] = []
    skipped = 0
    for mid in match_ids:
        target = base / "events" / f"{mid}.json"
        if target.is_file() and not force:
            skipped += 1
        else:
            to_fetch.append(mid)

    fetched = 0
    if to_fetch:
        workers = min(max_workers, len(to_fetch))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(fetch_match_events, mid, base, force): mid for mid in to_fetch
            }
            for fut in as_completed(futures):
                fut.result()
                fetched += 1

    index_path = _index_db_path(base)
    return {
        "competition_id": competition_id,
        "season_id": season_id,
        "total_matches": len(match_ids),
        "fetched": fetched,
        "skipped": skipped,
        "cache_dir": str(base),
        "index_path": str(index_path),
    }


def search_cached_matches(
    query: str,
    cache_dir: Path | str = Path("data/raw"),
    limit: int | None = None,
) -> pd.DataFrame:
    """Search cached StatsBomb matches by team, competition, season, or match_id."""
    columns = [
        "match_id",
        "date",
        "competition",
        "season",
        "home_team",
        "away_team",
        "score",
        "cached",
    ]
    base = Path(cache_dir)
    db_path = sync_cache_index(base)
    if not db_path.is_file():
        return pd.DataFrame(columns=columns)

    needle = query.strip().lower()
    sql = """
        SELECT match_id, match_date, competition, season,
               home_team, away_team, home_score, away_score
        FROM matches
    """
    params: list[Any] = []
    if needle:
        sql += """
            WHERE instr(lower(competition), ?) > 0
               OR instr(lower(season), ?) > 0
               OR instr(lower(home_team), ?) > 0
               OR instr(lower(away_team), ?) > 0
               OR instr(CAST(match_id AS TEXT), ?) > 0
        """
        params.extend([needle] * 5)
    sql += " ORDER BY match_date DESC, match_id ASC"
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params.append(int(limit))

    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    records: list[dict[str, Any]] = []
    for match_id, match_date, comp, season, home, away, h_score, a_score in rows:
        score = f"{h_score} - {a_score}" if h_score is not None and a_score is not None else ""
        is_cached = (base / "events" / f"{match_id}.json").is_file()
        records.append(
            {
                "match_id": match_id,
                "date": match_date,
                "competition": comp,
                "season": season,
                "home_team": home,
                "away_team": away,
                "score": score,
                "cached": is_cached,
            }
        )
    return pd.DataFrame(records, columns=columns)


def search_cached_competitions(
    query: str,
    cache_dir: Path | str = Path("data/raw"),
) -> pd.DataFrame:
    """Search cached competitions.json by competition, season, or country name."""
    columns = ["competition_id", "season_id", "competition", "season", "country"]
    comp_file = Path(cache_dir) / "competitions.json"
    if not comp_file.is_file():
        return pd.DataFrame(columns=columns)

    competitions = load_events_from_file(comp_file)
    needle = query.strip().lower()
    records: list[dict[str, Any]] = []
    for item in competitions:
        comp_name = str(item.get("competition_name", ""))
        season_name = str(item.get("season_name", ""))
        country_name = str(item.get("country_name", ""))
        haystack = f"{comp_name} {season_name} {country_name}".lower()
        if not needle or needle in haystack:
            records.append(
                {
                    "competition_id": item.get("competition_id"),
                    "season_id": item.get("season_id"),
                    "competition": comp_name,
                    "season": season_name,
                    "country": country_name,
                }
            )
    return pd.DataFrame(records, columns=columns)
