"""Cached StatsBomb Open Data JSON loader using stdlib urllib."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

STATSBOMB_BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
INDEX_DB_FILENAME = "cache_index.sqlite"
_SQLITE_INT64_MAX = (1 << 63) - 1


def _safe_text(value: Any) -> str:
    return "" if value is None else str(value)


def _casefold_text(value: Any) -> str:
    return "" if value is None else str(value).casefold()


def _require_positive_id(name: str, value: int) -> None:
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be >= 1")


def _validate_json_records(data: Any, source: str) -> list[dict[str, Any]]:
    if (
        not isinstance(data, list)
        or not data
        or not all(isinstance(item, dict) for item in data)
    ):
        raise ValueError(f"Expected a non-empty JSON list of objects in {source}")
    return data


def load_events_from_file(path: Path | str) -> list[dict[str, Any]]:
    """Load and validate a StatsBomb JSON array from disk."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"JSON file not found: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    return _validate_json_records(data, str(file_path))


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


def _validate_relative_path(relative_path: str) -> str:
    """Validate relative_path as a strict relative POSIX path."""
    if not relative_path or any(ch.isspace() for ch in relative_path):
        raise ValueError(f"Invalid relative path: {relative_path!r}")
    if "\\" in relative_path or "?" in relative_path or "#" in relative_path:
        raise ValueError(f"Invalid relative path: {relative_path!r}")
    if ":" in relative_path or re.match(r"^[A-Za-z]:", relative_path):
        raise ValueError(f"Invalid relative path: {relative_path!r}")
    posix = PurePosixPath(relative_path)
    if posix.is_absolute() or ".." in posix.parts or not posix.parts:
        raise ValueError(f"Invalid relative path: {relative_path!r}")
    rel = posix.as_posix()
    if rel in ("", "."):
        raise ValueError(f"Invalid relative path: {relative_path!r}")
    return rel


def fetch_json_cached(
    relative_path: str,
    cache_dir: Path | str = Path("data/raw"),
    force: bool = False,
    timeout: int = 20,
) -> list[dict[str, Any]]:
    """Fetch a StatsBomb Open Data JSON file and cache it locally."""
    rel = _validate_relative_path(relative_path)
    base = Path(cache_dir).resolve()
    target = (base / rel).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"Cache path escapes cache_dir: {relative_path!r}")
    if target.is_file() and not force:
        return load_events_from_file(target)

    url = f"{STATSBOMB_BASE_URL}/{rel}"
    req = urllib.request.Request(url, headers={"User-Agent": "football-analytics/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = resp.read().decode("utf-8")

    data = _validate_json_records(json.loads(payload), url)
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
    _require_positive_id("competition_id", competition_id)
    _require_positive_id("season_id", season_id)
    rel_path = f"matches/{competition_id}/{season_id}.json"
    matches = fetch_json_cached(
        rel_path,
        cache_dir=cache_dir,
        force=force,
    )
    source_file = Path(cache_dir) / rel_path
    if source_file.is_file():
        sync_cache_index(
            cache_dir,
            preloaded={f"{competition_id}/{season_id}.json": matches},
        )
    else:
        _upsert_matches_index(cache_dir, matches)
    return matches


def fetch_match_events(
    match_id: int,
    cache_dir: Path | str = Path("data/raw"),
    force: bool = False,
) -> list[dict[str, Any]]:
    """Fetch events JSON for a StatsBomb match ID."""
    _require_positive_id("match_id", match_id)
    return fetch_json_cached(f"events/{match_id}.json", cache_dir=cache_dir, force=force)


def _index_db_path(cache_dir: Path | str) -> Path:
    return Path(cache_dir) / INDEX_DB_FILENAME


def _is_corrupt_db_error(exc: sqlite3.DatabaseError) -> bool:
    """Return False for transient lock/busy/readonly OperationalErrors."""
    if isinstance(exc, sqlite3.OperationalError):
        msg = str(exc).casefold()
        if any(token in msg for token in ("locked", "busy", "readonly", "read-only")):
            return False
    return True


def _reset_index_db(db_path: Path) -> None:
    """Remove a corrupted SQLite cache index and any journal/WAL sidecars."""
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)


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
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS index_sources (
            rel_path TEXT PRIMARY KEY,
            mtime_ns INTEGER NOT NULL,
            size INTEGER NOT NULL,
            ino INTEGER NOT NULL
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
        _safe_text(comp.get("competition_name") if isinstance(comp, dict) else comp),
        _safe_text(season.get("season_name") if isinstance(season, dict) else season),
        _safe_text(match.get("match_date")),
        _safe_text(home.get("home_team_name") if isinstance(home, dict) else home),
        _safe_text(away.get("away_team_name") if isinstance(away, dict) else away),
        match.get("home_score"),
        match.get("away_score"),
    )


def _upsert_matches_index(
    cache_dir: Path | str,
    matches: list[dict[str, Any]],
    source_entry: tuple[str, Path] | None = None,
) -> Path:
    """Persist StatsBomb match metadata rows into the local SQLite index."""
    db_path = _index_db_path(cache_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [row for row in (_extract_match_row(m) for m in matches) if row is not None]
    source_row: tuple[str, int, int, int] | None = None
    if source_entry is not None:
        rel_key, source_file = source_entry
        if source_file.is_file():
            st = source_file.stat()
            source_row = (rel_key, st.st_mtime_ns, st.st_size, st.st_ino & _SQLITE_INT64_MAX)
    for attempt in range(2):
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
                if source_row is not None:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO index_sources (rel_path, mtime_ns, size, ino)
                        VALUES (?, ?, ?, ?)
                        """,
                        source_row,
                    )
            return db_path
        except sqlite3.DatabaseError as exc:
            conn.close()
            if attempt == 0 and _is_corrupt_db_error(exc):
                _reset_index_db(db_path)
                continue
            raise
        finally:
            conn.close()
    return db_path


def _scan_match_files(base: Path) -> dict[str, tuple[Path, int, int, int]]:
    """Collect stat metadata for cached matches/*/*.json files without parsing JSON."""
    matches_dir = base / "matches"
    if not matches_dir.is_dir():
        return {}
    found: dict[str, tuple[Path, int, int, int]] = {}
    with os.scandir(matches_dir) as comp_it:
        for comp_entry in comp_it:
            if not comp_entry.is_dir():
                continue
            comp_name = comp_entry.name
            with os.scandir(comp_entry.path) as season_it:
                for season_entry in season_it:
                    if (
                        season_entry.name.startswith(".")
                        or not season_entry.name.endswith(".json")
                        or not season_entry.is_file()
                    ):
                        continue
                    st = os.stat(season_entry.path)
                    rel_key = f"{comp_name}/{season_entry.name}"
                    found[rel_key] = (
                        Path(season_entry.path),
                        st.st_mtime_ns,
                        st.st_size,
                        st.st_ino & _SQLITE_INT64_MAX,
                    )
    return found


def _sync_cache_index_conn(
    conn: sqlite3.Connection,
    base: Path,
    preloaded: dict[str, list[dict[str, Any]]] | None = None,
) -> None:
    """Incrementally sync cached matches/*/*.json files into an open SQLite connection."""
    disk_files = _scan_match_files(base)
    recorded: dict[str, tuple[int, int, int]] | None = None
    try:
        conn.execute("SELECT 1 FROM matches LIMIT 0")
        recorded = {
            rel_path: (mtime_ns, size, ino)
            for rel_path, mtime_ns, size, ino in conn.execute(
                "SELECT rel_path, mtime_ns, size, ino FROM index_sources"
            )
        }
    except sqlite3.OperationalError as exc:
        if not _is_corrupt_db_error(exc):
            raise
        recorded = None

    if recorded is not None:
        if len(recorded) == len(disk_files) and all(
            recorded.get(rel_key) == (mt, sz, ino)
            for rel_key, (_, mt, sz, ino) in disk_files.items()
        ):
            return

    removed = set(recorded) - set(disk_files) if recorded is not None else set()
    changed = (
        any(
            rel_key in recorded and recorded[rel_key] != (mt, sz, ino)
            for rel_key, (_, mt, sz, ino) in disk_files.items()
        )
        if recorded is not None
        else False
    )
    full_rebuild = (recorded is None) or bool(removed) or changed
    if full_rebuild:
        keys_to_load = sorted(disk_files)
    else:
        keys_to_load = sorted(rel_key for rel_key in disk_files if rel_key not in recorded)

    rows_to_upsert: list[tuple[Any, ...]] = []
    source_rows: list[tuple[str, int, int, int]] = []
    for rel_key in keys_to_load:
        file_path, mt, sz, ino = disk_files[rel_key]
        match_items = (
            preloaded[rel_key]
            if preloaded is not None and rel_key in preloaded
            else load_events_from_file(file_path)
        )
        for match in match_items:
            row = _extract_match_row(match)
            if row is not None:
                rows_to_upsert.append(row)
        source_rows.append((rel_key, mt, sz, ino))

    with conn:
        _ensure_index_schema(conn)
        if full_rebuild:
            conn.execute("DELETE FROM matches")
            conn.execute("DELETE FROM index_sources")
        if rows_to_upsert:
            conn.executemany(
                """
                INSERT OR REPLACE INTO matches (
                    match_id, competition_id, season_id, competition, season,
                    match_date, home_team, away_team, home_score, away_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_upsert,
            )
        if source_rows:
            conn.executemany(
                """
                INSERT OR REPLACE INTO index_sources (rel_path, mtime_ns, size, ino)
                VALUES (?, ?, ?, ?)
                """,
                source_rows,
            )


def sync_cache_index(
    cache_dir: Path | str = Path("data/raw"),
    preloaded: dict[str, list[dict[str, Any]]] | None = None,
) -> Path:
    """Rebuild/update the SQLite match index from cached matches/*/*.json files."""
    base = Path(cache_dir)
    db_path = _index_db_path(base)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(2):
        conn = sqlite3.connect(db_path)
        try:
            _sync_cache_index_conn(conn, base, preloaded=preloaded)
            return db_path
        except sqlite3.DatabaseError as exc:
            conn.close()
            if attempt == 0 and _is_corrupt_db_error(exc):
                _reset_index_db(db_path)
                continue
            raise
        finally:
            conn.close()
    return db_path


def load_cached_competition_shots(
    competition_id: int, season_id: int, cache_dir: Path | str = Path("data/raw")
) -> pd.DataFrame:
    """Read only the matches listed in the season cache, without fetching or indexing."""
    import pandas as pd

    from .events import extract_shots

    _require_positive_id("competition_id", competition_id)
    _require_positive_id("season_id", season_id)
    base = Path(cache_dir)
    season = base / "matches" / str(competition_id) / f"{season_id}.json"
    try:
        matches = load_events_from_file(season)
        ids = set()
        for match in matches:
            mid = match.get("match_id")
            if not isinstance(mid, int) or isinstance(mid, bool) or mid < 1:
                raise ValueError(f"Invalid match_id in {season}")
            ids.add(mid)

        frames = []
        for mid in sorted(ids):
            events = load_events_from_file(base / "events" / f"{mid}.json")
            frames.append(extract_shots(events).assign(match_id=mid))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{exc}. Run `fma fetch-competition --competition-id {competition_id} "
            f"--season-id {season_id} --cache-dir \"{base}\"` first."
        ) from exc
    return pd.concat(frames, ignore_index=True)


def fetch_competition_events(
    competition_id: int,
    season_id: int,
    cache_dir: Path | str = Path("data/raw"),
    max_workers: int = 4,
    force: bool = False,
) -> dict[str, Any]:
    """Fetch all match event JSONs for a competition season in parallel."""
    _require_positive_id("competition_id", competition_id)
    _require_positive_id("season_id", season_id)
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")

    base = Path(cache_dir)
    matches = fetch_matches(competition_id, season_id, cache_dir=base, force=force)
    match_ids = list(
        dict.fromkeys(int(m["match_id"]) for m in matches if m.get("match_id") is not None)
    )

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
            try:
                for fut in as_completed(futures):
                    fut.result()
                    fetched += 1
            except BaseException:
                for pending in futures:
                    if not pending.done():
                        pending.cancel()
                raise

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
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1")
    import pandas as pd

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
    db_path = _index_db_path(base)
    matches_dir = base / "matches"
    if not db_path.is_file() and not matches_dir.is_dir():
        return pd.DataFrame(columns=columns)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    needle = query.strip().casefold()
    sql = """
        SELECT match_id, match_date, competition, season,
               home_team, away_team, home_score, away_score
        FROM matches
    """
    params: list[Any] = []
    if needle:
        sql += """
            WHERE instr(py_casefold(competition), ?) > 0
               OR instr(py_casefold(season), ?) > 0
               OR instr(py_casefold(home_team), ?) > 0
               OR instr(py_casefold(away_team), ?) > 0
               OR instr(CAST(match_id AS TEXT), ?) > 0
        """
        params.extend([needle] * 5)
    sql += " ORDER BY match_date DESC, match_id ASC"
    if limit is not None and limit > 0:
        sql += " LIMIT ?"
        params.append(int(limit))

    rows: list[tuple[Any, ...]] = []
    for attempt in range(2):
        conn = sqlite3.connect(db_path)
        try:
            conn.create_function("py_casefold", 1, _casefold_text)
            _sync_cache_index_conn(conn, base)
            rows = conn.execute(sql, params).fetchall()
            break
        except sqlite3.DatabaseError as exc:
            conn.close()
            if attempt == 0 and _is_corrupt_db_error(exc):
                _reset_index_db(db_path)
                continue
            raise
        finally:
            conn.close()

    events_dir = base / "events"
    records: list[dict[str, Any]] = []
    for match_id, match_date, comp, season, home, away, h_score, a_score in rows:
        score = f"{h_score} - {a_score}" if h_score is not None and a_score is not None else ""
        is_cached = (events_dir / f"{match_id}.json").is_file()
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
    import pandas as pd

    columns = ["competition_id", "season_id", "competition", "season", "country"]
    comp_file = Path(cache_dir) / "competitions.json"
    if not comp_file.is_file():
        return pd.DataFrame(columns=columns)

    competitions = load_events_from_file(comp_file)
    needle = query.strip().casefold()
    records: list[dict[str, Any]] = []
    for item in competitions:
        comp_name = _safe_text(item.get("competition_name"))
        season_name = _safe_text(item.get("season_name"))
        country_name = _safe_text(item.get("country_name"))
        haystack = f"{comp_name} {season_name} {country_name}".casefold()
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
