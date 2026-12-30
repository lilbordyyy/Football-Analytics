"""Cached StatsBomb Open Data JSON loader using stdlib urllib."""

from __future__ import annotations

import json
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

STATSBOMB_BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"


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
    return fetch_json_cached(
        f"matches/{competition_id}/{season_id}.json",
        cache_dir=cache_dir,
        force=force,
    )


def fetch_match_events(
    match_id: int,
    cache_dir: Path | str = Path("data/raw"),
    force: bool = False,
) -> list[dict[str, Any]]:
    """Fetch events JSON for a StatsBomb match ID."""
    return fetch_json_cached(f"events/{match_id}.json", cache_dir=cache_dir, force=force)
