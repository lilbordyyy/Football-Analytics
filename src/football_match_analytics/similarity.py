"""Per-player feature vectors and cosine-similarity ranking."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_match_analytics.events import (
    _is_progressive,
    _parse_xy,
    _safe_float,
    _safe_int,
    _safe_name,
    extract_passes,
    extract_shots,
)
from football_match_analytics.loader import INDEX_DB_FILENAME, load_events_from_file

_DEFAULT_EXTRACT_SHOTS = extract_shots
_DEFAULT_EXTRACT_PASSES = extract_passes

FEATURE_COLUMNS = [
    "shots_per90",
    "xg_per90",
    "progressive_passes_per90",
    "pass_accuracy",
]


def load_events_source(source: str | Path | None = None) -> list[list[dict[str, Any]]]:
    """Load one events JSON file or all JSON files from a directory as per-match lists."""
    if source is None:
        source = Path("data/raw/events")
    path = Path(source)
    if path.is_file():
        return [load_events_from_file(path)]

    if path.is_dir():
        events_dir = path / "events"
        if events_dir.is_dir():
            search_root = events_dir
        elif (
            (path / "matches").is_dir()
            or (path / "competitions.json").is_file()
            or (path / INDEX_DB_FILENAME).is_file()
        ):
            raise ValueError(f"No event JSON files found in {path}")
        else:
            search_root = path
        files = sorted(
            event_file
            for event_file in search_root.rglob("*.json")
            if event_file.is_file()
            and not any(part.startswith(".") for part in event_file.relative_to(search_root).parts)
        )
        if not files:
            raise ValueError(f"No event JSON files found in {path}")
        return [load_events_from_file(event_file) for event_file in files]

    raise FileNotFoundError(f"Events source not found: {path}")


def _estimate_match_minutes(
    events: list[dict[str, Any]],
    active_players: set[str],
) -> dict[str, float]:
    """Estimate minutes played per player for a single match (excluding shootouts)."""
    non_shootout_mins = [
        _safe_int(ev.get("minute"), 0)
        for ev in events
        if _safe_int(ev.get("period"), 1) != 5 and ev.get("minute") is not None
    ]
    match_duration = float(max(max(non_shootout_mins, default=90), 90))

    starters: set[str] = set()
    sub_on: dict[str, float] = {}
    sub_off: dict[str, float] = {}

    for ev in events:
        if _safe_int(ev.get("period"), 1) == 5:
            continue
        ev_type_obj = ev.get("type")
        if not isinstance(ev_type_obj, dict):
            continue
        ev_type = ev_type_obj.get("name")
        if ev_type == "Starting XI":
            for item in (ev.get("tactics") or {}).get("lineup") or []:
                if not isinstance(item, dict):
                    continue
                name = (item.get("player") or {}).get("name")
                if name:
                    starters.add(str(name))
        elif ev_type == "Substitution":
            minute = _safe_float(ev.get("minute"), 0.0)
            out_name = (ev.get("player") or {}).get("name")
            in_name = ((ev.get("substitution") or {}).get("replacement") or {}).get("name")
            if out_name:
                sub_off[str(out_name)] = min(match_duration, minute)
            if in_name:
                sub_on[str(in_name)] = min(match_duration, minute)

    minutes_by_player: dict[str, float] = {}
    for player in active_players | starters | set(sub_on) | set(sub_off):
        if player in starters or player in sub_on or player in sub_off:
            start = 0.0 if player in starters else sub_on.get(player, 0.0)
            end = sub_off.get(player, match_duration)
            played = max(1.0, end - start)
        else:
            played = match_duration
        minutes_by_player[player] = played
    return minutes_by_player


def _extract_lineup_teams(events: list[dict[str, Any]]) -> dict[str, str]:
    """Map players from Starting XI and Substitution events to their team name."""
    teams: dict[str, str] = {}
    for ev in events:
        if _safe_int(ev.get("period"), 1) == 5:
            continue
        team_name = (ev.get("team") or {}).get("name")
        if not team_name:
            continue
        ev_type_obj = ev.get("type")
        if not isinstance(ev_type_obj, dict):
            continue
        ev_type = ev_type_obj.get("name")
        if ev_type == "Starting XI":
            for item in (ev.get("tactics") or {}).get("lineup") or []:
                if not isinstance(item, dict):
                    continue
                name = (item.get("player") or {}).get("name")
                if name:
                    teams[str(name)] = str(team_name)
        elif ev_type == "Substitution":
            out_name = (ev.get("player") or {}).get("name")
            in_name = ((ev.get("substitution") or {}).get("replacement") or {}).get("name")
            if out_name:
                teams[str(out_name)] = str(team_name)
            if in_name:
                teams[str(in_name)] = str(team_name)
    return teams


def _accumulate_match_fast(
    match_events: list[dict[str, Any]],
    totals: dict[str, dict[str, Any]],
    team_counts: dict[str, Counter[str]],
) -> None:
    """Single-pass per-match aggregation avoiding intermediate DataFrames and iterrows."""
    max_minute = 90
    starters: set[str] = set()
    sub_on_raw: dict[str, float] = {}
    sub_off_raw: dict[str, float] = {}
    lineup_teams: dict[str, str] = {}
    active_players: set[str] = set()

    shot_stats: dict[str, list[Any]] = {}
    shot_team_counts: dict[str, Counter[str]] = {}
    pass_stats: dict[str, list[int]] = {}
    pass_team_counts: dict[str, Counter[str]] = {}

    for ev in match_events:
        period = _safe_int(ev.get("period"), 1)
        is_non_shootout = period != 5
        if is_non_shootout:
            minute_val = ev.get("minute")
            if minute_val is not None:
                m_int = _safe_int(minute_val, 0)
                if m_int > max_minute:
                    max_minute = m_int

        ev_type_obj = ev.get("type")
        if not isinstance(ev_type_obj, dict):
            continue
        ev_type = ev_type_obj.get("name")

        if ev_type == "Pass":
            xy = _parse_xy(ev.get("location"))
            p = ev.get("pass") or {}
            end_xy = _parse_xy(p.get("end_location"))
            if xy is None or end_xy is None:
                continue
            name = _safe_name(ev.get("player"), "Unknown")
            team = _safe_name(ev.get("team"), "Unknown")
            active_players.add(name)
            completed = p.get("outcome") is None
            prog = (
                1
                if completed and _is_progressive(xy[0], xy[1], end_xy[0], end_xy[1])
                else 0
            )
            ps = pass_stats.get(name)
            if ps is None:
                pass_stats[name] = [1, 1 if completed else 0, prog]
            else:
                ps[0] += 1
                if completed:
                    ps[1] += 1
                    ps[2] += prog
            ptc = pass_team_counts.get(name)
            if ptc is None:
                pass_team_counts[name] = Counter({team: 1})
            else:
                ptc[team] += 1
        elif ev_type == "Shot":
            xy = _parse_xy(ev.get("location"))
            if xy is None:
                continue
            if period == 5:
                continue
            shot = ev.get("shot") or {}
            name = _safe_name(ev.get("player"), "Unknown")
            team = _safe_name(ev.get("team"), "Unknown")
            active_players.add(name)
            xg_val = _safe_float(shot.get("statsbomb_xg"), 0.0)
            ss = shot_stats.get(name)
            if ss is None:
                shot_stats[name] = [1, xg_val]
            else:
                ss[0] += 1
                ss[1] += xg_val
            stc = shot_team_counts.get(name)
            if stc is None:
                shot_team_counts[name] = Counter({team: 1})
            else:
                stc[team] += 1
        elif ev_type == "Starting XI" and is_non_shootout:
            team_name = (ev.get("team") or {}).get("name")
            for item in (ev.get("tactics") or {}).get("lineup") or []:
                if not isinstance(item, dict):
                    continue
                pname = (item.get("player") or {}).get("name")
                if pname:
                    pstr = str(pname)
                    starters.add(pstr)
                    if team_name:
                        lineup_teams[pstr] = str(team_name)
        elif ev_type == "Substitution" and is_non_shootout:
            minute = _safe_float(ev.get("minute"), 0.0)
            team_name = (ev.get("team") or {}).get("name")
            out_name = (ev.get("player") or {}).get("name")
            in_name = ((ev.get("substitution") or {}).get("replacement") or {}).get("name")
            if out_name:
                ostr = str(out_name)
                sub_off_raw[ostr] = minute
                if team_name:
                    lineup_teams[ostr] = str(team_name)
            if in_name:
                istr = str(in_name)
                sub_on_raw[istr] = minute
                if team_name:
                    lineup_teams[istr] = str(team_name)

    match_duration = float(max_minute)
    for player in active_players | starters | set(sub_on_raw) | set(sub_off_raw):
        if player in starters or player in sub_on_raw or player in sub_off_raw:
            start = (
                0.0
                if player in starters
                else (min(match_duration, sub_on_raw[player]) if player in sub_on_raw else 0.0)
            )
            end = (
                min(match_duration, sub_off_raw[player])
                if player in sub_off_raw
                else match_duration
            )
            played = max(1.0, end - start)
        else:
            played = match_duration
        stat = totals.get(player)
        if stat is None:
            stat = {
                "minutes": 0.0,
                "shots": 0,
                "xg": 0.0,
                "passes": 0,
                "completed": 0,
                "prog": 0,
            }
            totals[player] = stat
        stat["minutes"] += played
        tc = team_counts.get(player)
        if tc is None:
            tc = Counter()
            team_counts[player] = tc
        lteam = lineup_teams.get(player)
        if lteam is not None:
            tc[lteam] += 1

    for name, (scount, sxg) in shot_stats.items():
        stat = totals[name]
        stat["shots"] += scount
        stat["xg"] += sxg
        team_counts[name].update(shot_team_counts[name])

    for name, (pcount, ccount, progcount) in pass_stats.items():
        stat = totals[name]
        stat["passes"] += pcount
        stat["completed"] += ccount
        stat["prog"] += progcount
        team_counts[name].update(pass_team_counts[name])


def build_player_feature_vectors(
    events_or_matches: list[dict[str, Any]] | list[list[dict[str, Any]]],
    min_minutes: float = 0.0,
) -> pd.DataFrame:
    """Build per-90 player feature vectors from one match or a list of matches."""
    if not math.isfinite(min_minutes) or min_minutes < 0.0:
        raise ValueError("min_minutes must be finite and non-negative")
    if not events_or_matches:
        return pd.DataFrame(columns=["player", "team", "minutes", *FEATURE_COLUMNS])

    if isinstance(events_or_matches[0], dict):
        matches: list[list[dict[str, Any]]] = [events_or_matches]  # type: ignore[list-item]
    else:
        matches = events_or_matches  # type: ignore[assignment]

    totals: dict[str, dict[str, Any]] = {}
    team_counts: dict[str, Counter[str]] = {}
    use_fast_path = (
        extract_shots is _DEFAULT_EXTRACT_SHOTS and extract_passes is _DEFAULT_EXTRACT_PASSES
    )

    for match_events in matches:
        if use_fast_path:
            _accumulate_match_fast(match_events, totals, team_counts)
            continue

        shots = extract_shots(match_events)
        passes = extract_passes(match_events)
        if "period" in shots.columns:
            shots = shots.loc[~shots["period"].eq(5).fillna(False)]
        if "is_shootout" in shots.columns:
            shots = shots.loc[~shots["is_shootout"].eq(True).fillna(False)]

        active_players = set(shots["player"].astype(str)) | set(passes["player"].astype(str))
        minutes_map = _estimate_match_minutes(match_events, active_players)
        lineup_teams = _extract_lineup_teams(match_events)

        for player, played_minutes in minutes_map.items():
            totals.setdefault(
                player,
                {"minutes": 0.0, "shots": 0, "xg": 0.0, "passes": 0, "completed": 0, "prog": 0},
            )
            totals[player]["minutes"] += played_minutes
            team_counts.setdefault(player, Counter())
            if player in lineup_teams:
                team_counts[player][lineup_teams[player]] += 1

        if not shots.empty:
            for player_val, team_val, xg_raw in zip(
                shots["player"], shots["team"], shots["statsbomb_xg"], strict=False
            ):
                name = str(player_val)
                team = str(team_val)
                totals[name]["shots"] += 1
                xg_val = float(xg_raw) if pd.notna(xg_raw) else 0.0
                totals[name]["xg"] += xg_val
                team_counts[name][team] += 1

        if not passes.empty:
            for player_val, team_val, comp_val, prog_val in zip(
                passes["player"],
                passes["team"],
                passes["completed"],
                passes["progressive"],
                strict=False,
            ):
                name = str(player_val)
                team = str(team_val)
                totals[name]["passes"] += 1
                totals[name]["completed"] += int(bool(comp_val))
                totals[name]["prog"] += int(bool(prog_val))
                team_counts[name][team] += 1

    rows: list[dict[str, Any]] = []
    for name in sorted(totals):
        stat = totals[name]
        mins = float(stat["minutes"])
        if mins <= 0.0 or mins < min_minutes:
            continue
        per90 = 90.0 / mins
        pass_count = int(stat["passes"])
        primary_team = team_counts[name].most_common(1)[0][0] if team_counts[name] else "Unknown"
        rows.append(
            {
                "player": name,
                "team": primary_team,
                "minutes": round(mins, 1),
                "shots_per90": int(stat["shots"]) * per90,
                "xg_per90": float(stat["xg"]) * per90,
                "progressive_passes_per90": int(stat["prog"]) * per90,
                "pass_accuracy": int(stat["completed"]) / pass_count if pass_count else 0.0,
            }
        )
    return pd.DataFrame(rows, columns=["player", "team", "minutes", *FEATURE_COLUMNS])


def rank_similar_players(
    player_name: str,
    vectors: pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Rank players by cosine similarity over standardized feature vectors."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    cols = ["rank", "player", "team", "similarity", "distance"]
    if vectors.empty or "player" not in vectors.columns:
        return pd.DataFrame(columns=cols)

    available = [column for column in FEATURE_COLUMNS if column in vectors.columns]
    if not available:
        raise ValueError("Player vectors contain no similarity feature columns")

    names_cf = vectors["player"].astype(str).str.casefold()
    needle = player_name.strip().casefold()
    match_mask = (names_cf == needle).to_numpy(dtype=bool)
    if not match_mask.any() and needle:
        match_mask = names_cf.str.contains(needle, regex=False).to_numpy(dtype=bool)
        if int(match_mask.sum()) > 1:
            candidates = ", ".join(
                vectors.loc[match_mask, "player"].astype(str).head(5).tolist()
            )
            raise ValueError(f"Ambiguous player {player_name!r}; matches: {candidates}")
    if not match_mask.any():
        return pd.DataFrame(columns=cols)

    target_pos = int(np.flatnonzero(match_mask)[0])
    target_name_cf = str(vectors.iloc[target_pos]["player"]).casefold()
    features = vectors[available].apply(pd.to_numeric, errors="coerce")
    matrix = features.to_numpy(dtype=np.float64)
    matrix = np.where(np.isfinite(matrix), matrix, 0.0)
    if len(matrix) > 1:
        mean = np.mean(matrix, axis=0)
        std = np.sqrt(np.var(matrix, axis=0))
        scale_thresh = 10.0 * np.finfo(np.float64).eps * np.maximum(np.abs(mean), 1.0)
        scale = np.where(std <= scale_thresh, 1.0, std)
        standardized = np.where(std <= scale_thresh, 0.0, (matrix - mean) / scale)
    else:
        standardized = matrix

    target = standardized[target_pos]
    target_norm = float(np.linalg.norm(target))
    if target_norm == 0.0:
        similarities = np.zeros(len(standardized), dtype=np.float64)
    else:
        row_norms = np.linalg.norm(standardized, axis=1)
        denom = target_norm * row_norms
        similarities = np.divide(
            standardized @ target,
            denom,
            out=np.zeros(len(standardized), dtype=np.float64),
            where=denom > 0.0,
        )
        similarities = np.clip(similarities, -1.0, 1.0)

    ranked = vectors.copy()
    ranked["similarity"] = similarities
    ranked["distance"] = 1.0 - ranked["similarity"]
    keep_mask = (np.arange(len(ranked)) != target_pos) & (
        ranked["player"].astype(str).str.casefold() != target_name_cf
    )
    ranked = ranked.loc[keep_mask]
    ranked = (
        ranked.sort_values(
            ["distance", "player"],
            ascending=[True, True],
            kind="stable",
        )
        .head(top_k)
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    ranked["similarity"] = ranked["similarity"].round(4)
    ranked["distance"] = ranked["distance"].round(4)
    return ranked[[column for column in cols if column in ranked.columns]]


def find_similar_players(
    player_name: str,
    events: list[dict[str, Any]] | list[list[dict[str, Any]]] | pd.DataFrame,
    top_k: int = 5,
    min_minutes: float = 0.0,
) -> pd.DataFrame:
    """Find nearest players from events or an existing feature DataFrame."""
    if not math.isfinite(min_minutes) or min_minutes < 0.0:
        raise ValueError("min_minutes must be finite and non-negative")
    if isinstance(events, pd.DataFrame):
        vectors = events
        if min_minutes > 0.0 and "minutes" in vectors.columns:
            mins = pd.to_numeric(vectors["minutes"], errors="coerce").fillna(0.0)
            vectors = vectors.loc[mins >= min_minutes]
    else:
        vectors = build_player_feature_vectors(events, min_minutes=min_minutes)
    return rank_similar_players(player_name, vectors, top_k=top_k)
