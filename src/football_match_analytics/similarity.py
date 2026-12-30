"""Per-player feature vectors and cosine-similarity ranking."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from football_match_analytics.events import extract_passes, extract_shots
from football_match_analytics.loader import load_events_from_file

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
        search_root = events_dir if events_dir.is_dir() else path
        files = sorted(search_root.rglob("*.json"))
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
        int(ev["minute"])
        for ev in events
        if ev.get("period", 1) != 5 and ev.get("minute") is not None
    ]
    match_duration = float(max(max(non_shootout_mins, default=90), 90))

    starters: set[str] = set()
    sub_on: dict[str, float] = {}
    sub_off: dict[str, float] = {}

    for ev in events:
        if ev.get("period", 1) == 5:
            continue
        ev_type = (ev.get("type") or {}).get("name")
        if ev_type == "Starting XI":
            for item in (ev.get("tactics") or {}).get("lineup") or []:
                name = (item.get("player") or {}).get("name")
                if name:
                    starters.add(str(name))
        elif ev_type == "Substitution":
            minute = float(ev.get("minute") or 0)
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
        if ev.get("period", 1) == 5:
            continue
        team_name = (ev.get("team") or {}).get("name")
        if not team_name:
            continue
        ev_type = (ev.get("type") or {}).get("name")
        if ev_type == "Starting XI":
            for item in (ev.get("tactics") or {}).get("lineup") or []:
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


def build_player_feature_vectors(
    events_or_matches: list[dict[str, Any]] | list[list[dict[str, Any]]],
    min_minutes: float = 0.0,
) -> pd.DataFrame:
    """Build per-90 player feature vectors from one match or a list of matches."""
    if min_minutes < 0.0:
        raise ValueError("min_minutes must be non-negative")
    if not events_or_matches:
        return pd.DataFrame(columns=["player", "team", "minutes", *FEATURE_COLUMNS])

    if isinstance(events_or_matches[0], dict):
        matches: list[list[dict[str, Any]]] = [events_or_matches]  # type: ignore[list-item]
    else:
        matches = events_or_matches  # type: ignore[assignment]

    totals: dict[str, dict[str, Any]] = {}
    team_counts: dict[str, Counter[str]] = {}

    for match_events in matches:
        shots = extract_shots(match_events)
        passes = extract_passes(match_events)
        if "is_shootout" in shots.columns:
            shots = shots.loc[~shots["is_shootout"].eq(True)]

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

        for _, row in shots.iterrows():
            name = str(row["player"])
            team = str(row["team"])
            totals[name]["shots"] += 1
            xg_val = float(row["statsbomb_xg"]) if pd.notna(row["statsbomb_xg"]) else 0.0
            totals[name]["xg"] += xg_val
            team_counts[name][team] += 1

        for _, row in passes.iterrows():
            name = str(row["player"])
            team = str(row["team"])
            totals[name]["passes"] += 1
            totals[name]["completed"] += int(bool(row["completed"]))
            totals[name]["prog"] += int(bool(row["progressive"]))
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
    target_name = str(vectors.iloc[target_pos]["player"])
    features = vectors[available].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if len(features) > 1:
        standardized = StandardScaler().fit_transform(features)
    else:
        standardized = features.to_numpy(dtype=float)

    similarities = cosine_similarity(standardized[target_pos : target_pos + 1], standardized)[0]

    ranked = vectors.copy()
    ranked["similarity"] = similarities
    ranked["distance"] = 1.0 - ranked["similarity"]
    ranked = ranked.loc[ranked["player"].astype(str) != target_name]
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
    if min_minutes < 0.0:
        raise ValueError("min_minutes must be non-negative")
    if isinstance(events, pd.DataFrame):
        vectors = events
        if min_minutes > 0.0 and "minutes" in vectors.columns:
            mins = pd.to_numeric(vectors["minutes"], errors="coerce").fillna(0.0)
            vectors = vectors.loc[mins >= min_minutes]
    else:
        vectors = build_player_feature_vectors(events, min_minutes=min_minutes)
    return rank_similar_players(player_name, vectors, top_k=top_k)
