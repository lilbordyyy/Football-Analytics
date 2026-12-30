"""Tests for player similarity profiles."""

from pathlib import Path

import pandas as pd

from football_match_analytics.loader import load_events_from_file
from football_match_analytics.similarity import (
    build_player_feature_vectors,
    find_similar_players,
    rank_similar_players,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_match_events.json"


def test_build_player_feature_vectors_and_rank() -> None:
    events = load_events_from_file(FIXTURE)
    vectors = build_player_feature_vectors(events)

    assert {
        "shots_per90",
        "xg_per90",
        "progressive_passes_per90",
        "pass_accuracy",
    } <= set(vectors.columns)
    assert not vectors.empty

    ranked = find_similar_players("Player 1-1", events, top_k=3)
    assert len(ranked) <= 3
    assert "Player 1-1" not in ranked["player"].tolist()


def test_rank_similar_players_identifies_close_profile() -> None:
    vectors = pd.DataFrame(
        [
            {
                "player": "A",
                "team": "X",
                "shots_per90": 1,
                "xg_per90": 0.1,
                "progressive_passes_per90": 1,
                "pass_accuracy": 0.8,
            },
            {
                "player": "B",
                "team": "X",
                "shots_per90": 1.1,
                "xg_per90": 0.11,
                "progressive_passes_per90": 1.1,
                "pass_accuracy": 0.79,
            },
            {
                "player": "C",
                "team": "Y",
                "shots_per90": 5,
                "xg_per90": 0.9,
                "progressive_passes_per90": 5,
                "pass_accuracy": 0.2,
            },
        ]
    )

    ranked = rank_similar_players("A", vectors, top_k=2)
    assert ranked.iloc[0]["player"] == "B"
    assert ranked.iloc[0]["distance"] < ranked.iloc[1]["distance"]


def test_multi_match_directory_scales_per90_minutes(tmp_path: Path) -> None:
    import json

    match1 = [
        {
            "type": {"name": "Shot"},
            "period": 1,
            "minute": 20,
            "team": {"name": "Alpha"},
            "player": {"name": "Striker One"},
            "location": [108.0, 40.0],
            "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.2},
        },
        {
            "type": {"name": "Shot"},
            "period": 1,
            "minute": 40,
            "team": {"name": "Beta"},
            "player": {"name": "Striker Two"},
            "location": [108.0, 40.0],
            "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.2},
        },
    ]
    match2 = [
        {
            "type": {"name": "Shot"},
            "period": 1,
            "minute": 60,
            "team": {"name": "Alpha"},
            "player": {"name": "Striker One"},
            "location": [108.0, 40.0],
            "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.2},
        }
    ]
    (tmp_path / "m1.json").write_text(json.dumps(match1), encoding="utf-8")
    (tmp_path / "m2.json").write_text(json.dumps(match2), encoding="utf-8")

    from football_match_analytics.similarity import load_events_source

    matches = load_events_source(tmp_path)
    vectors = build_player_feature_vectors(matches).set_index("player")
    assert vectors.loc["Striker One", "minutes"] == 180.0
    assert vectors.loc["Striker Two", "minutes"] == 90.0
    assert vectors.loc["Striker One", "shots_per90"] == 1.0
    assert vectors.loc["Striker Two", "shots_per90"] == 1.0
