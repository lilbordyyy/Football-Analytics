"""Tests for player similarity profiles."""

import json
from pathlib import Path

import pandas as pd
import pytest

from football_match_analytics.loader import load_events_from_file
from football_match_analytics.similarity import (
    build_player_feature_vectors,
    find_similar_players,
    load_events_source,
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

    matches = load_events_source(tmp_path)
    vectors = build_player_feature_vectors(matches).set_index("player")
    assert vectors.loc["Striker One", "minutes"] == 180.0
    assert vectors.loc["Striker Two", "minutes"] == 90.0
    assert vectors.loc["Striker One", "shots_per90"] == 1.0
    assert vectors.loc["Striker Two", "shots_per90"] == 1.0


def test_multi_match_minutes_include_lineup_and_sub_appearances() -> None:
    match1 = [
        {
            "type": {"name": "Starting XI"},
            "period": 1,
            "minute": 0,
            "team": {"name": "Alpha"},
            "tactics": {"lineup": [{"player": {"name": "Striker"}}]},
        },
        {
            "type": {"name": "Shot"},
            "period": 1,
            "minute": 20,
            "team": {"name": "Alpha"},
            "player": {"name": "Striker"},
            "location": [108.0, 40.0],
            "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.5},
        },
        {
            "type": {"name": "Shot"},
            "period": 2,
            "minute": 90,
            "team": {"name": "Beta"},
            "player": {"name": "Other"},
            "location": [108.0, 40.0],
            "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.1},
        },
    ]
    match2 = [
        {
            "type": {"name": "Starting XI"},
            "period": 1,
            "minute": 0,
            "team": {"name": "Alpha"},
            "tactics": {"lineup": [{"player": {"name": "Striker"}}]},
        },
        {
            "type": {"name": "Substitution"},
            "period": 2,
            "minute": 70,
            "team": {"name": "Alpha"},
            "player": {"name": "Striker"},
            "substitution": {"replacement": {"name": "SubOn"}},
        },
        {
            "type": {"name": "Shot"},
            "period": 2,
            "minute": 90,
            "team": {"name": "Beta"},
            "player": {"name": "Other"},
            "location": [108.0, 40.0],
            "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.1},
        },
    ]

    vectors = build_player_feature_vectors([match1, match2]).set_index("player")
    assert vectors.loc["Striker", "minutes"] == 160.0
    assert vectors.loc["Striker", "team"] == "Alpha"
    assert vectors.loc["Striker", "shots_per90"] == pytest.approx(90.0 / 160.0)
    assert vectors.loc["SubOn", "minutes"] == 20.0
    assert vectors.loc["SubOn", "team"] == "Alpha"


def test_load_events_source_prefers_events_subdir_in_cache_root(tmp_path: Path) -> None:
    events_dir = tmp_path / "events"
    events_dir.mkdir()
    matches_dir = tmp_path / "matches" / "43"
    matches_dir.mkdir(parents=True)

    event_payload = [
        {
            "id": "s1",
            "type": {"name": "Shot"},
            "period": 1,
            "minute": 10,
            "team": {"name": "Alpha"},
            "player": {"name": "Striker"},
            "location": [108.0, 40.0],
            "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.5},
        }
    ]
    (events_dir / "3869685.json").write_text(json.dumps(event_payload), encoding="utf-8")
    (tmp_path / "competitions.json").write_text(
        json.dumps([{"competition_id": 43}]), encoding="utf-8"
    )
    (matches_dir / "106.json").write_text(json.dumps([{"match_id": 3869685}]), encoding="utf-8")
    (tmp_path / "xt_grid.json").write_text(
        json.dumps({"shape": [8, 12], "grid": [[0.0]]}), encoding="utf-8"
    )

    loaded = load_events_source(tmp_path)
    assert len(loaded) == 1
    assert loaded[0][0]["id"] == "s1"


def test_rank_similar_players_handles_non_unique_index_and_df_min_minutes() -> None:
    vectors = pd.DataFrame(
        [
            {
                "player": "A",
                "team": "X",
                "minutes": 10.0,
                "shots_per90": 1.0,
                "xg_per90": 0.1,
                "progressive_passes_per90": 1.0,
                "pass_accuracy": 0.8,
            },
            {
                "player": "B",
                "team": "X",
                "minutes": 90.0,
                "shots_per90": 1.1,
                "xg_per90": 0.11,
                "progressive_passes_per90": 1.1,
                "pass_accuracy": 0.79,
            },
            {
                "player": "C",
                "team": "Y",
                "minutes": 90.0,
                "shots_per90": 4.0,
                "xg_per90": 0.8,
                "progressive_passes_per90": 4.0,
                "pass_accuracy": 0.4,
            },
        ],
        index=[0, 0, 1],
    )

    ranked = rank_similar_players("A", vectors, top_k=2)
    assert ranked["player"].tolist() == ["B", "C"]

    filtered = find_similar_players("B", vectors, top_k=5, min_minutes=45.0)
    assert filtered["player"].tolist() == ["C"]

    with pytest.raises(ValueError, match="min_minutes"):
        find_similar_players("B", vectors, min_minutes=-1.0)


def test_build_player_feature_vectors_handles_nullable_shootout_column(monkeypatch) -> None:
    nullable_shots = pd.DataFrame(
        [
            {"player": "P1", "team": "A", "statsbomb_xg": 0.4, "is_shootout": False},
            {"player": "P1", "team": "A", "statsbomb_xg": 0.78, "is_shootout": True},
            {"player": "P2", "team": "B", "statsbomb_xg": 0.2, "is_shootout": None},
        ]
    )
    monkeypatch.setattr(
        "football_match_analytics.similarity.extract_shots", lambda _: nullable_shots
    )
    monkeypatch.setattr(
        "football_match_analytics.similarity.extract_passes",
        lambda _: pd.DataFrame(columns=["player", "team", "completed", "progressive"]),
    )

    vectors = build_player_feature_vectors([[{"minute": 90}]]).set_index("player")
    assert vectors.loc["P1", "xg_per90"] == pytest.approx(0.4)
    assert vectors.loc["P2", "xg_per90"] == pytest.approx(0.2)


def test_rank_similar_players_matches_sklearn_with_constant_and_zero_vectors() -> None:
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import StandardScaler

    vectors = pd.DataFrame(
        [
            {
                "player": "P1",
                "team": "A",
                "shots_per90": 2.0,
                "xg_per90": 0.3,
                "progressive_passes_per90": 5.0,
                "pass_accuracy": 0.8,
            },
            {
                "player": "P2",
                "team": "A",
                "shots_per90": 2.0,
                "xg_per90": 0.5,
                "progressive_passes_per90": 2.0,
                "pass_accuracy": 0.8,
            },
            {
                "player": "P3",
                "team": "B",
                "shots_per90": 2.0,
                "xg_per90": 0.1,
                "progressive_passes_per90": 6.0,
                "pass_accuracy": 0.8,
            },
        ]
    )
    ranked = rank_similar_players("P1", vectors, top_k=2)

    cols = ["shots_per90", "xg_per90", "progressive_passes_per90", "pass_accuracy"]
    std = StandardScaler().fit_transform(vectors[cols])
    expected_sims = cosine_similarity(std[0:1], std)[0]
    for row in ranked.itertuples():
        idx = int(vectors.index[vectors["player"] == row.player][0])
        assert row.similarity == pytest.approx(round(float(expected_sims[idx]), 4), abs=1e-4)

    # Identical rows yield zero standardized vectors (0.0 similarity, 1.0 distance)
    identical = pd.DataFrame(
        [
            {
                "player": "Same1",
                "team": "A",
                "shots_per90": 1.0,
                "xg_per90": 0.1,
                "progressive_passes_per90": 1.0,
                "pass_accuracy": 0.5,
            },
            {
                "player": "Same2",
                "team": "B",
                "shots_per90": 1.0,
                "xg_per90": 0.1,
                "progressive_passes_per90": 1.0,
                "pass_accuracy": 0.5,
            },
        ]
    )
    same_ranked = rank_similar_players("Same1", identical, top_k=1)
    assert float(same_ranked.iloc[0]["similarity"]) == 0.0
    assert float(same_ranked.iloc[0]["distance"]) == 1.0


def test_load_events_source_ignores_dotfiles(tmp_path: Path) -> None:
    events_dir = tmp_path / "events"
    events_dir.mkdir()
    (events_dir / ".tmp_partial.json").write_text("[]", encoding="utf-8")
    (events_dir / "1.json").write_text(
        json.dumps([{"id": "ok", "type": {"name": "Shot"}}]), encoding="utf-8"
    )
    loaded = load_events_source(tmp_path)
    assert len(loaded) == 1
    assert loaded[0][0]["id"] == "ok"


def test_rank_similar_players_identical_float_noise_is_zero() -> None:
    # Mean of 0.3, 0.3, 0.3 in IEEE-754 float64 is != 0.3; constant columns must stay 0.0
    vectors = pd.DataFrame(
        [
            {
                "player": f"P{i}",
                "team": "A",
                "shots_per90": 0.3,
                "xg_per90": 0.1,
                "progressive_passes_per90": 0.7,
                "pass_accuracy": 0.3,
            }
            for i in range(1, 4)
        ]
    )
    ranked = rank_similar_players("P1", vectors, top_k=2)
    assert (ranked["similarity"] == 0.0).all()
    assert (ranked["distance"] == 1.0).all()


def test_rank_similar_players_excludes_case_variant_target() -> None:
    vectors = pd.DataFrame(
        [
            {
                "player": "Alice",
                "team": "A",
                "shots_per90": 1.0,
                "xg_per90": 0.1,
                "progressive_passes_per90": 2.0,
                "pass_accuracy": 0.8,
            },
            {
                "player": "alice",
                "team": "B",
                "shots_per90": 1.0,
                "xg_per90": 0.1,
                "progressive_passes_per90": 2.0,
                "pass_accuracy": 0.8,
            },
            {
                "player": "Bob",
                "team": "C",
                "shots_per90": 3.0,
                "xg_per90": 0.4,
                "progressive_passes_per90": 1.0,
                "pass_accuracy": 0.6,
            },
        ]
    )
    ranked = rank_similar_players("Alice", vectors, top_k=5)
    assert ranked["player"].tolist() == ["Bob"]


def test_similarity_sanitizes_inf_nonfinite_min_minutes_and_malformed_lineup() -> None:
    import warnings

    vectors = pd.DataFrame(
        [
            {
                "player": "A",
                "team": "X",
                "shots_per90": 1.0,
                "xg_per90": 0.1,
                "progressive_passes_per90": 1.0,
                "pass_accuracy": 0.8,
            },
            {
                "player": "B",
                "team": "X",
                "shots_per90": float("inf"),
                "xg_per90": 0.11,
                "progressive_passes_per90": 1.1,
                "pass_accuracy": 0.79,
            },
            {
                "player": "C",
                "team": "Y",
                "shots_per90": 5.0,
                "xg_per90": 0.9,
                "progressive_passes_per90": 5.0,
                "pass_accuracy": 0.2,
            },
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ranked = rank_similar_players("A", vectors, top_k=2)
    assert ranked.iloc[0]["player"] == "B"
    assert ranked.iloc[0]["similarity"] > ranked.iloc[1]["similarity"]

    with pytest.raises(ValueError, match="min_minutes"):
        find_similar_players("A", vectors, min_minutes=float("nan"))

    malformed_events = [
        {
            "type": {"name": "Starting XI"},
            "period": 1,
            "minute": 0,
            "team": {"name": "Alpha"},
            "tactics": {"lineup": [None, {"player": {"name": "Keeper"}}]},
        },
        {
            "type": {"name": "Shot"},
            "period": 1,
            "minute": 10,
            "team": {"name": "Alpha"},
            "player": {"name": "Striker"},
            "location": [108.0, 40.0],
            "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.5},
        },
    ]
    built = build_player_feature_vectors(malformed_events)
    assert set(built["player"]) == {"Keeper", "Striker"}


def test_load_events_source_skips_dotdirs_and_rejects_metadata_only_cache_root(
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "cache"
    (cache_root / "matches" / "43").mkdir(parents=True)
    (cache_root / "competitions.json").write_text(
        json.dumps([{"competition_id": 43}]), encoding="utf-8"
    )
    (cache_root / "matches" / "43" / "106.json").write_text(
        json.dumps([{"match_id": 1001}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="No event JSON files found"):
        load_events_source(cache_root)

    events_root = tmp_path / "events_only"
    (events_root / ".hidden").mkdir(parents=True)
    (events_root / ".hidden" / "bad.json").write_text("[]", encoding="utf-8")
    (events_root / "1.json").write_text(
        json.dumps([{"id": "ok", "type": {"name": "Shot"}}]), encoding="utf-8"
    )
    loaded = load_events_source(events_root)
    assert len(loaded) == 1
    assert loaded[0][0]["id"] == "ok"


def test_load_events_source_ignores_directory_named_json(tmp_path: Path) -> None:
    events_dir = tmp_path / "events"
    (events_dir / "fake.json").mkdir(parents=True)
    (events_dir / "real.json").write_text(
        json.dumps([{"id": "ok", "type": {"name": "Shot"}}]), encoding="utf-8"
    )
    loaded = load_events_source(tmp_path)
    assert len(loaded) == 1
    assert loaded[0][0]["id"] == "ok"
