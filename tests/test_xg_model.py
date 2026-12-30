"""Tests for baseline Logistic Regression xG model."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from football_match_analytics.events import extract_shots
from football_match_analytics.loader import load_events_from_file
from football_match_analytics.xg_model import load_model, predict_xg, save_model, train_xg_model

FIXTURE = Path(__file__).parent / "fixtures" / "sample_match_events.json"


def test_train_predict_and_roundtrip(tmp_path: Path) -> None:
    shots = extract_shots(load_events_from_file(FIXTURE))
    model, metrics = train_xg_model(shots, test_size=0.25, random_state=42)

    assert metrics["n_train"] + metrics["n_test"] == len(shots)
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert metrics["log_loss"] > 0.0
    assert metrics["roc_auc"] is not None

    preds = predict_xg(model, shots)
    assert len(preds) == len(shots)
    assert ((preds >= 0.0) & (preds <= 1.0)).all()

    saved = save_model(model, tmp_path / "xg.joblib")
    reloaded = load_model(saved)
    preds2 = predict_xg(reloaded, shots)
    assert (preds - preds2).abs().max() < 1e-9


def test_train_xg_rejects_too_few_rows() -> None:
    shots = extract_shots(load_events_from_file(FIXTURE)).head(5)
    with pytest.raises(ValueError):
        train_xg_model(shots)


def test_train_xg_hgb_and_invalid_model_type() -> None:
    shots = extract_shots(load_events_from_file(FIXTURE))
    model, metrics = train_xg_model(shots, test_size=0.25, random_state=42, model_type="hgb")

    assert metrics["model_type"] == "hgb"
    assert metrics["n_train"] + metrics["n_test"] == len(shots)
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert metrics["log_loss"] > 0.0

    preds = predict_xg(model, shots)
    assert len(preds) == len(shots)
    assert ((preds >= 0.0) & (preds <= 1.0)).all()

    with pytest.raises(ValueError):
        train_xg_model(shots, model_type="unknown")


def test_xg_models_handle_partial_and_legacy_freeze_frame_columns() -> None:
    shots = extract_shots(load_events_from_file(FIXTURE)).copy()
    shots.loc[shots.index[:10], "defenders_in_triangle"] = [1.0] * 10
    shots.loc[shots.index[:10], "gk_dist_to_goal"] = [2.5] * 10
    shots.loc[shots.index[:10], "gk_angle_offset"] = [0.1] * 10
    shots.loc[shots.index[:10], "closest_defender_dist"] = [3.0] * 10

    for model_type in ("logreg", "hgb"):
        model, _ = train_xg_model(shots, model_type=model_type)
        legacy = shots.drop(
            columns=[
                "defenders_in_triangle",
                "gk_dist_to_goal",
                "gk_angle_offset",
                "closest_defender_dist",
            ]
        )
        preds = predict_xg(model, legacy)
        assert len(preds) == len(legacy)
        assert ((preds >= 0.0) & (preds <= 1.0)).all()


def test_train_xg_handles_single_goal_match_and_small_test_size() -> None:
    shots = extract_shots(load_events_from_file(FIXTURE))
    single_goal_match = pd.concat(
        [shots[shots["is_goal"] == 1].head(1), shots[shots["is_goal"] == 0].head(14)],
        ignore_index=True,
    )

    for model_type in ("logreg", "hgb"):
        model, metrics = train_xg_model(
            single_goal_match, test_size=0.25, random_state=42, model_type=model_type
        )
        assert list(model.named_steps["clf"].classes_) == [0, 1]
        assert metrics["n_train"] + metrics["n_test"] == len(single_goal_match)
        preds = predict_xg(model, single_goal_match)
        assert ((preds >= 0.0) & (preds <= 1.0)).all()

    two_goal_match = pd.concat(
        [shots[shots["is_goal"] == 1].head(2), shots[shots["is_goal"] == 0].head(8)],
        ignore_index=True,
    )
    model, metrics = train_xg_model(two_goal_match, test_size=0.1, random_state=42)
    assert list(model.named_steps["clf"].classes_) == [0, 1]
    assert metrics["n_train"] == 9
    assert metrics["n_test"] == 1

    nullable_flags = shots.copy()
    nullable_flags["under_pressure"] = nullable_flags["under_pressure"].astype("object")
    nullable_flags.loc[nullable_flags.index[0], "under_pressure"] = None
    model_null, _ = train_xg_model(nullable_flags, random_state=42)
    assert len(predict_xg(model_null, nullable_flags)) == len(nullable_flags)

    with pytest.raises(ValueError, match="test_size"):
        train_xg_model(shots, test_size=0.0)
    with pytest.raises(ValueError, match="test_size"):
        train_xg_model(shots, test_size=1.0)


def test_xg_models_handle_none_categorical_values() -> None:
    shots = extract_shots(load_events_from_file(FIXTURE)).copy()
    shots.loc[shots.index[0], "body_part"] = None
    shots.loc[shots.index[1], "shot_type"] = None

    for model_type in ("logreg", "hgb"):
        model, _ = train_xg_model(shots, random_state=42, model_type=model_type)
        preds = predict_xg(model, shots)
        assert len(preds) == len(shots)
        assert ((preds >= 0.0) & (preds <= 1.0)).all()


def test_train_xg_excludes_shootouts_by_default_and_handles_inf() -> None:
    base_events = load_events_from_file(FIXTURE)
    shootout_events = [
        {
            "id": f"so-{i}",
            "period": 5,
            "minute": 120,
            "type": {"name": "Shot"},
            "team": {"name": "Home FC"},
            "player": {"name": "Player"},
            "location": [108.0, 40.0],
            "shot": {
                "outcome": {"name": "Goal"},
                "statsbomb_xg": 0.78,
                "type": {"name": "Penalty"},
            },
        }
        for i in range(6)
    ]
    shots = extract_shots([*base_events, *shootout_events])

    _, default_metrics = train_xg_model(shots, random_state=42)
    assert default_metrics["n_train"] + default_metrics["n_test"] == 36

    _, included_metrics = train_xg_model(shots, random_state=42, include_shootout=True)
    assert included_metrics["n_train"] + included_metrics["n_test"] == 42

    shots_with_inf = shots.loc[~shots["is_shootout"]].copy()
    shots_with_inf.loc[shots_with_inf.index[0], "defenders_in_triangle"] = float("inf")
    shots_with_inf.loc[shots_with_inf.index[1], "distance"] = float("-inf")
    for model_type in ("logreg", "hgb"):
        model, _ = train_xg_model(shots_with_inf, random_state=42, model_type=model_type)
        preds = predict_xg(model, shots_with_inf)
        assert ((preds >= 0.0) & (preds <= 1.0)).all()
