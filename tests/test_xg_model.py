"""Tests for baseline Logistic Regression xG model."""

from __future__ import annotations

from pathlib import Path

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
