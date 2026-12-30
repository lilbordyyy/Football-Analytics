"""Tests for the `fma` CLI."""

from __future__ import annotations

from pathlib import Path

from football_match_analytics.cli import main

FIXTURE = str(Path(__file__).parent / "fixtures" / "sample_match_events.json")


def test_cli_analyze(capsys) -> None:
    code = main(["analyze", FIXTURE])
    out = capsys.readouterr().out
    assert code == 0
    assert "Home FC" in out
    assert "Away FC" in out
    assert "progressive_passes" in out


def test_cli_shot_map(tmp_path: Path, capsys) -> None:
    out_png = tmp_path / "home.png"
    code = main(["shot-map", FIXTURE, "--team", "Home FC", "--out", str(out_png)])
    assert code == 0
    assert out_png.is_file()
    assert "Saved shot map" in capsys.readouterr().out


def test_cli_train_xg(tmp_path: Path, capsys) -> None:
    model_path = tmp_path / "model.joblib"
    code = main(["train-xg", FIXTURE, "--out-model", str(model_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "xG baseline" in out
    assert "brier=" in out
    assert model_path.is_file()
