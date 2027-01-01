"""Tests for the `fma` CLI."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from sklearn.metrics import brier_score_loss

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


def test_cli_xg_timeline(tmp_path: Path, capsys) -> None:
    out_png = tmp_path / "timeline.png"
    code = main(["xg-timeline", FIXTURE, "--out", str(out_png)])
    assert code == 0
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "Saved xG timeline" in capsys.readouterr().out


def test_cli_pass_network(tmp_path: Path, capsys) -> None:
    out_png = tmp_path / "network.png"
    code = main(["pass-network", FIXTURE, "--team", "Home FC", "--out", str(out_png)])
    assert code == 0
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "Saved pass network" in capsys.readouterr().out


def test_cli_train_xg(tmp_path: Path, capsys) -> None:
    model_path = tmp_path / "model.joblib"
    code = main(["train-xg", FIXTURE, "--out-model", str(model_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "xG baseline" in out
    assert "brier=" in out
    assert model_path.is_file()


def _shot_event(period: int, outcome: str) -> dict:
    return {
        "type": {"name": "Shot"},
        "period": period,
        "location": [108, 40],
        "team": {"name": "Home FC"},
        "player": {"name": "Player"},
        "shot": {"outcome": {"name": outcome}, "statsbomb_xg": 0.5},
    }


def _cache_season(cache: Path, held_out_goals: int = 8) -> list[str]:
    # Seed 42 holds out match 20 from the four sorted IDs. All features are
    # identical, so both models must learn the training goal rate of 1/4.
    matches = cache / "matches" / "7"
    matches.mkdir(parents=True)
    events = cache / "events"
    events.mkdir()
    ids = [40, 10, 30, 20, 20]
    (matches / "9.json").write_text(json.dumps([{"match_id": i} for i in ids]))
    for mid, count in [(10, 8), (20, 16), (30, 24), (40, 32)]:
        goals = held_out_goals if mid == 20 else count // 4
        shots = [_shot_event(1, "Goal" if i < goals else "Saved") for i in range(count)]
        shots.append(_shot_event(5, "Goal"))
        (events / f"{mid}.json").write_text(json.dumps(shots))
    return ["benchmark-xg", "--competition-id", "7", "--season-id", "9", "--cache-dir", str(cache)]


def test_benchmark_xg_holds_out_whole_matches_offline(tmp_path: Path, capsys) -> None:
    args = _cache_season(tmp_path)
    with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected download")):
        assert main(args) == 0
    out = capsys.readouterr().out
    assert "xG logreg" in out and "xG hgb" in out
    assert out.count("train=64 test=16") == 2
    assert out.count("brier=0.3125 log_loss=0.837 roc_auc=0.5") == 2
    assert out.count("0.2500 -> 0.5000") == 2
    assert not (tmp_path / "cache_index.sqlite").exists()


def test_benchmark_xg_single_class_holdout(tmp_path: Path, capsys) -> None:
    assert main(_cache_season(tmp_path, held_out_goals=0)) == 0
    out = capsys.readouterr().out
    assert out.count("roc_auc=n/a") == 2
    assert out.count("0.2500 -> 0.0000") == 2


def test_benchmark_xg_needs_two_matches_and_both_training_classes(tmp_path: Path, capsys) -> None:
    args = _cache_season(tmp_path)
    manifest = tmp_path / "matches" / "7" / "9.json"
    manifest.write_text(json.dumps([{"match_id": 10}]))
    assert main(args) == 1
    assert "two matches" in capsys.readouterr().out

    manifest.write_text(json.dumps([{"match_id": 10}, {"match_id": 20}]))
    for mid in (10, 20):
        (tmp_path / "events" / f"{mid}.json").write_text(json.dumps([_shot_event(1, "Saved")]))
    assert main(args) == 1
    assert "both goals and non-goals" in capsys.readouterr().out


def test_benchmark_xg_requires_complete_cache(tmp_path: Path, capsys) -> None:
    args = _cache_season(tmp_path)
    with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected download")):
        for path in ["events/20.json", "matches/7/9.json"]:
            (tmp_path / path).unlink()
            assert main(args) == 1
            out = capsys.readouterr().out
            assert Path(path).name in out
            assert "fetch-competition --competition-id 7 --season-id 9" in out


def test_cli_analyze_includes_shootout_goals(monkeypatch, capsys) -> None:
    events = [_shot_event(1, "Goal"), _shot_event(5, "Goal")]
    monkeypatch.setattr("football_match_analytics.cli.load_events_from_file", lambda _: events)

    code = main(["analyze", FIXTURE])
    out = capsys.readouterr().out

    assert code == 0
    assert "shootout_goals" in out
    assert "Home FC" in out
    assert out.splitlines()[-1].split()[-1] == "1"


def test_cli_train_xg_excludes_shootout_shots(monkeypatch, capsys) -> None:
    events = [_shot_event(1, "Goal"), _shot_event(5, "Saved")]
    received = []

    def fake_train(shots):
        received.append(shots)
        return object(), {
            "n_train": len(shots),
            "n_test": 0,
            "brier_score": 0.0,
            "log_loss": 0.0,
            "roc_auc": None,
        }

    monkeypatch.setattr("football_match_analytics.cli.load_events_from_file", lambda _: events)
    monkeypatch.setattr("football_match_analytics.cli.train_xg_model", fake_train)

    assert main(["train-xg", FIXTURE]) == 0
    capsys.readouterr()
    assert len(received[0]) == 1
    assert received[0]["period"].tolist() == [1]


def test_cli_train_xg_both_and_calibration(tmp_path: Path, capsys) -> None:
    cal_path = tmp_path / "calibration.png"
    code = main(
        [
            "train-xg",
            FIXTURE,
            "--model",
            "both",
            "--calibration-out",
            str(cal_path),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "xG logreg" in out
    assert "xG hgb" in out
    assert "brier=" in out
    assert cal_path.is_file()
    assert cal_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cli_train_xg_calibration_uses_held_out_test_split(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    captured: dict[str, object] = {}

    def fake_render_calibration(y_true, model_probs, output_path, **kwargs):
        captured["y_true"] = list(y_true)
        captured["model_probs"] = list(model_probs)
        captured["statsbomb_xg"] = (
            list(kwargs["statsbomb_xg"]) if kwargs.get("statsbomb_xg") is not None else None
        )
        return Path(output_path)

    monkeypatch.setattr(
        "football_match_analytics.cli.render_calibration_curve", fake_render_calibration
    )
    cal_path = tmp_path / "cal.png"
    code = main(["train-xg", FIXTURE, "--model", "logreg", "--calibration-out", str(cal_path)])
    out = capsys.readouterr().out

    assert code == 0
    # 36 shots in fixture with default 0.25 test_size -> 9 held-out test shots
    assert len(captured["y_true"]) == 9
    assert len(captured["model_probs"]) == 9
    assert len(captured["statsbomb_xg"]) == 9
    cal_brier = round(float(brier_score_loss(captured["y_true"], captured["model_probs"])), 4)
    assert f"brier={cal_brier}" in out


def test_cli_xt_train_save_and_load(tmp_path: Path, capsys) -> None:
    grid_path = tmp_path / "xt_grid.json"
    code = main(["xt", FIXTURE, "--top", "3", "--grid-out", str(grid_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "xT grid (12x8)" in out
    assert "Saved xT grid" in out
    assert grid_path.is_file()

    code_load = main(["xt", FIXTURE, "--grid-in", str(grid_path), "--top", "2"])
    out_load = capsys.readouterr().out
    assert code_load == 0
    assert "Loaded xT grid (12x8)" in out_load
    assert "total_xt" in out_load


def test_cli_fetch_competition_and_search(tmp_path: Path, capsys) -> None:
    matches_payload = [
        {
            "match_id": 3869685,
            "match_date": "2022-12-18",
            "competition": {"competition_id": 43, "competition_name": "FIFA World Cup"},
            "season": {"season_id": 106, "season_name": "2022"},
            "home_team": {"home_team_name": "Argentina"},
            "away_team": {"away_team_name": "France"},
            "home_score": 3,
            "away_score": 3,
        }
    ]

    class _FakeResp:
        def __init__(self, body: list[dict]) -> None:
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps(self._body).encode("utf-8")

    def fake_urlopen(req, timeout=20):
        if req.full_url.endswith("matches/43/106.json"):
            return _FakeResp(matches_payload)
        if req.full_url.endswith("events/3869685.json"):
            return _FakeResp([{"id": "e-final"}])
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    with patch("football_match_analytics.loader.urllib.request.urlopen", side_effect=fake_urlopen):
        code = main(
            [
                "fetch-competition",
                "--competition-id",
                "43",
                "--season-id",
                "106",
                "--cache-dir",
                str(tmp_path),
                "--max-workers",
                "2",
            ]
        )
    out = capsys.readouterr().out
    assert code == 0
    assert "total=1 fetched=1 skipped=0" in out

    code_search = main(["search", "Argentina", "--cache-dir", str(tmp_path)])
    out_search = capsys.readouterr().out
    assert code_search == 0
    assert "3869685" in out_search
    assert "2022-12-18" in out_search
    assert "FIFA World Cup" in out_search
    assert "3 - 3" in out_search


def test_cli_search_competitions_fallback_and_empty(tmp_path: Path, capsys) -> None:
    assert main(["search", "Missing", "--cache-dir", str(tmp_path)]) == 0
    assert "No cached matches or competitions found" in capsys.readouterr().out

    (tmp_path / "competitions.json").write_text(
        json.dumps(
            [
                {
                    "competition_id": 43,
                    "season_id": 106,
                    "competition_name": "FIFA World Cup",
                    "season_name": "2022",
                    "country_name": "International",
                }
            ]
        ),
        encoding="utf-8",
    )
    assert main(["search", "World Cup", "--cache-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Matching cached competitions" in out
    assert "FIFA World Cup" in out


def test_cli_import_is_lazy_without_heavy_dependencies() -> None:
    import subprocess
    import sys

    code = (
        "import sys, football_match_analytics.cli as cli; "
        "cli.build_parser(); "
        "loaded = [m for m in ('pandas', 'matplotlib', 'sklearn') if m in sys.modules]; "
        "assert not loaded, loaded"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_cli_rejects_non_positive_numeric_flags(tmp_path: Path, capsys) -> None:
    cases = [
        ["search", "Argentina", "--cache-dir", str(tmp_path), "--limit", "0"],
        [
            "pass-network",
            FIXTURE,
            "--team",
            "Home FC",
            "--out",
            str(tmp_path / "pn.png"),
            "--min-passes",
            "0",
        ],
        ["xt", FIXTURE, "--top", "0"],
        ["similar", "Player 1-1", FIXTURE, "--top", "0"],
        [
            "fetch-competition",
            "--competition-id",
            "43",
            "--season-id",
            "106",
            "--cache-dir",
            str(tmp_path),
            "--max-workers",
            "0",
        ],
        ["fetch", "--match-id", "0", "--cache-dir", str(tmp_path)],
        [
            "fetch-competition",
            "--competition-id",
            "0",
            "--season-id",
            "106",
            "--cache-dir",
            str(tmp_path),
        ],
        [
            "fetch-competition",
            "--competition-id",
            "43",
            "--season-id",
            "-1",
            "--cache-dir",
            str(tmp_path),
        ],
    ]
    for argv in cases:
        code = main(argv)
        captured = capsys.readouterr()
        assert code == 1, f"Expected exit 1 for {argv}"
        assert "Traceback" not in captured.out
        assert "Traceback" not in captured.err
        assert ">= 1" in captured.out


def test_cli_handles_network_errors_cleanly(tmp_path: Path, capsys) -> None:
    import urllib.error

    with patch(
        "football_match_analytics.loader.urllib.request.urlopen",
        side_effect=urllib.error.URLError("offline"),
    ):
        code = main(["fetch", "--match-id", "3869685", "--cache-dir", str(tmp_path)])
    captured = capsys.readouterr()
    assert code == 1
    assert "Traceback" not in captured.out
    assert "Traceback" not in captured.err
    assert "offline" in captured.out

    http_err = urllib.error.HTTPError(
        "https://example.invalid/competitions.json", 404, "Not Found", {}, None
    )
    try:
        with patch(
            "football_match_analytics.loader.urllib.request.urlopen",
            side_effect=http_err,
        ):
            code_http = main(["search", "Argentina", "--refresh", "--cache-dir", str(tmp_path)])
    finally:
        http_err.close()
    captured_http = capsys.readouterr()
    assert code_http == 1
    assert "Traceback" not in captured_http.out
    assert "404" in captured_http.out


def test_cli_recovers_corrupt_cache_and_rejects_non_dict_json(tmp_path: Path, capsys) -> None:
    matches_file = tmp_path / "matches" / "43" / "106.json"
    matches_file.parent.mkdir(parents=True)
    matches_file.write_text(
        json.dumps(
            [
                {
                    "match_id": 3869685,
                    "match_date": "2022-12-18",
                    "competition": {"competition_id": 43, "competition_name": "FIFA World Cup"},
                    "season": {"season_id": 106, "season_name": "2022"},
                    "home_team": {"home_team_name": "Argentina"},
                    "away_team": {"away_team_name": "France"},
                    "home_score": 3,
                    "away_score": 3,
                }
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "cache_index.sqlite").write_bytes(b"corrupt")

    code = main(["search", "Argentina", "--cache-dir", str(tmp_path)])
    captured = capsys.readouterr()
    assert code == 0
    assert "3869685" in captured.out
    assert "Traceback" not in captured.err

    bad_json = tmp_path / "non_dict.json"
    bad_json.write_text("[1, 2]", encoding="utf-8")
    bad_code = main(["analyze", str(bad_json)])
    bad_captured = capsys.readouterr()
    assert bad_code == 1
    assert "Traceback" not in bad_captured.out
    assert "Traceback" not in bad_captured.err


def test_cli_search_handles_locked_sqlite_without_deleting_or_traceback(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import sqlite3

    db_path = tmp_path / "cache_index.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE sentinel (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    def raise_locked(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("football_match_analytics.loader._sync_cache_index_conn", raise_locked)
    code = main(["search", "Argentina", "--cache-dir", str(tmp_path)])
    captured = capsys.readouterr()
    assert code == 1
    assert db_path.is_file()
    assert "locked" in captured.out
    assert "Traceback" not in captured.out
    assert "Traceback" not in captured.err
