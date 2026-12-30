"""Tests for the self-contained match dossier."""

from pathlib import Path

from football_match_analytics.cli import main
from football_match_analytics.loader import load_events_from_file
from football_match_analytics.report import generate_match_report

FIXTURE = Path(__file__).parent / "fixtures" / "sample_match_events.json"


def test_generate_match_report_is_portable(tmp_path: Path) -> None:
    out = tmp_path / "match.html"
    result = generate_match_report(load_events_from_file(FIXTURE), out)
    html = result.read_text(encoding="utf-8")

    assert result == out
    assert "<!doctype html>" in html
    assert "Content-Security-Policy" in html
    assert "data:image/png;base64," in html
    assert "http://" not in html
    assert "https://" not in html
    assert "<script" not in html
    assert "Match Shot Map" in html
    assert "Home FC Shot Map" in html
    assert "Away FC Shot Map" in html
    assert "Cumulative xG Timeline" in html
    assert "Pass Network" in html
    assert "style=" not in html


def test_cli_report_and_similar(tmp_path: Path, capsys) -> None:
    out = tmp_path / "dossier.html"
    assert main(["report", str(FIXTURE), "--out", str(out)]) == 0
    assert out.is_file()
    assert "Saved match dossier" in capsys.readouterr().out

    assert main(["similar", "Player 1-1", str(FIXTURE), "--top", "3"]) == 0
    output = capsys.readouterr().out
    assert "rank" in output
    assert "distance" in output


def test_generate_match_report_renders_shootout_goals(tmp_path: Path) -> None:
    events = [
        *load_events_from_file(FIXTURE),
        {
            "id": "so-1",
            "period": 5,
            "minute": 120,
            "type": {"name": "Shot"},
            "team": {"name": "Home FC"},
            "player": {"name": "Player 1-1"},
            "location": [108.0, 40.0],
            "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.78},
        },
    ]
    out = tmp_path / "shootout.html"
    generate_match_report(events, out)
    html = out.read_text(encoding="utf-8")
    assert "Shootout goals" in html
