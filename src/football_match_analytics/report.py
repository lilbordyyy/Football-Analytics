"""Self-contained dark-mode HTML match dossiers."""

from __future__ import annotations

import base64
import os
import tempfile
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from football_match_analytics.events import (
    extract_passes,
    extract_shots,
    summarize_match,
)
from football_match_analytics.pitch import (
    render_pass_network,
    render_shot_map,
    render_xg_timeline,
)


def _png_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _summary_cards(summary: pd.DataFrame) -> str:
    has_shootout = "shootout_goals" in summary.columns
    cards: list[str] = []
    for _, row in summary.iterrows():
        shootout_html = (
            f"<div><dt>Shootout goals</dt><dd>{int(row['shootout_goals'])}</dd></div>"
            if has_shootout
            else ""
        )
        cards.append(
            "<article class='team-card'>"
            f"<h3>{escape(str(row['team']))}</h3>"
            "<dl>"
            f"<div><dt>Goals</dt><dd>{int(row['goals'])}</dd></div>"
            f"<div><dt>Shots</dt><dd>{int(row['shots'])}</dd></div>"
            f"<div><dt>xG</dt><dd>{float(row['statsbomb_xg']):.2f}</dd></div>"
            f"<div><dt>Pass accuracy</dt><dd>{float(row['pass_accuracy']):.1%}</dd></div>"
            f"<div><dt>Progressive passes</dt><dd>{int(row['progressive_passes'])}</dd></div>"
            f"{shootout_html}"
            "</dl></article>"
        )
    return "".join(cards)


def generate_match_report(
    events: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    """Render a portable dark-mode HTML dossier with embedded PNG visualizations."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    shots = extract_shots(events)
    passes = extract_passes(events)
    summary = summarize_match(events)
    teams = sorted(set(shots["team"].tolist()) | set(passes["team"].tolist()))
    title = "Match Dossier"
    if len(teams) == 2:
        title = f"{teams[0]} vs {teams[1]}"

    sections: list[str] = []
    with tempfile.TemporaryDirectory(prefix="fma_report_") as temp_dir:
        temp = Path(temp_dir)

        shot_path = render_shot_map(shots, temp / "shots.png", title="Match Shot Map")
        sections.append(
            "<section><h2>Match Shot Map</h2>"
            f"<img src='{_png_data_uri(shot_path)}' alt='Match shot map'></section>"
        )

        timeline_path = render_xg_timeline(
            shots,
            temp / "timeline.png",
            title="Cumulative xG Timeline",
        )
        sections.append(
            "<section><h2>Cumulative xG Timeline</h2>"
            f"<img src='{_png_data_uri(timeline_path)}' alt='Cumulative xG timeline'></section>"
        )

        for index, team in enumerate(teams):
            if len(teams) > 1:
                team_shots = shots.loc[shots["team"] == team]
                team_shot_path = render_shot_map(
                    team_shots,
                    temp / f"shots_{index}.png",
                    title=f"{team} Shot Map",
                )
                sections.append(
                    "<section>"
                    f"<h2>{escape(str(team))} Shot Map</h2>"
                    f"<img src='{_png_data_uri(team_shot_path)}' "
                    f"alt='{escape(str(team))} shot map'>"
                    "</section>"
                )
            network_path = render_pass_network(
                passes,
                temp / f"passes_{index}.png",
                team=team,
                min_passes=2,
            )
            sections.append(
                "<section>"
                f"<h2>{escape(str(team))} Pass Network</h2>"
                f"<img src='{_png_data_uri(network_path)}' alt='{escape(str(team))} pass network'>"
                "</section>"
            )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; img-src data:; style-src 'unsafe-inline';">
<title>{escape(title)}</title>
<style>
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #0D1117; color: #E6EDF3; font-family: system-ui, sans-serif; }}
main {{ max-width: 1100px; margin: 0 auto; padding: 28px 20px 48px; }}
h1 {{ margin: 0 0 24px; }}
h2 {{ color: #E6EDF3; margin: 0 0 14px; }}
.team-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 16px;
}}
.team-card {{ background: #161B22; border: 1px solid #30363D; border-radius: 10px; padding: 18px; }}
.team-card h3 {{ margin-top: 0; }}
dl {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }}
dt {{ color: #8B949E; font-size: 12px; }}
dd {{ margin: 2px 0 0; font-size: 21px; font-weight: 700; }}
section {{
  background: #161B22;
  border: 1px solid #30363D;
  border-radius: 10px;
  margin-top: 18px;
  padding: 18px;
}}
section img {{ display: block; width: 100%; height: auto; border-radius: 6px; }}
</style>
</head>
<body><main>
<h1>{escape(title)}</h1>
<div class="team-grid">{_summary_cards(summary)}</div>
{''.join(sections)}
</main></body>
</html>
"""
    fd, temp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".html", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(html)
        os.replace(temp_name, out_path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return out_path
