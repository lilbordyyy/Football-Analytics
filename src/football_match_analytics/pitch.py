"""Dark-mode matplotlib pitch renderer for shot maps."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Rectangle

BG_OUTER = "#0D1117"
BG_PITCH = "#161B22"
LINE_COLOR = "#30363D"
TEXT_PRIMARY = "#E6EDF3"
TEXT_MUTED = "#8B949E"
GOAL_COLOR = "#3FB950"
SHOT_COLOR = "#58A6FF"


def _draw_attacking_half(ax) -> None:
    """Draw the attacking half (x in [60, 120], y in [0, 80]) in StatsBomb coordinates."""
    ax.set_facecolor(BG_PITCH)
    # Pitch outline
    ax.plot([60, 120, 120, 60, 60], [0, 0, 80, 80, 0], color=LINE_COLOR, linewidth=1.6)
    # Penalty box (18-yard)
    ax.add_patch(Rectangle((102, 18), 18, 44, fill=False, edgecolor=LINE_COLOR, linewidth=1.4))
    # 6-yard box
    ax.add_patch(Rectangle((114, 30), 6, 20, fill=False, edgecolor=LINE_COLOR, linewidth=1.4))
    # Goal frame
    ax.add_patch(Rectangle((120, 36), 2.2, 8, fill=False, edgecolor=TEXT_MUTED, linewidth=1.5))
    # Penalty spot and arc
    ax.scatter([108], [40], s=14, color=LINE_COLOR, zorder=2)
    ax.add_patch(
        Arc((108, 40), width=20, height=20, angle=0, theta1=127, theta2=233, color=LINE_COLOR)
    )
    # Center circle half-arc
    ax.add_patch(
        Arc((60, 40), width=20, height=20, angle=0, theta1=-90, theta2=90, color=LINE_COLOR)
    )
    ax.set_xlim(58, 124)
    ax.set_ylim(-2, 82)
    ax.set_aspect("equal")
    ax.axis("off")


def render_shot_map(
    shots_df: pd.DataFrame,
    output_path: Path | str,
    title: str = "Match Shot Map",
    xg_col: str = "statsbomb_xg",
    include_shootout: bool = False,
) -> Path:
    """Render an attacking-half dark-mode shot map PNG atomically."""
    display_shots = shots_df
    if not include_shootout and "is_shootout" in shots_df.columns:
        display_shots = shots_df.loc[~shots_df["is_shootout"].fillna(False)]

    fig = Figure(figsize=(8.6, 5.8), dpi=160, facecolor=BG_OUTER)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    _draw_attacking_half(ax)

    n_shots = int(len(display_shots))
    n_goals = int(display_shots["is_goal"].sum()) if n_shots else 0
    total_xg = (
        float(display_shots[xg_col].sum())
        if (n_shots and xg_col in display_shots.columns)
        else 0.0
    )

    if n_shots:
        xg_vals = (
            display_shots[xg_col].fillna(0.05).clip(lower=0.02, upper=1.0)
            if xg_col in display_shots.columns
            else pd.Series([0.08] * n_shots, index=display_shots.index)
        )
        sizes = 40.0 + xg_vals * 420.0
        is_goal = display_shots["is_goal"].astype(bool)

        misses = display_shots[~is_goal]
        if not misses.empty:
            ax.scatter(
                misses["x"],
                misses["y"],
                s=sizes[~is_goal],
                color=SHOT_COLOR,
                alpha=0.55,
                edgecolors=TEXT_PRIMARY,
                linewidths=0.6,
                label="Shot (non-goal)",
                zorder=3,
            )

        goals = display_shots[is_goal]
        if not goals.empty:
            ax.scatter(
                goals["x"],
                goals["y"],
                s=sizes[is_goal],
                color=GOAL_COLOR,
                alpha=0.92,
                edgecolors=TEXT_PRIMARY,
                linewidths=1.0,
                label="Goal",
                zorder=4,
            )

        legend = ax.legend(
            loc="lower left",
            frameon=True,
            facecolor=BG_OUTER,
            edgecolor=LINE_COLOR,
            labelcolor=TEXT_PRIMARY,
            fontsize=9,
        )
        legend.get_frame().set_linewidth(0.8)

    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=15, fontweight="bold", y=0.95)
    fig.text(
        0.5,
        0.04,
        f"Shots: {n_shots}  ·  Goals: {n_goals}  ·  Total xG: {total_xg:.2f}  ·  Size = xG",
        color=TEXT_MUTED,
        fontsize=9.5,
        ha="center",
    )
    fig.subplots_adjust(left=0.04, right=0.96, top=0.89, bottom=0.09)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".png", dir=str(out_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        fig.savefig(tmp_path, format="png", facecolor=BG_OUTER, dpi=160)
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path
