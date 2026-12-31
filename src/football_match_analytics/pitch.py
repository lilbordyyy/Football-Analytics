"""Dark-mode matplotlib renderers for football analytics."""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle

BG_OUTER = "#0D1117"
BG_PITCH = "#161B22"
LINE_COLOR = "#30363D"
TEXT_PRIMARY = "#E6EDF3"
TEXT_MUTED = "#8B949E"
GOAL_COLOR = "#3FB950"
SHOT_COLOR = "#58A6FF"
TEAM_COLORS = ("#58A6FF", "#3FB950", "#F0883E", "#BC8CFF", "#F778BA")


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


def _draw_full_pitch(ax) -> None:
    """Draw a full StatsBomb 120x80 pitch."""
    ax.set_facecolor(BG_PITCH)
    ax.add_patch(Rectangle((0, 0), 120, 80, fill=False, edgecolor=LINE_COLOR, linewidth=1.6))
    ax.plot([60, 60], [0, 80], color=LINE_COLOR, linewidth=1.2)
    ax.add_patch(Arc((60, 40), width=20, height=20, color=LINE_COLOR, linewidth=1.2))
    ax.scatter([60], [40], s=12, color=LINE_COLOR, zorder=2)
    for x, direction in ((0, 1), (120, -1)):
        ax.add_patch(
            Rectangle((x if direction > 0 else x - 18, 18), 18, 44, fill=False,
                      edgecolor=LINE_COLOR, linewidth=1.2)
        )
        ax.add_patch(
            Rectangle((x if direction > 0 else x - 6, 30), 6, 20, fill=False,
                      edgecolor=LINE_COLOR, linewidth=1.2)
        )
        spot_x = 12 if direction > 0 else 108
        ax.scatter([spot_x], [40], s=10, color=LINE_COLOR, zorder=2)
        theta1, theta2 = ((-53, 53) if direction > 0 else (127, 233))
        ax.add_patch(
            Arc((spot_x, 40), width=20, height=20, theta1=theta1, theta2=theta2,
                color=LINE_COLOR, linewidth=1.2)
        )
    ax.set_xlim(-2, 122)
    ax.set_ylim(-2, 82)
    ax.set_aspect("equal")
    ax.axis("off")


def _save_figure_atomic(fig: Figure, output_path: Path | str) -> Path:
    """Save a matplotlib figure as a PNG, replacing the destination atomically."""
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


def _coerce_goal_mask(series: pd.Series) -> pd.Series:
    """Coerce goal-indicator values to a numpy bool Series without FutureWarning."""
    if pd.api.types.is_bool_dtype(series):
        return pd.Series(
            series.to_numpy(dtype=bool, na_value=False),
            index=series.index,
            dtype=bool,
        )
    values: list[bool] = []
    for val in series.tolist():
        if val is None or pd.isna(val):
            values.append(False)
        elif isinstance(val, (bool, np.bool_)):
            values.append(bool(val))
        elif isinstance(val, (int, float, np.integer, np.floating)):
            fval = float(val)
            values.append(math.isfinite(fval) and fval != 0.0)
        elif isinstance(val, str):
            text = val.strip().casefold()
            if text in ("1", "true", "yes"):
                values.append(True)
            elif text in ("0", "false", "no", ""):
                values.append(False)
            else:
                try:
                    fval = float(text)
                    values.append(math.isfinite(fval) and fval != 0.0)
                except ValueError:
                    values.append(False)
        else:
            values.append(bool(val))
    return pd.Series(values, index=series.index, dtype=bool)


def render_shot_map(
    shots_df: pd.DataFrame,
    output_path: Path | str,
    title: str = "Match Shot Map",
    xg_col: str = "statsbomb_xg",
    include_shootout: bool = False,
) -> Path:
    """Render an attacking-half dark-mode shot map PNG atomically."""
    display_shots = shots_df.copy()
    if not include_shootout:
        if "period" in display_shots.columns:
            display_shots = display_shots.loc[~display_shots["period"].eq(5).fillna(False)]
        if "is_shootout" in display_shots.columns:
            display_shots = display_shots.loc[
                ~display_shots["is_shootout"].eq(True).fillna(False)
            ]

    if not display_shots.empty and {"x", "y"}.issubset(display_shots.columns):
        x_num = pd.to_numeric(display_shots["x"], errors="coerce").astype(float)
        y_num = pd.to_numeric(display_shots["y"], errors="coerce").astype(float)
        finite_xy = np.isfinite(x_num) & np.isfinite(y_num)
        display_shots = display_shots.loc[finite_xy].copy()
        display_shots["x"] = x_num.loc[finite_xy]
        display_shots["y"] = y_num.loc[finite_xy]

    fig = Figure(figsize=(8.6, 5.8), dpi=160, facecolor=BG_OUTER)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    _draw_attacking_half(ax)

    n_shots = int(len(display_shots))
    is_goal_all = (
        _coerce_goal_mask(display_shots["is_goal"])
        if (n_shots and "is_goal" in display_shots.columns)
        else pd.Series(False, index=display_shots.index, dtype=bool)
    )
    n_goals = int(is_goal_all.sum()) if n_shots else 0
    xg_numeric: pd.Series | None = None
    if n_shots and xg_col in display_shots.columns:
        raw_xg = pd.to_numeric(display_shots[xg_col], errors="coerce").astype(float)
        xg_numeric = raw_xg.where(np.isfinite(raw_xg), np.nan)
    total_xg = float(xg_numeric.fillna(0.0).sum()) if xg_numeric is not None else 0.0

    if n_shots:
        xg_vals = (
            xg_numeric.fillna(0.05).clip(lower=0.02, upper=1.0)
            if xg_numeric is not None
            else pd.Series([0.08] * n_shots, index=display_shots.index)
        )
        sizes = 40.0 + xg_vals * 420.0
        is_goal = is_goal_all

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
    return _save_figure_atomic(fig, output_path)


def render_calibration_curve(
    y_true: Any,
    model_probs: Any,
    output_path: Path | str,
    statsbomb_xg: Any = None,
    title: str = "xG Calibration Curve",
    n_bins: int = 8,
    model_label: str = "Model xG",
) -> Path:
    """Render a dark-mode reliability curve PNG comparing predicted xG vs StatsBomb xG."""
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import brier_score_loss

    fig = Figure(figsize=(7.2, 5.8), dpi=160, facecolor=BG_OUTER)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor(BG_PITCH)

    for spine in ax.spines.values():
        spine.set_color(LINE_COLOR)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    ax.grid(color=LINE_COLOR, linestyle=":", linewidth=0.8, alpha=0.7)
    ax.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        linestyle="--",
        color=TEXT_MUTED,
        linewidth=1.2,
        label="Perfect calibration",
    )

    y_arr = pd.to_numeric(pd.Series(y_true), errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    plotted = False
    series = [(model_probs, model_label, SHOT_COLOR, "o")]
    if statsbomb_xg is not None:
        series.append((statsbomb_xg, "StatsBomb xG", GOAL_COLOR, "s"))

    for raw_probs, label, color, marker in series:
        p_arr = pd.to_numeric(pd.Series(raw_probs), errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        if len(p_arr) != len(y_arr):
            raise ValueError(
                f"Length mismatch for {label}: expected {len(y_arr)}, got {len(p_arr)}"
            )
        valid = np.isfinite(y_arr) & np.isfinite(p_arr)
        y_valid = y_arr[valid].astype(int)
        p_valid = np.clip(p_arr[valid], 0.0, 1.0)
        if len(y_valid) < 2 or len(np.unique(y_valid)) < 2:
            continue
        frac_pos, mean_pred = calibration_curve(
            y_valid, p_valid, n_bins=n_bins, strategy="uniform"
        )
        brier = brier_score_loss(y_valid, p_valid)
        ax.plot(
            mean_pred,
            frac_pos,
            marker=marker,
            linewidth=2.0,
            color=color,
            label=f"{label} (Brier={brier:.3f})",
        )
        plotted = True

    if not plotted:
        ax.text(
            0.5,
            0.5,
            "Insufficient data or class variety for calibration",
            color=TEXT_MUTED,
            fontsize=10,
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Mean Predicted xG", color=TEXT_PRIMARY, fontsize=10)
    ax.set_ylabel("Observed Goal Fraction", color=TEXT_PRIMARY, fontsize=10)

    legend = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor=BG_OUTER,
        edgecolor=LINE_COLOR,
        labelcolor=TEXT_PRIMARY,
        fontsize=9,
    )
    legend.get_frame().set_linewidth(0.8)

    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=14, fontweight="bold", y=0.95)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.88, bottom=0.12)
    return _save_figure_atomic(fig, output_path)


def render_xg_timeline(
    shots_df: pd.DataFrame,
    output_path: Path | str,
    title: str = "Cumulative xG Timeline",
    xg_col: str = "statsbomb_xg",
) -> Path:
    """Render a per-team cumulative xG timeline, excluding penalty shootouts."""
    fig = Figure(figsize=(10, 5.5), dpi=160, facecolor=BG_OUTER)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor(BG_PITCH)

    shots = shots_df.reset_index(drop=True)
    if "period" in shots.columns:
        shots = shots.loc[~shots["period"].eq(5).fillna(False)]
    if "is_shootout" in shots.columns:
        shots = shots.loc[~shots["is_shootout"].eq(True).fillna(False)]

    if not shots.empty:
        minute_values = (
            shots["minute"] if "minute" in shots.columns else pd.Series(0, index=shots.index)
        )
        minute_num = pd.to_numeric(minute_values, errors="coerce").astype(float)
        shots["_minute"] = minute_num.where(np.isfinite(minute_num), 0.0)
        if "second" in shots.columns:
            seconds = pd.to_numeric(shots["second"], errors="coerce").astype(float)
            shots["_minute"] += seconds.where(np.isfinite(seconds), 0.0) / 60
        xg_values = shots[xg_col] if xg_col in shots.columns else pd.Series(0, index=shots.index)
        xg_num = pd.to_numeric(xg_values, errors="coerce").astype(float)
        shots["_xg"] = xg_num.where(np.isfinite(xg_num), 0.0)
        shots["_team"] = (
            shots["team"].fillna("Unknown") if "team" in shots.columns else "Team"
        )
        shots["_goal"] = (
            _coerce_goal_mask(shots["is_goal"])
            if "is_goal" in shots.columns
            else pd.Series(False, index=shots.index, dtype=bool)
        )
        if "period" in shots.columns:
            shots["_period"] = pd.to_numeric(shots["period"], errors="coerce").fillna(1).astype(int)
            shots = shots.sort_values(["_period", "_minute"], kind="stable")
            prev_end = 0.0
            adjusted_parts: list[pd.Series] = []
            for _, p_group in shots.groupby("_period", sort=True):
                mins = p_group["_minute"].astype(float)
                p_min = float(mins.min())
                shift = max(0.0, prev_end - p_min)
                adj = mins + shift
                adjusted_parts.append(adj)
                prev_end = float(adj.max())
            shots["_minute"] = pd.concat(adjusted_parts).reindex(shots.index)
        else:
            shots = shots.sort_values("_minute", kind="stable")
        for index, (team, team_shots) in enumerate(shots.groupby("_team", sort=False)):
            color = TEAM_COLORS[index % len(TEAM_COLORS)]
            team_shots = team_shots.copy()
            team_shots["_cum_xg"] = team_shots["_xg"].cumsum()
            minutes = team_shots["_minute"].astype(float).tolist()
            cumulative = team_shots["_cum_xg"].astype(float).tolist()
            ax.step(
                [0.0, *minutes],
                [0.0, *cumulative],
                where="post",
                color=color,
                linewidth=2.2,
                label=str(team),
            )
            goals = team_shots["_goal"]
            if goals.any():
                ax.scatter(
                    team_shots.loc[goals, "_minute"],
                    team_shots.loc[goals, "_cum_xg"],
                    marker="*",
                    s=90,
                    color=color,
                    edgecolors=TEXT_PRIMARY,
                    linewidths=0.6,
                    zorder=3,
                )
        if ax.lines:
            ax.legend(
                facecolor=BG_OUTER,
                edgecolor=LINE_COLOR,
                labelcolor=TEXT_PRIMARY,
            )
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    else:
        ax.text(
            0.5,
            0.5,
            "No shots to display",
            color=TEXT_MUTED,
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_xlabel("Match minutes", color=TEXT_MUTED)
    ax.set_ylabel("Cumulative xG", color=TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED)
    ax.grid(color=LINE_COLOR, alpha=0.65, linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_color(LINE_COLOR)
    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=15, fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.13)
    return _save_figure_atomic(fig, output_path)


def render_pass_network(
    passes_df: pd.DataFrame,
    output_path: Path | str,
    team: str,
    title: str | None = None,
    min_passes: int = 2,
) -> Path:
    """Render a team's completed-pass network on a full dark-mode pitch."""
    if min_passes < 1:
        raise ValueError("min_passes must be >= 1")
    fig = Figure(figsize=(10, 7), dpi=160, facecolor=BG_OUTER)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    _draw_full_pitch(ax)

    needed = {"team", "completed", "player", "x", "y"}
    if needed.issubset(passes_df.columns):
        completed = passes_df.loc[
            passes_df["team"].eq(team).fillna(False)
            & passes_df["completed"].eq(True).fillna(False)
        ].copy()
    else:
        completed = passes_df.iloc[0:0].copy()

    positions = pd.DataFrame(columns=["x", "y", "passes"])
    if not completed.empty:
        completed["x"] = pd.to_numeric(completed["x"], errors="coerce").astype(float)
        completed["y"] = pd.to_numeric(completed["y"], errors="coerce").astype(float)
        completed = completed.loc[
            np.isfinite(completed["x"]) & np.isfinite(completed["y"])
        ].dropna(subset=["player"])
        if not completed.empty:
            positions = completed.groupby("player").agg(
                x=("x", "mean"),
                y=("y", "mean"),
                passes=("player", "size"),
            )

    if not positions.empty:
        if "recipient" in completed.columns:
            valid_edges = completed.dropna(subset=["player", "recipient"])
            valid_edges = valid_edges.loc[
                valid_edges["recipient"].astype(str).str.strip().ne("")
                & valid_edges["player"].ne(valid_edges["recipient"])
            ]
            edge_counts = valid_edges.groupby(["player", "recipient"], sort=False).size()
            edge_counts = edge_counts[edge_counts >= min_passes]
            for (sender, recipient), count in edge_counts.items():
                if sender not in positions.index or recipient not in positions.index:
                    continue
                start = positions.loc[sender, ["x", "y"]].to_numpy(dtype=float)
                end = positions.loc[recipient, ["x", "y"]].to_numpy(dtype=float)
                ax.add_patch(
                    FancyArrowPatch(
                        start,
                        end,
                        arrowstyle="-|>",
                        mutation_scale=10,
                        connectionstyle="arc3,rad=0.08",
                        color=SHOT_COLOR,
                        alpha=0.55,
                        linewidth=min(6.0, 0.8 + float(count) * 0.45),
                        zorder=2,
                    )
                )
        ax.scatter(
            positions["x"],
            positions["y"],
            s=np.clip(80.0 + np.sqrt(positions["passes"]) * 55.0, 80.0, 650.0),
            color=GOAL_COLOR,
            edgecolors=TEXT_PRIMARY,
            linewidths=0.8,
            zorder=3,
        )
        for player, position in positions.iterrows():
            ax.annotate(
                str(player),
                (position["x"], position["y"]),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color=TEXT_PRIMARY,
                fontsize=8,
                zorder=4,
            )
    else:
        ax.text(
            0.5,
            0.5,
            "No completed passes to display",
            color=TEXT_MUTED,
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    fig.suptitle(
        title or f"{team} Pass Network",
        color=TEXT_PRIMARY,
        fontsize=15,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.04, right=0.96, top=0.91, bottom=0.04)
    return _save_figure_atomic(fig, output_path)
