"""12x8 Markov Expected Threat (xT) grid model and action scoring."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_match_analytics.events import PITCH_LENGTH, PITCH_WIDTH, _parse_xy, _safe_int

XT_N_X = 12
XT_N_Y = 8
XT_CONTRIBUTOR_COLUMNS = ["team", "player", "actions", "total_xt", "mean_xt"]


def _validate_grid(xt_grid: np.ndarray) -> np.ndarray:
    grid = np.asarray(xt_grid, dtype=np.float64)
    if grid.ndim != 2 or grid.shape[0] < 1 or grid.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D xT grid, got shape {grid.shape}.")
    if not np.all(np.isfinite(grid)) or np.any(grid < 0.0):
        raise ValueError("xT grid values must be finite and non-negative.")
    return grid


def _coords_to_cells(
    xs: np.ndarray,
    ys: np.ndarray,
    n_x: int = XT_N_X,
    n_y: int = XT_N_Y,
) -> tuple[np.ndarray, np.ndarray]:
    """Map pitch (x, y) arrays to integer (iy, ix) grid cell indices."""
    ix = np.clip(np.floor((xs / PITCH_LENGTH) * n_x).astype(np.int64), 0, n_x - 1)
    iy = np.clip(np.floor((ys / PITCH_WIDTH) * n_y).astype(np.int64), 0, n_y - 1)
    return iy, ix


def location_to_cell(
    x: float,
    y: float,
    n_x: int = XT_N_X,
    n_y: int = XT_N_Y,
) -> tuple[int, int]:
    """Map a single pitch (x, y) coordinate to a (row_y, col_x) grid index."""
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Coordinates x and y must be finite.")
    iy, ix = _coords_to_cells(
        np.asarray([x], dtype=np.float64),
        np.asarray([y], dtype=np.float64),
        n_x=n_x,
        n_y=n_y,
    )
    return int(iy[0]), int(ix[0])


def train_xt_grid(
    events: list[dict[str, Any]],
    n_x: int = XT_N_X,
    n_y: int = XT_N_Y,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit a Karun Singh Markov xT grid from StatsBomb events using vectorized NumPy."""
    if n_x < 1 or n_y < 1:
        raise ValueError("Grid dimensions n_x and n_y must be positive.")
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be positive.")

    n_cells = n_y * n_x
    shot_counts_l = [0.0] * n_cells
    goal_counts_l = [0.0] * n_cells
    move_counts_l = [0.0] * n_cells
    trans_counts_l = [0.0] * (n_cells * n_cells)

    max_x = n_x - 1
    max_y = n_y - 1
    floor = math.floor

    for ev in events:
        ev_type_obj = ev.get("type")
        if not isinstance(ev_type_obj, dict):
            continue
        ev_type = ev_type_obj.get("name")
        if ev_type == "Pass":
            xy = _parse_xy(ev.get("location"))
            p = ev.get("pass") or {}
            end_xy = _parse_xy(p.get("end_location"))
            if xy is None or end_xy is None:
                continue
            sx = floor((xy[0] / PITCH_LENGTH) * n_x)
            if sx < 0:
                sx = 0
            elif sx > max_x:
                sx = max_x
            sy = floor((xy[1] / PITCH_WIDTH) * n_y)
            if sy < 0:
                sy = 0
            elif sy > max_y:
                sy = max_y
            s_cell = sy * n_x + sx
            move_counts_l[s_cell] += 1.0
            if p.get("outcome") is None:
                ex = floor((end_xy[0] / PITCH_LENGTH) * n_x)
                if ex < 0:
                    ex = 0
                elif ex > max_x:
                    ex = max_x
                ey = floor((end_xy[1] / PITCH_WIDTH) * n_y)
                if ey < 0:
                    ey = 0
                elif ey > max_y:
                    ey = max_y
                trans_counts_l[s_cell * n_cells + (ey * n_x + ex)] += 1.0
        elif ev_type == "Carry":
            xy = _parse_xy(ev.get("location"))
            carry = ev.get("carry") or {}
            end_xy = _parse_xy(carry.get("end_location"))
            if xy is None or end_xy is None:
                continue
            sx = floor((xy[0] / PITCH_LENGTH) * n_x)
            if sx < 0:
                sx = 0
            elif sx > max_x:
                sx = max_x
            sy = floor((xy[1] / PITCH_WIDTH) * n_y)
            if sy < 0:
                sy = 0
            elif sy > max_y:
                sy = max_y
            ex = floor((end_xy[0] / PITCH_LENGTH) * n_x)
            if ex < 0:
                ex = 0
            elif ex > max_x:
                ex = max_x
            ey = floor((end_xy[1] / PITCH_WIDTH) * n_y)
            if ey < 0:
                ey = 0
            elif ey > max_y:
                ey = max_y
            s_cell = sy * n_x + sx
            move_counts_l[s_cell] += 1.0
            trans_counts_l[s_cell * n_cells + (ey * n_x + ex)] += 1.0
        elif ev_type == "Shot":
            xy = _parse_xy(ev.get("location"))
            if xy is None:
                continue
            period = _safe_int(ev.get("period"), 1)
            if period == 5:
                continue
            sx = floor((xy[0] / PITCH_LENGTH) * n_x)
            if sx < 0:
                sx = 0
            elif sx > max_x:
                sx = max_x
            sy = floor((xy[1] / PITCH_WIDTH) * n_y)
            if sy < 0:
                sy = 0
            elif sy > max_y:
                sy = max_y
            s_cell = sy * n_x + sx
            shot_counts_l[s_cell] += 1.0
            shot = ev.get("shot") or {}
            if (shot.get("outcome") or {}).get("name") == "Goal":
                goal_counts_l[s_cell] += 1.0

    shot_counts = np.asarray(shot_counts_l, dtype=np.float64)
    goal_counts = np.asarray(goal_counts_l, dtype=np.float64)
    move_counts = np.asarray(move_counts_l, dtype=np.float64)
    trans_counts = np.asarray(trans_counts_l, dtype=np.float64).reshape((n_cells, n_cells))

    total_actions = shot_counts + move_counts
    p_shoot = np.divide(shot_counts, total_actions, out=np.zeros(n_cells), where=total_actions > 0)
    p_move = np.divide(move_counts, total_actions, out=np.zeros(n_cells), where=total_actions > 0)
    g = np.divide(goal_counts, shot_counts, out=np.zeros(n_cells), where=shot_counts > 0)
    trans_probs = np.divide(
        trans_counts,
        move_counts[:, None],
        out=np.zeros((n_cells, n_cells), dtype=np.float64),
        where=move_counts[:, None] > 0,
    )

    xt = np.zeros(n_cells, dtype=np.float64)
    direct_reward = p_shoot * g
    converged = False
    max_delta = 0.0
    iterations = 0

    for step in range(1, max_iter + 1):
        iterations = step
        xt_next = direct_reward + p_move * (trans_probs @ xt)
        max_delta = float(np.max(np.abs(xt_next - xt)))
        xt = xt_next
        if max_delta < tol:
            converged = True
            break

    info: dict[str, Any] = {
        "shape": (n_y, n_x),
        "iterations": iterations,
        "max_delta": max_delta,
        "converged": converged,
        "n_shots": int(shot_counts.sum()),
        "n_moves": int(move_counts.sum()),
    }
    return xt.reshape((n_y, n_x)), info


def save_xt_grid(xt_grid: np.ndarray, path: Path | str) -> Path:
    """Atomically save a 2D xT grid to JSON."""
    grid = _validate_grid(xt_grid)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"shape": list(grid.shape), "grid": grid.tolist()}
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(out.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out


def load_xt_grid(path: Path | str) -> np.ndarray:
    """Load and validate a 2D xT grid from JSON."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"xT grid file not found: {in_path}")
    data = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "grid" not in data:
        raise ValueError(f"Expected JSON object with 'grid' key in {in_path}")
    return _validate_grid(np.asarray(data["grid"], dtype=np.float64))


def score_xt(df: pd.DataFrame, xt_grid: np.ndarray) -> pd.DataFrame:
    """Attach `xt_added` per action row using start and end coordinates."""
    grid = _validate_grid(xt_grid)
    n_y, n_x = grid.shape
    scored = df.copy()
    if scored.empty:
        scored["xt_added"] = pd.Series(dtype="float64")
        return scored

    sx = pd.to_numeric(scored["x"], errors="coerce").to_numpy(dtype=np.float64)
    sy = pd.to_numeric(scored["y"], errors="coerce").to_numpy(dtype=np.float64)
    ex = pd.to_numeric(scored["end_x"], errors="coerce").to_numpy(dtype=np.float64)
    ey = pd.to_numeric(scored["end_y"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(ex) & np.isfinite(ey)

    xt_added = np.full(len(scored), np.nan, dtype=np.float64)
    if valid.any():
        s_iy, s_ix = _coords_to_cells(sx[valid], sy[valid], n_x=n_x, n_y=n_y)
        e_iy, e_ix = _coords_to_cells(ex[valid], ey[valid], n_x=n_x, n_y=n_y)
        xt_added[valid] = grid[e_iy, e_ix] - grid[s_iy, s_ix]
    if "completed" in scored.columns:
        completed = scored["completed"].ne(False).fillna(True).to_numpy(dtype=bool)
        xt_added = np.where(completed, xt_added, 0.0)
    scored["xt_added"] = xt_added
    return scored


def summarize_xt_contributors(actions_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Aggregate top xT contributors per team and player."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    if actions_df.empty:
        return pd.DataFrame(columns=XT_CONTRIBUTOR_COLUMNS)

    df = actions_df.copy()
    if "completed" in df.columns:
        df = df.loc[df["completed"].ne(False).fillna(True)]
    if "xt_added" in df.columns:
        xt_vals = pd.to_numeric(df["xt_added"], errors="coerce").to_numpy(dtype=np.float64)
        mask = np.isfinite(xt_vals)
        df = df.loc[mask].copy()
        df["xt_added"] = xt_vals[mask]
    if df.empty:
        return pd.DataFrame(columns=XT_CONTRIBUTOR_COLUMNS)

    summary = (
        df.groupby(["team", "player"], as_index=False)
        .agg(
            actions=("xt_added", "size"),
            total_xt=("xt_added", "sum"),
            mean_xt=("xt_added", "mean"),
        )
        .sort_values(
            by=["total_xt", "actions", "team", "player"],
            ascending=[False, False, True, True],
        )
        .head(top_n)
        .reset_index(drop=True)
    )
    summary["total_xt"] = summary["total_xt"].round(4)
    summary["mean_xt"] = summary["mean_xt"].round(4)
    return summary[XT_CONTRIBUTOR_COLUMNS]
