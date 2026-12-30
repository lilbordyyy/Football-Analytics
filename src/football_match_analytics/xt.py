"""12x8 Markov Expected Threat (xT) grid model and action scoring."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from football_match_analytics.events import (
    PITCH_LENGTH,
    PITCH_WIDTH,
    extract_carries,
    extract_passes,
    extract_shots,
)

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

    n_cells = n_y * n_x
    shot_counts = np.zeros(n_cells, dtype=np.float64)
    goal_counts = np.zeros(n_cells, dtype=np.float64)
    move_counts = np.zeros(n_cells, dtype=np.float64)
    trans_counts = np.zeros((n_cells, n_cells), dtype=np.float64)

    shots = extract_shots(events)
    if "is_shootout" in shots.columns:
        shots = shots.loc[~shots["is_shootout"]]
    if not shots.empty:
        s_iy, s_ix = _coords_to_cells(
            shots["x"].to_numpy(dtype=np.float64),
            shots["y"].to_numpy(dtype=np.float64),
            n_x=n_x,
            n_y=n_y,
        )
        s_cells = s_iy * n_x + s_ix
        np.add.at(shot_counts, s_cells, 1.0)
        np.add.at(goal_counts, s_cells, shots["is_goal"].to_numpy(dtype=np.float64))

    passes = extract_passes(events)
    if not passes.empty:
        p_sy, p_sx = _coords_to_cells(
            passes["x"].to_numpy(dtype=np.float64),
            passes["y"].to_numpy(dtype=np.float64),
            n_x=n_x,
            n_y=n_y,
        )
        p_ey, p_ex = _coords_to_cells(
            passes["end_x"].to_numpy(dtype=np.float64),
            passes["end_y"].to_numpy(dtype=np.float64),
            n_x=n_x,
            n_y=n_y,
        )
        p_start = p_sy * n_x + p_sx
        p_end = p_ey * n_x + p_ex
        np.add.at(move_counts, p_start, 1.0)
        completed_mask = passes["completed"].to_numpy(dtype=bool)
        if np.any(completed_mask):
            np.add.at(trans_counts, (p_start[completed_mask], p_end[completed_mask]), 1.0)

    carries = extract_carries(events)
    if not carries.empty:
        c_sy, c_sx = _coords_to_cells(
            carries["x"].to_numpy(dtype=np.float64),
            carries["y"].to_numpy(dtype=np.float64),
            n_x=n_x,
            n_y=n_y,
        )
        c_ey, c_ex = _coords_to_cells(
            carries["end_x"].to_numpy(dtype=np.float64),
            carries["end_y"].to_numpy(dtype=np.float64),
            n_x=n_x,
            n_y=n_y,
        )
        c_start = c_sy * n_x + c_sx
        c_end = c_ey * n_x + c_ex
        np.add.at(move_counts, c_start, 1.0)
        np.add.at(trans_counts, (c_start, c_end), 1.0)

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

    s_iy, s_ix = _coords_to_cells(
        scored["x"].to_numpy(dtype=np.float64),
        scored["y"].to_numpy(dtype=np.float64),
        n_x=n_x,
        n_y=n_y,
    )
    e_iy, e_ix = _coords_to_cells(
        scored["end_x"].to_numpy(dtype=np.float64),
        scored["end_y"].to_numpy(dtype=np.float64),
        n_x=n_x,
        n_y=n_y,
    )
    xt_added = grid[e_iy, e_ix] - grid[s_iy, s_ix]
    if "completed" in scored.columns:
        completed = scored["completed"].fillna(True).to_numpy(dtype=bool)
        xt_added = np.where(completed, xt_added, 0.0)
    scored["xt_added"] = xt_added
    return scored


def summarize_xt_contributors(actions_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Aggregate top xT contributors per team and player."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    if actions_df.empty:
        return pd.DataFrame(columns=XT_CONTRIBUTOR_COLUMNS)

    df = actions_df
    if "completed" in df.columns:
        df = df.loc[df["completed"].fillna(True).astype(bool)]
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
