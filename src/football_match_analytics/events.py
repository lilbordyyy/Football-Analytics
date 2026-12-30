"""Shot, pass, and match summary extraction from StatsBomb events."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
GOAL_CENTER = (120.0, 40.0)
GOAL_POST_LEFT = (120.0, 36.0)
GOAL_POST_RIGHT = (120.0, 44.0)

SHOT_COLUMNS = [
    "event_id",
    "minute",
    "second",
    "period",
    "team",
    "player",
    "x",
    "y",
    "distance",
    "angle",
    "body_part",
    "shot_type",
    "under_pressure",
    "first_time",
    "outcome",
    "is_goal",
    "statsbomb_xg",
    "is_shootout",
    "defenders_in_triangle",
    "gk_dist_to_goal",
    "gk_angle_offset",
    "closest_defender_dist",
]

PASS_COLUMNS = [
    "event_id",
    "minute",
    "team",
    "player",
    "recipient",
    "x",
    "y",
    "end_x",
    "end_y",
    "length",
    "completed",
    "progressive",
]

CARRY_COLUMNS = [
    "event_id",
    "minute",
    "team",
    "player",
    "x",
    "y",
    "end_x",
    "end_y",
    "length",
    "progressive",
]


def compute_shot_geometry(x: float, y: float) -> tuple[float, float]:
    """Return (distance_to_goal_center, visible_goal_angle_radians) on a 120x80 pitch."""
    dx_c = GOAL_CENTER[0] - x
    dy_c = GOAL_CENTER[1] - y
    distance = math.hypot(dx_c, dy_c)

    v1x, v1y = GOAL_POST_LEFT[0] - x, GOAL_POST_LEFT[1] - y
    v2x, v2y = GOAL_POST_RIGHT[0] - x, GOAL_POST_RIGHT[1] - y
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 == 0.0 or n2 == 0.0:
        return distance, math.pi
    cos_angle = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    angle = math.acos(cos_angle)
    return distance, angle


def _point_in_triangle(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
) -> bool:
    """Return True if point (px, py) lies inside or on triangle ABC."""
    area2 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    if abs(area2) <= 1e-12:
        return False

    def _sign(x1: float, y1: float, x2: float, y2: float, x3: float, y3: float) -> float:
        return (x1 - x3) * (y2 - y3) - (x2 - x3) * (y1 - y3)

    d1 = _sign(px, py, ax, ay, bx, by)
    d2 = _sign(px, py, bx, by, cx, cy)
    d3 = _sign(px, py, cx, cy, ax, ay)
    has_neg = (d1 < -1e-9) or (d2 < -1e-9) or (d3 < -1e-9)
    has_pos = (d1 > 1e-9) or (d2 > 1e-9) or (d3 > 1e-9)
    return not (has_neg and has_pos)


def compute_freeze_frame_features(
    x: float,
    y: float,
    freeze_frame: list[dict[str, Any]] | None,
) -> dict[str, float]:
    """Extract spatial defender and goalkeeper features from a StatsBomb freeze frame."""
    nan = math.nan
    if not freeze_frame:
        return {
            "defenders_in_triangle": nan,
            "gk_dist_to_goal": nan,
            "gk_angle_offset": nan,
            "closest_defender_dist": nan,
        }

    in_triangle = 0
    gk_dist = nan
    gk_offset = nan
    min_def_dist = nan

    shot_to_goal_x = GOAL_CENTER[0] - x
    shot_to_goal_y = GOAL_CENTER[1] - y
    shot_to_goal_norm = math.hypot(shot_to_goal_x, shot_to_goal_y)

    for entry in freeze_frame:
        if entry.get("teammate") is not False:
            continue
        loc = entry.get("location")
        if not loc or len(loc) < 2:
            continue
        ox, oy = float(loc[0]), float(loc[1])
        pos_name = (entry.get("position") or {}).get("name")

        if pos_name == "Goalkeeper":
            cand_dist = math.hypot(GOAL_CENTER[0] - ox, GOAL_CENTER[1] - oy)
            if math.isnan(gk_dist) or cand_dist < gk_dist:
                gk_dist = cand_dist
                v2x, v2y = ox - x, oy - y
                n2 = math.hypot(v2x, v2y)
                if shot_to_goal_norm > 0.0 and n2 > 0.0:
                    dot = shot_to_goal_x * v2x + shot_to_goal_y * v2y
                    cos_a = max(-1.0, min(1.0, dot / (shot_to_goal_norm * n2)))
                    gk_offset = math.acos(cos_a)
                else:
                    gk_offset = 0.0
            continue

        if _point_in_triangle(
            ox,
            oy,
            x,
            y,
            GOAL_POST_LEFT[0],
            GOAL_POST_LEFT[1],
            GOAL_POST_RIGHT[0],
            GOAL_POST_RIGHT[1],
        ):
            in_triangle += 1

        def_dist = math.hypot(ox - x, oy - y)
        if math.isnan(min_def_dist) or def_dist < min_def_dist:
            min_def_dist = def_dist

    return {
        "defenders_in_triangle": float(in_triangle),
        "gk_dist_to_goal": gk_dist,
        "gk_angle_offset": gk_offset,
        "closest_defender_dist": min_def_dist,
    }


def extract_shots(events: list[dict[str, Any]]) -> pd.DataFrame:
    """Extract shot events and geometric features into a DataFrame."""
    rows: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("type", {}).get("name") != "Shot":
            continue
        loc = ev.get("location")
        if not loc or len(loc) < 2:
            continue
        x, y = float(loc[0]), float(loc[1])
        shot = ev.get("shot") or {}
        outcome = shot.get("outcome", {}).get("name", "Unknown")
        period_value = ev.get("period")
        period = int(period_value) if period_value is not None else 1
        distance, angle = compute_shot_geometry(x, y)
        ff_features = compute_freeze_frame_features(x, y, shot.get("freeze_frame"))
        rows.append(
            {
                "event_id": ev.get("id", ""),
                "minute": int(ev.get("minute", 0)),
                "second": int(ev.get("second", 0)),
                "period": period,
                "team": ev.get("team", {}).get("name", "Unknown"),
                "player": ev.get("player", {}).get("name", "Unknown"),
                "x": x,
                "y": y,
                "distance": distance,
                "angle": angle,
                "body_part": shot.get("body_part", {}).get("name", "Unknown"),
                "shot_type": shot.get("type", {}).get("name", "Open Play"),
                "under_pressure": bool(ev.get("under_pressure", False)),
                "first_time": bool(shot.get("first_time", False)),
                "outcome": outcome,
                "is_goal": int(outcome == "Goal"),
                "statsbomb_xg": float(shot.get("statsbomb_xg", 0.0)),
                "is_shootout": period == 5,
                **ff_features,
            }
        )
    return pd.DataFrame(rows, columns=SHOT_COLUMNS)


def _is_progressive(x: float, y: float, end_x: float, end_y: float) -> bool:
    """Return True when an action moves significantly closer to the opponent's goal."""
    dist_start = math.hypot(GOAL_CENTER[0] - x, GOAL_CENTER[1] - y)
    dist_end = math.hypot(GOAL_CENTER[0] - end_x, GOAL_CENTER[1] - end_y)
    gain = dist_start - dist_end
    return (gain >= 10.0 and x >= 40.0) or gain >= 15.0


def extract_passes(events: list[dict[str, Any]]) -> pd.DataFrame:
    """Extract pass events with completion and progressive-pass flags."""
    rows: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("type", {}).get("name") != "Pass":
            continue
        loc = ev.get("location")
        p = ev.get("pass") or {}
        end_loc = p.get("end_location")
        if not loc or len(loc) < 2 or not end_loc or len(end_loc) < 2:
            continue
        x, y = float(loc[0]), float(loc[1])
        end_x, end_y = float(end_loc[0]), float(end_loc[1])
        length = math.hypot(end_x - x, end_y - y)
        completed = "outcome" not in p
        progressive = completed and _is_progressive(x, y, end_x, end_y)
        rows.append(
            {
                "event_id": ev.get("id", ""),
                "minute": int(ev.get("minute", 0)),
                "team": ev.get("team", {}).get("name", "Unknown"),
                "player": ev.get("player", {}).get("name", "Unknown"),
                "recipient": (p.get("recipient") or {}).get("name"),
                "x": x,
                "y": y,
                "end_x": end_x,
                "end_y": end_y,
                "length": length,
                "completed": completed,
                "progressive": progressive,
            }
        )
    return pd.DataFrame(rows, columns=PASS_COLUMNS)


def extract_carries(events: list[dict[str, Any]]) -> pd.DataFrame:
    """Extract ball-carry events with start/end coordinates and progressive flags."""
    rows: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("type", {}).get("name") != "Carry":
            continue
        loc = ev.get("location")
        carry = ev.get("carry") or {}
        end_loc = carry.get("end_location")
        if not loc or len(loc) < 2 or not end_loc or len(end_loc) < 2:
            continue
        x, y = float(loc[0]), float(loc[1])
        end_x, end_y = float(end_loc[0]), float(end_loc[1])
        rows.append(
            {
                "event_id": ev.get("id", ""),
                "minute": int(ev.get("minute", 0)),
                "team": ev.get("team", {}).get("name", "Unknown"),
                "player": ev.get("player", {}).get("name", "Unknown"),
                "x": x,
                "y": y,
                "end_x": end_x,
                "end_y": end_y,
                "length": math.hypot(end_x - x, end_y - y),
                "progressive": _is_progressive(x, y, end_x, end_y),
            }
        )
    return pd.DataFrame(rows, columns=CARRY_COLUMNS)


def summarize_match(
    events: list[dict[str, Any]], include_shootout: bool = False
) -> pd.DataFrame:
    """Build a per-team match summary from StatsBomb events."""
    # [shots, goals, xg, passes, completed_passes, progressive_passes, shootout_goals]
    stats: dict[str, list[Any]] = {}
    shootout_events_exist = False

    for ev in events:
        ev_type_obj = ev.get("type")
        if not ev_type_obj:
            continue
        ev_type = ev_type_obj.get("name")
        if ev_type == "Pass":
            loc = ev.get("location")
            p = ev.get("pass") or {}
            end_loc = p.get("end_location")
            if not loc or len(loc) < 2 or not end_loc or len(end_loc) < 2:
                continue
            team = (ev.get("team") or {}).get("name", "Unknown")
            rec = stats.get(team)
            if rec is None:
                rec = [0, 0, 0.0, 0, 0, 0, 0]
                stats[team] = rec
            rec[3] += 1
            if "outcome" not in p:
                rec[4] += 1
                if _is_progressive(
                    float(loc[0]), float(loc[1]), float(end_loc[0]), float(end_loc[1])
                ):
                    rec[5] += 1
        elif ev_type == "Shot":
            loc = ev.get("location")
            if not loc or len(loc) < 2:
                continue
            team = (ev.get("team") or {}).get("name", "Unknown")
            rec = stats.get(team)
            if rec is None:
                rec = [0, 0, 0.0, 0, 0, 0, 0]
                stats[team] = rec
            period_value = ev.get("period")
            period = int(period_value) if period_value is not None else 1
            is_shootout = period == 5
            shot = ev.get("shot") or {}
            is_goal = 1 if (shot.get("outcome") or {}).get("name", "Unknown") == "Goal" else 0
            if is_shootout:
                shootout_events_exist = True
                rec[6] += is_goal
            if include_shootout or not is_shootout:
                rec[0] += 1
                rec[1] += is_goal
                rec[2] += float(shot.get("statsbomb_xg", 0.0))

    rows: list[dict[str, Any]] = []
    for team in sorted(stats):
        shots_n, goals_n, xg_sum, passes_n, comp_n, prog_n, so_goals = stats[team]
        pass_acc = (comp_n / passes_n) if passes_n else 0.0
        row: dict[str, Any] = {
            "team": team,
            "shots": shots_n,
            "goals": goals_n,
            "statsbomb_xg": round(xg_sum, 3) if shots_n else 0.0,
            "passes": passes_n,
            "pass_accuracy": round(pass_acc, 3),
            "progressive_passes": prog_n,
        }
        if shootout_events_exist:
            row["shootout_goals"] = so_goals
        rows.append(row)

    columns = [
        "team",
        "shots",
        "goals",
        "statsbomb_xg",
        "passes",
        "pass_accuracy",
        "progressive_passes",
    ]
    if shootout_events_exist:
        columns.append("shootout_goals")
    return pd.DataFrame(rows, columns=columns)
