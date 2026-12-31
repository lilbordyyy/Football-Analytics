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
        if not isinstance(entry, dict) or entry.get("teammate") is not False:
            continue
        xy = _parse_xy(entry.get("location"))
        if xy is None:
            continue
        ox, oy = xy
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


def _safe_name(obj: Any, default: str = "Unknown") -> str:
    """Extract a non-null 'name' string from a nested StatsBomb dict."""
    if isinstance(obj, dict):
        name = obj.get("name")
        if name is not None:
            return str(name)
    return default


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        if isinstance(value, float) and not math.isfinite(value):
            return default
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        val = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return val if math.isfinite(val) else default


def _parse_xy(loc: Any) -> tuple[float, float] | None:
    if not loc or len(loc) < 2 or loc[0] is None or loc[1] is None:
        return None
    try:
        x, y = float(loc[0]), float(loc[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def extract_shots(events: list[dict[str, Any]]) -> pd.DataFrame:
    """Extract shot events and geometric features into a DataFrame."""
    rows: list[dict[str, Any]] = []
    for ev in events:
        ev_type_obj = ev.get("type")
        if not isinstance(ev_type_obj, dict) or ev_type_obj.get("name") != "Shot":
            continue
        xy = _parse_xy(ev.get("location"))
        if xy is None:
            continue
        x, y = xy
        shot = ev.get("shot") or {}
        outcome = _safe_name(shot.get("outcome"), "Unknown")
        period = _safe_int(ev.get("period"), 1)
        distance, angle = compute_shot_geometry(x, y)
        ff_features = compute_freeze_frame_features(x, y, shot.get("freeze_frame"))
        rows.append(
            {
                "event_id": ev.get("id", ""),
                "minute": _safe_int(ev.get("minute"), 0),
                "second": _safe_int(ev.get("second"), 0),
                "period": period,
                "team": _safe_name(ev.get("team"), "Unknown"),
                "player": _safe_name(ev.get("player"), "Unknown"),
                "x": x,
                "y": y,
                "distance": distance,
                "angle": angle,
                "body_part": _safe_name(shot.get("body_part"), "Unknown"),
                "shot_type": _safe_name(shot.get("type"), "Open Play"),
                "under_pressure": bool(ev.get("under_pressure", False)),
                "first_time": bool(shot.get("first_time", False)),
                "outcome": outcome,
                "is_goal": int(outcome == "Goal"),
                "statsbomb_xg": _safe_float(shot.get("statsbomb_xg"), 0.0),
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
        ev_type_obj = ev.get("type")
        if not isinstance(ev_type_obj, dict) or ev_type_obj.get("name") != "Pass":
            continue
        xy = _parse_xy(ev.get("location"))
        p = ev.get("pass") or {}
        end_xy = _parse_xy(p.get("end_location"))
        if xy is None or end_xy is None:
            continue
        x, y = xy
        end_x, end_y = end_xy
        length = math.hypot(end_x - x, end_y - y)
        completed = p.get("outcome") is None
        progressive = completed and _is_progressive(x, y, end_x, end_y)
        recipient_obj = p.get("recipient")
        recipient = recipient_obj.get("name") if isinstance(recipient_obj, dict) else None
        rows.append(
            {
                "event_id": ev.get("id", ""),
                "minute": _safe_int(ev.get("minute"), 0),
                "team": _safe_name(ev.get("team"), "Unknown"),
                "player": _safe_name(ev.get("player"), "Unknown"),
                "recipient": recipient,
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
        ev_type_obj = ev.get("type")
        if not isinstance(ev_type_obj, dict) or ev_type_obj.get("name") != "Carry":
            continue
        xy = _parse_xy(ev.get("location"))
        carry = ev.get("carry") or {}
        end_xy = _parse_xy(carry.get("end_location"))
        if xy is None or end_xy is None:
            continue
        x, y = xy
        end_x, end_y = end_xy
        rows.append(
            {
                "event_id": ev.get("id", ""),
                "minute": _safe_int(ev.get("minute"), 0),
                "team": _safe_name(ev.get("team"), "Unknown"),
                "player": _safe_name(ev.get("player"), "Unknown"),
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
        if not isinstance(ev_type_obj, dict):
            continue
        ev_type = ev_type_obj.get("name")
        if ev_type == "Pass":
            xy = _parse_xy(ev.get("location"))
            p = ev.get("pass") or {}
            end_xy = _parse_xy(p.get("end_location"))
            if xy is None or end_xy is None:
                continue
            team = _safe_name(ev.get("team"), "Unknown")
            rec = stats.get(team)
            if rec is None:
                rec = [0, 0, 0.0, 0, 0, 0, 0]
                stats[team] = rec
            rec[3] += 1
            if p.get("outcome") is None:
                rec[4] += 1
                if _is_progressive(xy[0], xy[1], end_xy[0], end_xy[1]):
                    rec[5] += 1
        elif ev_type == "Shot":
            xy = _parse_xy(ev.get("location"))
            if xy is None:
                continue
            team = _safe_name(ev.get("team"), "Unknown")
            rec = stats.get(team)
            if rec is None:
                rec = [0, 0, 0.0, 0, 0, 0, 0]
                stats[team] = rec
            period = _safe_int(ev.get("period"), 1)
            is_shootout = period == 5
            shot = ev.get("shot") or {}
            is_goal = 1 if _safe_name(shot.get("outcome"), "Unknown") == "Goal" else 0
            if is_shootout:
                shootout_events_exist = True
                rec[6] += is_goal
            if include_shootout or not is_shootout:
                rec[0] += 1
                rec[1] += is_goal
                rec[2] += _safe_float(shot.get("statsbomb_xg"), 0.0)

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
