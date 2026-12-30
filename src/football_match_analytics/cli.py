"""Command-line interface (`fma`) for Football-Match-Analytics."""

from __future__ import annotations

import argparse
from pathlib import Path

from football_match_analytics.events import extract_passes, extract_shots, summarize_match
from football_match_analytics.loader import fetch_match_events, load_events_from_file
from football_match_analytics.pitch import render_pass_network, render_shot_map, render_xg_timeline
from football_match_analytics.xg_model import save_model, train_xg_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fma",
        description="Offline-first football match & player analytics on StatsBomb Open Data.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Print per-team match summary from events JSON.")
    p_analyze.add_argument("events_json", help="Path to a StatsBomb events JSON file.")

    p_map = sub.add_parser("shot-map", help="Render a dark-mode attacking-half shot map PNG.")
    p_map.add_argument("events_json", help="Path to a StatsBomb events JSON file.")
    p_map.add_argument("--out", required=True, help="Output PNG path.")
    p_map.add_argument("--team", default=None, help="Filter shots to a single team name.")
    p_map.add_argument("--title", default="Match Shot Map", help="Chart title.")

    p_timeline = sub.add_parser("xg-timeline", help="Render a cumulative xG timeline PNG.")
    p_timeline.add_argument("events_json", help="Path to a StatsBomb events JSON file.")
    p_timeline.add_argument("--out", required=True, help="Output PNG path.")
    p_timeline.add_argument("--title", default="Cumulative xG Timeline", help="Chart title.")

    p_network = sub.add_parser("pass-network", help="Render a team's completed-pass network PNG.")
    p_network.add_argument("events_json", help="Path to a StatsBomb events JSON file.")
    p_network.add_argument("--team", required=True, help="Team name to render.")
    p_network.add_argument("--out", required=True, help="Output PNG path.")
    p_network.add_argument("--min-passes", type=int, default=2, help="Minimum passes per edge.")
    p_network.add_argument("--title", default=None, help="Chart title.")

    p_xg = sub.add_parser("train-xg", help="Train a baseline Logistic Regression xG model.")
    p_xg.add_argument("events_json", help="Path to a StatsBomb events JSON file.")
    p_xg.add_argument("--out-model", default=None, help="Optional joblib output path.")

    p_fetch = sub.add_parser("fetch", help="Download and cache a StatsBomb match events JSON.")
    p_fetch.add_argument("--match-id", type=int, required=True, help="StatsBomb match ID.")
    p_fetch.add_argument("--cache-dir", default="data/raw", help="Local cache directory.")
    p_fetch.add_argument("--force", action="store_true", help="Re-download even if cached.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        events = load_events_from_file(args.events_json)
        summary = summarize_match(events)
        print(summary.to_string(index=False))
        return 0

    if args.command == "shot-map":
        events = load_events_from_file(args.events_json)
        shots = extract_shots(events)
        title = args.title
        if args.team:
            shots = shots[shots["team"] == args.team]
            if title == "Match Shot Map":
                title = f"{args.team} Shot Map"
        out_path = render_shot_map(shots, args.out, title=title)
        print(f"Saved shot map to {out_path}")
        return 0

    if args.command == "xg-timeline":
        events = load_events_from_file(args.events_json)
        out_path = render_xg_timeline(extract_shots(events), args.out, title=args.title)
        print(f"Saved xG timeline to {out_path}")
        return 0

    if args.command == "pass-network":
        events = load_events_from_file(args.events_json)
        out_path = render_pass_network(
            extract_passes(events),
            args.out,
            team=args.team,
            title=args.title,
            min_passes=args.min_passes,
        )
        print(f"Saved pass network to {out_path}")
        return 0

    if args.command == "train-xg":
        events = load_events_from_file(args.events_json)
        shots = extract_shots(events)
        if "is_shootout" in shots.columns:
            shots = shots.loc[~shots["is_shootout"]]
        model, metrics = train_xg_model(shots)
        print(
            f"xG baseline | train={metrics['n_train']} test={metrics['n_test']} | "
            f"brier={metrics['brier_score']} log_loss={metrics['log_loss']} "
            f"roc_auc={metrics['roc_auc']}"
        )
        if args.out_model:
            saved = save_model(model, Path(args.out_model))
            print(f"Saved model to {saved}")
        return 0

    if args.command == "fetch":
        events = fetch_match_events(args.match_id, cache_dir=args.cache_dir, force=args.force)
        print(f"Cached {len(events)} events for match {args.match_id} in {args.cache_dir}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
