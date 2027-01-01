"""Command-line interface (`fma`) for Football-Analytics."""

from __future__ import annotations

import argparse
import importlib
import sqlite3
from pathlib import Path
from typing import Any

_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
    "pd": ("pandas", None),
    "extract_carries": ("football_match_analytics.events", "extract_carries"),
    "extract_passes": ("football_match_analytics.events", "extract_passes"),
    "extract_shots": ("football_match_analytics.events", "extract_shots"),
    "summarize_match": ("football_match_analytics.events", "summarize_match"),
    "load_cached_competition_shots": (
        "football_match_analytics.loader",
        "load_cached_competition_shots",
    ),
    "benchmark_xg": ("football_match_analytics.xg_model", "benchmark_xg"),
    "fetch_competition_events": ("football_match_analytics.loader", "fetch_competition_events"),
    "fetch_competitions": ("football_match_analytics.loader", "fetch_competitions"),
    "fetch_match_events": ("football_match_analytics.loader", "fetch_match_events"),
    "load_events_from_file": ("football_match_analytics.loader", "load_events_from_file"),
    "search_cached_competitions": (
        "football_match_analytics.loader",
        "search_cached_competitions",
    ),
    "search_cached_matches": ("football_match_analytics.loader", "search_cached_matches"),
    "render_calibration_curve": ("football_match_analytics.pitch", "render_calibration_curve"),
    "render_pass_network": ("football_match_analytics.pitch", "render_pass_network"),
    "render_shot_map": ("football_match_analytics.pitch", "render_shot_map"),
    "render_xg_timeline": ("football_match_analytics.pitch", "render_xg_timeline"),
    "generate_match_report": ("football_match_analytics.report", "generate_match_report"),
    "find_similar_players": ("football_match_analytics.similarity", "find_similar_players"),
    "load_events_source": ("football_match_analytics.similarity", "load_events_source"),
    "predict_xg": ("football_match_analytics.xg_model", "predict_xg"),
    "save_model": ("football_match_analytics.xg_model", "save_model"),
    "split_xg_dataset": ("football_match_analytics.xg_model", "split_xg_dataset"),
    "train_xg_model": ("football_match_analytics.xg_model", "train_xg_model"),
    "load_xt_grid": ("football_match_analytics.xt", "load_xt_grid"),
    "save_xt_grid": ("football_match_analytics.xt", "save_xt_grid"),
    "score_xt": ("football_match_analytics.xt", "score_xt"),
    "summarize_xt_contributors": ("football_match_analytics.xt", "summarize_xt_contributors"),
    "train_xt_grid": ("football_match_analytics.xt", "train_xt_grid"),
}


def _resolve(name: str) -> Any:
    """Resolve a lazily imported symbol while respecting module-level monkeypatches."""
    if name in globals():
        return globals()[name]
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    return module if attr_name is None else getattr(module, attr_name)


def __getattr__(name: str) -> Any:
    return _resolve(name)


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

    p_xg = sub.add_parser("train-xg", help="Train an xG model ('logreg', 'hgb', or 'both').")
    p_xg.add_argument("events_json", help="Path to a StatsBomb events JSON file.")
    p_xg.add_argument(
        "--model",
        choices=["logreg", "hgb", "both"],
        default="logreg",
        help="Model type to train (default: logreg).",
    )
    p_xg.add_argument("--out-model", default=None, help="Optional joblib output path.")
    p_xg.add_argument(
        "--calibration-out",
        default=None,
        help="Optional PNG output path for the calibration reliability plot.",
    )

    p_bench = sub.add_parser(
        "benchmark-xg", help="Evaluate both xG models on a cached competition season offline."
    )
    p_bench.add_argument("--competition-id", type=int, required=True)
    p_bench.add_argument("--season-id", type=int, required=True)
    p_bench.add_argument("--cache-dir", default="data/raw", help="Local cache directory.")

    p_fetch = sub.add_parser("fetch", help="Download and cache a StatsBomb match events JSON.")
    p_fetch.add_argument("--match-id", type=int, required=True, help="StatsBomb match ID.")
    p_fetch.add_argument("--cache-dir", default="data/raw", help="Local cache directory.")
    p_fetch.add_argument("--force", action="store_true", help="Re-download even if cached.")

    p_fetch_comp = sub.add_parser(
        "fetch-competition",
        help="Download and cache all match events for a competition season in parallel.",
    )
    p_fetch_comp.add_argument(
        "--competition-id", type=int, required=True, help="StatsBomb competition ID."
    )
    p_fetch_comp.add_argument("--season-id", type=int, required=True, help="StatsBomb season ID.")
    p_fetch_comp.add_argument("--cache-dir", default="data/raw", help="Local cache directory.")
    p_fetch_comp.add_argument(
        "--max-workers", type=int, default=4, help="Parallel download workers (default: 4)."
    )
    p_fetch_comp.add_argument("--force", action="store_true", help="Re-download even if cached.")

    p_search = sub.add_parser(
        "search",
        help="Search cached StatsBomb competitions and matches by team or tournament.",
    )
    p_search.add_argument("query", help="Team, competition, or season substring to search.")
    p_search.add_argument("--cache-dir", default="data/raw", help="Local cache directory.")
    p_search.add_argument("--limit", type=int, default=25, help="Maximum rows to print.")
    p_search.add_argument(
        "--refresh",
        action="store_true",
        help="Fetch competitions.json from StatsBomb before searching.",
    )

    p_xt = sub.add_parser("xt", help="Compute 12x8 Expected Threat (xT) and top contributors.")
    p_xt.add_argument("events_json", help="Path to a StatsBomb events JSON file.")
    p_xt.add_argument("--top", type=int, default=10, help="Number of top contributors to print.")
    p_xt.add_argument("--grid-out", default=None, help="Optional JSON path to save the xT grid.")
    p_xt.add_argument("--grid-in", default=None, help="Optional JSON path to load an xT grid.")

    p_report = sub.add_parser(
        "report",
        help="Generate a self-contained dark-mode HTML match dossier.",
    )
    p_report.add_argument("events_json", help="Path to a StatsBomb events JSON file.")
    p_report.add_argument("--out", required=True, help="Output HTML path.")

    p_similar = sub.add_parser(
        "similar",
        help="Find players with the closest standardized per-90 feature profile.",
    )
    p_similar.add_argument("player", help="Player name to match.")
    p_similar.add_argument(
        "events_json",
        nargs="?",
        default=None,
        help="Optional events JSON file or directory.",
    )
    p_similar.add_argument(
        "--events",
        "--events-dir",
        "--events-json",
        "--folder",
        dest="events_option",
        default=None,
        help="Events JSON file or folder (defaults to data/raw/events).",
    )
    p_similar.add_argument(
        "--top",
        "--top-k",
        "-k",
        dest="top_k",
        type=int,
        default=5,
        help="Number of similar players to return (default: 5).",
    )
    p_similar.add_argument(
        "--min-minutes",
        type=float,
        default=0.0,
        help="Minimum minutes played to include a player (default: 0.0).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        for flag, attr in (
            ("--match-id", "match_id"),
            ("--competition-id", "competition_id"),
            ("--season-id", "season_id"),
            ("--min-passes", "min_passes"),
            ("--max-workers", "max_workers"),
            ("--limit", "limit"),
            ("--top", "top"),
            ("--top", "top_k"),
        ):
            val = getattr(args, attr, None)
            if val is not None and val < 1:
                raise ValueError(f"{flag} must be >= 1")

        return _dispatch_command(args)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(str(exc))
        return 1


def _print_xg_metrics(label: str, metrics: dict[str, Any]) -> None:
    print(
        f"xG {label:<8} | train={metrics['n_train']} test={metrics['n_test']} | "
        f"brier={metrics['brier_score']} log_loss={metrics['log_loss']} "
        f"roc_auc={metrics['roc_auc']}"
    )


def _dispatch_command(args: argparse.Namespace) -> int:
    if args.command == "analyze":
        events = _resolve("load_events_from_file")(args.events_json)
        summary = _resolve("summarize_match")(events)
        print(summary.to_string(index=False))
        return 0

    if args.command == "shot-map":
        events = _resolve("load_events_from_file")(args.events_json)
        shots = _resolve("extract_shots")(events)
        title = args.title
        if args.team:
            shots = shots[shots["team"] == args.team]
            if title == "Match Shot Map":
                title = f"{args.team} Shot Map"
        out_path = _resolve("render_shot_map")(shots, args.out, title=title)
        print(f"Saved shot map to {out_path}")
        return 0

    if args.command == "xg-timeline":
        events = _resolve("load_events_from_file")(args.events_json)
        shots = _resolve("extract_shots")(events)
        out_path = _resolve("render_xg_timeline")(shots, args.out, title=args.title)
        print(f"Saved xG timeline to {out_path}")
        return 0

    if args.command == "pass-network":
        events = _resolve("load_events_from_file")(args.events_json)
        passes = _resolve("extract_passes")(events)
        out_path = _resolve("render_pass_network")(
            passes,
            args.out,
            team=args.team,
            title=args.title,
            min_passes=args.min_passes,
        )
        print(f"Saved pass network to {out_path}")
        return 0

    if args.command == "benchmark-xg":
        shots = _resolve("load_cached_competition_shots")(
            args.competition_id, args.season_id, args.cache_dir
        )
        for metrics in _resolve("benchmark_xg")(shots):
            if metrics["roc_auc"] is None:
                metrics["roc_auc"] = "n/a"
            _print_xg_metrics(metrics["model_type"], metrics)
            pairs = (f"{mean:.4f} -> {rate:.4f}" for mean, rate in metrics["calibration"])
            print("  Held-out calibration (mean xG -> goal rate): " + ", ".join(pairs))
        return 0

    if args.command == "train-xg":
        events = _resolve("load_events_from_file")(args.events_json)
        shots = _resolve("extract_shots")(events)
        train_xg_model = _resolve("train_xg_model")
        if "is_shootout" in shots.columns:
            shots = shots.loc[~shots["is_shootout"].eq(True)]
        if args.model == "logreg":
            model, metrics = train_xg_model(shots)
            results = [("baseline", model, metrics)]
        elif args.model == "hgb":
            model, metrics = train_xg_model(shots, model_type="hgb")
            results = [("hgb", model, metrics)]
        else:
            lr_model, lr_metrics = train_xg_model(shots, model_type="logreg")
            hgb_model, hgb_metrics = train_xg_model(shots, model_type="hgb")
            results = [("logreg", lr_model, lr_metrics), ("hgb", hgb_model, hgb_metrics)]

        for label, _, metrics in results:
            _print_xg_metrics(label, metrics)

        selected_label, selected_model, _ = results[-1]
        if args.out_model:
            saved = _resolve("save_model")(selected_model, Path(args.out_model))
            print(f"Saved {selected_label} model to {saved}")
        if args.calibration_out:
            _, eval_shots = _resolve("split_xg_dataset")(shots)
            preds = _resolve("predict_xg")(selected_model, eval_shots)
            sb_xg = eval_shots["statsbomb_xg"] if "statsbomb_xg" in eval_shots.columns else None
            cal_path = _resolve("render_calibration_curve")(
                eval_shots["is_goal"],
                preds,
                args.calibration_out,
                statsbomb_xg=sb_xg,
                model_label=f"{selected_label} xG",
            )
            print(f"Saved calibration curve to {cal_path}")
        return 0

    if args.command == "fetch":
        events = _resolve("fetch_match_events")(
            args.match_id, cache_dir=args.cache_dir, force=args.force
        )
        print(f"Cached {len(events)} events for match {args.match_id} in {args.cache_dir}")
        return 0

    if args.command == "fetch-competition":
        summary = _resolve("fetch_competition_events")(
            args.competition_id,
            args.season_id,
            cache_dir=args.cache_dir,
            max_workers=args.max_workers,
            force=args.force,
        )
        print(
            f"Competition {summary['competition_id']} season {summary['season_id']} | "
            f"total={summary['total_matches']} fetched={summary['fetched']} "
            f"skipped={summary['skipped']} cache={summary['cache_dir']}"
        )
        return 0

    if args.command == "search":
        if args.refresh:
            _resolve("fetch_competitions")(cache_dir=args.cache_dir, force=True)
        matches_df = _resolve("search_cached_matches")(
            args.query, cache_dir=args.cache_dir, limit=args.limit
        )
        if not matches_df.empty:
            print(matches_df.to_string(index=False))
            return 0
        comps_df = _resolve("search_cached_competitions")(args.query, cache_dir=args.cache_dir)
        if not comps_df.empty:
            print("No cached matches matched. Matching cached competitions:")
            print(comps_df.head(args.limit).to_string(index=False))
            return 0
        print(
            f"No cached matches or competitions found for {args.query!r} in {args.cache_dir}. "
            "Run `fma fetch-competition --competition-id <id> --season-id <id>` or pass --refresh."
        )
        return 0

    if args.command == "xt":
        events = _resolve("load_events_from_file")(args.events_json)
        if args.grid_in:
            grid = _resolve("load_xt_grid")(args.grid_in)
            print(f"Loaded xT grid ({grid.shape[1]}x{grid.shape[0]}) from {args.grid_in}")
        else:
            grid, info = _resolve("train_xt_grid")(events)
            print(
                f"xT grid ({grid.shape[1]}x{grid.shape[0]}) | "
                f"iters={info['iterations']} converged={info['converged']}"
            )
        if args.grid_out:
            saved = _resolve("save_xt_grid")(grid, args.grid_out)
            print(f"Saved xT grid to {saved}")

        passes = _resolve("extract_passes")(events)
        carries = _resolve("extract_carries")(events)
        frames = [df for df in (passes, carries) if not df.empty]
        if not frames:
            print("No pass or carry actions found.")
            return 0
        actions = _resolve("pd").concat(frames, ignore_index=True)
        scored = _resolve("score_xt")(actions, grid)
        contributors = _resolve("summarize_xt_contributors")(scored, top_n=args.top)
        if contributors.empty:
            print("No completed pass or carry actions found.")
        else:
            print(contributors.to_string(index=False))
        return 0

    if args.command == "report":
        events = _resolve("load_events_from_file")(args.events_json)
        out_path = _resolve("generate_match_report")(events, args.out)
        print(f"Saved match dossier to {out_path}")
        return 0

    if args.command == "similar":
        source = args.events_option or args.events_json
        matches = _resolve("load_events_source")(source)
        ranked = _resolve("find_similar_players")(
            args.player,
            matches,
            top_k=args.top_k,
            min_minutes=args.min_minutes,
        )
        if ranked.empty:
            print(f"No player matches found for {args.player!r}.")
            return 0
        print(ranked.to_string(index=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
