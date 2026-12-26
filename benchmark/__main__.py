"""Run with python -m benchmark run or python -m benchmark plot --help."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic flashcard experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    trial = commands.add_parser("run", help="Compare prediction errors and review workload")
    trial.add_argument("--cards", type=int, default=1000)
    trial.add_argument("--events", type=int, default=20, help="Common replay rounds including introduction")
    trial.add_argument("--days", type=int, default=180, help="Independent workload horizon")
    trial.add_argument("--seed", type=int, default=421)
    trial.add_argument("--sessions-per-day", type=int, default=0,
                       help="Equally spaced study sessions per day (default: review exactly when due)")
    trial.add_argument("--intro-days", type=int, default=0,
                       help="Add midday sessions for the first N days with --sessions-per-day 1")
    trial.add_argument("--gain-scale", type=float, default=1.,
                       help="Multiplier for simulated learning after successful recall (default: 1)")
    trial.add_argument("--compare-traces", action="store_true",
                       help="Also evaluate experimental two-trace schedules at the same 90%% target")
    trial.add_argument("--json", action="store_true", help="Include validation, calibration bins and profile results")
    trace = commands.add_parser("trace", help="Check one two-trace setting under five study conditions")
    trace.add_argument("--params", nargs=7, type=float, default=(100, .06, .8, 300, .55, .2, .75),
                       metavar=("START_DAYS", "GROWTH", "SHRINK", "MAX_TAU_DAYS", "ETA_SLOW", "ALPHA", "RETAINED"))
    trace.add_argument("--cards", type=int, default=1000)
    trace.add_argument("--days", type=int, default=180)
    trace.add_argument("--seeds", type=int, nargs="+", default=[421])
    plot = commands.add_parser("plot", help="Save membrane and synaptic weight curves")
    plot.add_argument("--model", choices=("original", "consolidated", "adaptive", "screened"), default="original")
    calendar = plot.add_mutually_exclusive_group()
    calendar.add_argument("--times", default="0,0.15,0.3,0.45,1,2,4,7,10", help="Review days, comma-separated")
    calendar.add_argument("--scheduled", action="store_true", help="Follow the selected model's due dates")
    plot.add_argument("--ratings", default="3,3,4,3,3,2,1,3,4", help="One grade (1-4) per time")
    plot.add_argument("--output", required=True, type=Path, help="Output image path, e.g. trace.png")
    args = parser.parse_args(argv)
    try:
        if args.command == "trace":
            from .trace_search import Candidate, evaluate_candidate
            report = evaluate_candidate(Candidate(*args.params), args.seeds, args.cards, args.days)
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        if args.command == "plot":
            from .chart import draw
            from .policies import DualTrace, ConsolidatedTrace, AdaptiveTrace, ScreenedTrace
            models = {"original": DualTrace, "consolidated": ConsolidatedTrace,
                      "adaptive": AdaptiveTrace, "screened": ScreenedTrace}
            times = None if args.scheduled else [float(t) for t in args.times.split(",")]
            ratings = [int(r) for r in args.ratings.split(",")]
            figure = draw(times, ratings, policy=models[args.model])
            output = args.output if args.output.suffix else args.output.with_suffix(".png")
            figure.savefig(output, dpi=150)
            print(output.resolve())
            return
        from .arena import evaluate
        settings = dict(cards=args.cards, events=args.events, days=args.days, seed=args.seed)
        if args.compare_traces:
            settings["compare_traces"] = True
        if args.sessions_per_day:
            settings["sessions_per_day"] = args.sessions_per_day
        if args.intro_days:
            settings["intro_days"] = args.intro_days
        if args.gain_scale != 1:
            settings["gain_scale"] = args.gain_scale
        results = evaluate(**settings)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(dict(settings=settings, results=results), indent=2, allow_nan=False))
        return
    print(f"{args.cards} cards | {args.events} replay rounds | {args.days} workload days | seed {args.seed}")
    print(f"Sessions/day: {args.sessions_per_day or 'as due'} | learning gain multiplier: {args.gain_scale:g}")
    if args.intro_days:
        print(f"Extra midday session on each of the first {args.intro_days} days.")
    print(f"{'Model':<16} {'Log-loss':>9} {'RMSE':>8} {'Reviews/card':>13} {'Daily recall':>13} "
          f"{'Mean>=90%':>9} {'Min group':>9} {'Groups>=90%':>11} {'Cards<90%':>9}")
    for row in results:
        loss, rmse = ["--" if row[k] is None else f"{row[k]:.4f}" for k in ("log_loss", "rmse")]
        met = "yes" if row["met_target"] else "no"
        lowest = min(profile["retention"] for profile in row["profiles"])
        groups_met = "yes" if lowest >= 0.9 else "no"
        print(f"{row['model']:<16} {loss:>9} {rmse:>8} {row['reviews_per_card']:13.2f} "
              f"{row['retention']:13.2%} {met:>9} {lowest:9.2%} {groups_met:>11} {row['cards_below_target']:9}")
    print("Errors use the chronological test block. -- indicates no native recall probability.")
    print("Daily recall is mean pre-review probe probability. Initial presentations are excluded.")
    print("Groups must each meet the target before rounding. Cards<90% counts individual cards below target.")
    fitted = next(row["calibration"] for row in results if "calibration" in row)
    print(f"{fitted['model']} (same schedule): test log-loss {fitted['log_loss']:.4f}, "
          f"RMSE {fitted['rmse']:.4f}; fitted on {fitted['training_events']} earlier events.")


if __name__ == "__main__":
    main()
