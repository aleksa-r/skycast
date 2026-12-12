"""Command-line interface: ``skycast demo | prepare``."""

from __future__ import annotations

import argparse

import numpy as np


def cmd_demo(args) -> None:
    from .data import load_example
    from .forecast import Forecaster

    example = load_example()
    fc = Forecaster(args.model)
    days = [args.day] if args.day else sorted(example.power["day"].unique())
    for day in days:
        res = fc.forecast_day(example, day)
        kind = example.power.loc[example.power["day"] == day, "kind"].iat[0]
        print(f"\n{day} ({kind}), {len(res)} forecasts, RMSE in kW:")
        ref = float(np.sqrt(np.mean((res["smart persistence"] - res["actual"]) ** 2)))
        for m in [c for c in res.columns if c not in ("issue_time", "target_time", "clear sky", "actual")]:
            rmse = float(np.sqrt(np.mean((res[m] - res["actual"]) ** 2)))
            print(f"  {m:36s} {rmse:6.2f}   skill {1 - rmse / ref:+.0%}")
        if args.output:
            res.to_csv(f"{args.output.rstrip('/')}/forecast_{day}.csv", index=False)


def cmd_prepare(args) -> None:
    from .data import prepare

    d = prepare(args.folder)
    print(f"{len(d.meta)} images and power readings, {len(d.gfs)} GFS rows")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skycast", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="forecast the bundled test days and print the scores")
    p.add_argument("--day", help="YYYY-MM-DD (default: all four)")
    p.add_argument("--model", help="model folder (default: bundled)")
    p.add_argument("-o", "--output", help="folder for per-day CSV files")
    p.set_defaults(func=cmd_demo)
    p = sub.add_parser("prepare", help="download and decode the full SKIPP'D dataset (~2.4 GB)")
    p.add_argument("--folder")
    p.set_defaults(func=cmd_prepare)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
