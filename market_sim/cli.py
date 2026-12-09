"""Command line: `run` one scenario or `sweep` a parameter grid."""

from __future__ import annotations

import argparse
from pathlib import Path

from market_sim.config import configured_path, load_config
from market_sim.report import DISCLAIMER, write_run_outputs, write_sweep_outputs
from market_sim.simulate import run_scenario
from market_sim.sweep import load_sweep, run_sweep


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="market_sim", description="Synthetic Hypermesh market simulator")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Run one seeded scenario")
    run_parser.add_argument("config")
    run_parser.add_argument("--out", default=None, help="Output directory (default: config output_dir)")

    sweep_parser = sub.add_parser("sweep", help="One-at-a-time parameter sweep")
    sweep_parser.add_argument("config")
    sweep_parser.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    print(DISCLAIMER)
    if args.command == "run":
        cfg = load_config(args.config)
        out = Path(args.out) if args.out else configured_path(Path.cwd(), cfg.get("output_dir", "out/run"))
        result = run_scenario(cfg)
        write_run_outputs(result, out)
        _print_metrics(result.metrics)
        print(f"Wrote {out}")
    elif args.command == "sweep":
        spec, base = load_sweep(args.config)
        out = Path(args.out) if args.out else configured_path(Path.cwd(), spec.get("output_dir", "out/sweep"))
        table, by_class = run_sweep(spec, base)
        write_sweep_outputs(
            table,
            out,
            by_class=by_class,
            kind=str(spec.get("report", "sweep")),
        )
        cols = [c for c in ("name", "vol_steady_log_return", "mean_utilization", "frac_rationed", "priced_out_share", "shock_peak_multiple") if c in table.columns]
        print(table[cols].to_string(index=False))
        print(f"Wrote {out}")
    else:
        parser.error(f"unknown command {args.command}")


def _print_metrics(metrics: dict) -> None:
    keys = [
        "vol_steady_log_return",
        "mean_utilization",
        "frac_rationed",
        "fallback_moves_per_round",
        "da_rung_loss_frac",
        "da_rung_loss_frac_after",
        "host_net_per_sold_vs_floor",
        "host_net_per_offered_vs_floor",
        "priced_out_share",
        "renter_surplus",
        "shock_peak_multiple",
        "shock_settle_hours",
        "violations",
    ]
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
