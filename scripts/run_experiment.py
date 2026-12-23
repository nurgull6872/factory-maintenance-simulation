"""Reproduce the headline numbers from the command line.

    uv run python scripts/run_experiment.py configs/textile.yaml --reps 30
"""

from __future__ import annotations

import argparse

from factorysim import load_config
from factorysim.experiments import paired_difference, run_replications, summarize, sweep_technicians

BASELINE, TREATMENT = "FIFO", "Kritiklik"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep", type=int, default=4, help="max technicians for the what-if sweep (0 = skip)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    print(f"{cfg.name}: {cfg.total_machines} machines, {cfg.technicians} technicians, "
          f"{cfg.horizon_days:g} days, {args.reps} paired replications\n")

    df = run_replications(cfg, [BASELINE, TREATMENT], args.reps, args.seed)
    metrics = [
        ("throughput", True), ("downtime_cost", False), ("bottleneck_mean_wait_h", False),
        ("mean_wait_h", False), ("technician_utilization", None),
    ]
    print(f"{'metric':<26}{BASELINE:>14}{TREATMENT:>14}{'diff %':>10}{'95% CI of diff':>26}{'wins':>7}")
    for m, hib in metrics:
        d = paired_difference(df, m, TREATMENT, BASELINE, higher_is_better=bool(hib))
        wins = f"{d['treatment_better_share']:.0%}" if hib is not None else "-"
        ci = f"[{d['diff_ci_low']:+,.2f}, {d['diff_ci_high']:+,.2f}]"
        print(f"{m:<26}{d['baseline_mean']:>14,.2f}{d['treatment_mean']:>14,.2f}{d['diff_pct']:>+9.2f}%"
              f"{ci:>26}{wins:>7}")

    if args.sweep:
        sw = sweep_technicians(cfg, [BASELINE, TREATMENT], range(1, args.sweep + 1), args.reps, args.seed)
        s = summarize(sw, ["throughput", "total_cost"], by=["technicians", "policy"])
        print("\nWhat-if: technicians")
        print(s.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
