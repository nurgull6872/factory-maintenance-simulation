"""Crew study: what does a realistic crew cost, and does cross-training beat hiring?

Variants (all with the scenario's maintenance strategy, both dispatching rules):
  ideal          idealised crew: generalists on duty 24/7, no walking
  +travel        same head-count per shift, but technicians walk to machines
  +night 1       the night shift has a single (generalist) technician
  realistic      ... and skills: each technician is either a mechanic or an electrician
  train k        realistic crew with k technicians cross-trained (mechanical + electrical).
                 Who is trained next is chosen greedily by simulation: at each step every
                 untrained technician is tried and the one that lowers total cost most wins.
  hire           realistic crew plus one electrician on the night shift

Writes results/<scenario>/crew_study.csv and .json for the dashboard.

    uv run python scripts/crew_study.py configs/textile.yaml --reps 30
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factorysim import load_config  # noqa: E402
from factorysim.experiments import run_variants  # noqa: E402

HIRE = ("Gece", "elec")          # (shift, skill) of the extra hire


def greedy_train_order(cfg, crew, reps, seed, policy="Kritiklik"):
    """Order in which to cross-train technicians, chosen step by step by simulated total cost."""
    left = [(s.name, j) for s in crew.shifts for j, k in enumerate(s.technicians) if k != "both"]
    order, current, log = [], crew, []
    while left:
        trials = {f"{sh}#{j}": cfg.with_crew(current.with_skills(sh, j, "both")) for sh, j in left}
        df = run_variants(trials, [policy], reps, seed)
        cost = df.groupby("variant")["total_cost"].mean()
        best = cost.idxmin()
        sh, j = best.split("#")[0], int(best.split("#")[1])
        log.append({"step": len(order) + 1, "tried": {k: round(v) for k, v in cost.items()}, "chosen": best})
        order.append((sh, j))
        left.remove((sh, j))
        current = current.with_skills(sh, j, "both")
    return order, log


def build_variants(cfg, order):
    crew = replace(cfg.crew, enabled=True)
    generalist = replace(crew, shifts=tuple(replace(s, technicians=("both",) * len(s.technicians))
                                            for s in crew.shifts))
    # the idealised head-count (cfg.technicians) on every shift, now walking
    two_each = replace(crew, shifts=tuple(replace(s, technicians=("both",) * cfg.technicians)
                                          for s in crew.shifts))

    variants = {
        "ideal": (cfg, 0),
        "+travel": (cfg.with_crew(two_each), 0),
        "+night 1": (cfg.with_crew(generalist), len(order)),
        "realistic": (cfg.with_crew(crew), 0),
    }
    trained = crew
    for k, (shift, j) in enumerate(order, start=1):
        trained = trained.with_skills(shift, j, "both")
        if k < len(order):                       # all trained = "+night 1"
            variants[f"train {k}"] = (cfg.with_crew(trained), k)
    variants["hire"] = (cfg.with_crew(crew.with_extra(*HIRE)), 0)
    return variants


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: results/<config name>/crew_study")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    t0 = time.time()
    order, greedy_log = greedy_train_order(cfg, replace(cfg.crew, enabled=True), args.reps, args.seed)
    variants = build_variants(cfg, order)
    df = run_variants({k: c for k, (c, _) in variants.items()}, ["FIFO", "Kritiklik"], args.reps, args.seed)
    trained = {k: n for k, (_, n) in variants.items()}
    shift_hours = {s.name: s.hours for s in cfg.crew.shifts}
    df["trained"] = df["variant"].map(trained)
    # paid hours of cross-trained technicians, for the wage premium
    hours_of = [shift_hours[s] for s, _ in order]
    df["trained_duty_h"] = df["trained"].map(lambda n: sum(hours_of[:n]) * cfg.horizon_days)

    keep = ["variant", "trained", "policy", "replication", "throughput", "failures", "mean_wait_h",
            "elec_mean_wait_h", "mech_mean_wait_h", "bottleneck_mean_wait_h", "technician_utilization",
            "technicians_on_payroll", "duty_h", "trained_duty_h", "overtime_h", "travel_h",
            "downtime_cost", "labor_cost", "repair_parts_cost", "pm_parts_cost", "sensor_opex", "total_cost"]
    out = Path(args.out) if args.out else ROOT / "results" / Path(args.config).stem / "crew_study"
    out.parent.mkdir(parents=True, exist_ok=True)
    df[keep].round(4).to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".json").write_text(json.dumps({
        "config": cfg_path.as_posix(),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "scenario": cfg.name,
        "horizon_days": cfg.horizon_days,
        "replications": args.reps,
        "base_seed": args.seed,
        "maintenance_strategy": cfg.maintenance.strategy,
        "ideal_technicians": cfg.technicians,
        "shifts": [{"name": s.name, "start_hour": s.start_hour, "hours": s.hours, "technicians": list(s.technicians)}
                   for s in cfg.crew.shifts],
        "train_order": [{"shift": s, "index": j, "skill": dict((x.name, x.technicians) for x in cfg.crew.shifts)[s][j]}
                        for s, j in order],
        "greedy_log": greedy_log,
        "hire": {"shift": HIRE[0], "skill": HIRE[1]},
        "technician_hourly_cost": cfg.technician_hourly_cost,
        "overtime_premium": cfg.crew.overtime_premium,
        "generated": date.today().isoformat(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"greedy order {order}; {len(variants)} variants x 2 policies x {args.reps} reps = {len(df)} runs "
          f"in {time.time() - t0:.0f}s")
    print(f"wrote {out.with_suffix('.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
