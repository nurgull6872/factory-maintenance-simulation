"""Maintenance strategy study: reactive vs preventive (interval sweep) vs predictive (sensor sweep).

Writes results/maintenance_study.csv (one row per variant x policy x replication)
and results/maintenance_study.json (metadata), which the dashboard reads.

    uv run python scripts/maintenance_study.py configs/textile.yaml --reps 30
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd

from factorysim import load_config
from factorysim.experiments import run_variants

ROOT = Path(__file__).resolve().parents[1]
PREVENTIVE_INTERVALS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]
THRESHOLDS = [0.1, 0.2, 0.3]
ERRORS = [0.0, 0.1, 0.2, 0.3, 0.4]
PM_DURATION_CHECK = [0.7, 1.0]   # robustness of the "PM takes 40% of a repair" assumption


def build_variants(cfg):
    variants, meta = {}, []

    def add(name, **m):
        variants[name] = cfg.with_maintenance(**m) if m else cfg
        mc = variants[name].maintenance
        meta.append({"variant": name, "strategy": mc.strategy, "pm_interval_factor": mc.pm_interval_factor,
                     "health_threshold": mc.health_threshold, "prediction_error": mc.prediction_error,
                     "pm_duration_factor": mc.pm_duration_factor})

    add("reactive")
    for k in PREVENTIVE_INTERVALS:
        add(f"preventive k={k}", strategy="preventive", pm_interval_factor=k)
    for thr in THRESHOLDS:
        for err in ERRORS:
            add(f"predictive thr={thr} err={err}", strategy="predictive", health_threshold=thr, prediction_error=err)
    for d in PM_DURATION_CHECK:
        add(f"preventive k=0.8 pm={d}", strategy="preventive", pm_interval_factor=0.8, pm_duration_factor=d)
        add(f"predictive thr=0.2 err=0.2 pm={d}", strategy="predictive", health_threshold=0.2,
            prediction_error=0.2, pm_duration_factor=d)
    return variants, pd.DataFrame(meta)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "maintenance_study"))
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    variants, meta = build_variants(cfg)
    t0 = time.time()
    df = run_variants(variants, ["FIFO", "Kritiklik"], args.reps, args.seed)
    df = df.merge(meta, on="variant", how="left")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = ["variant", "strategy", "pm_interval_factor", "health_threshold", "prediction_error",
            "pm_duration_factor", "policy", "replication", "throughput", "failures", "pms_completed",
            "technician_utilization", "unplanned_downtime_h", "planned_downtime_h", "downtime_cost",
            "labor_cost", "total_cost", "bottleneck_mean_wait_h", "mean_availability"]
    df[keep].round(4).to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".json").write_text(json.dumps({
        "config": cfg_path.as_posix(),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "scenario": cfg.name,
        "technicians": cfg.technicians,
        "horizon_days": cfg.horizon_days,
        "replications": args.reps,
        "base_seed": args.seed,
        "generated": date.today().isoformat(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(variants)} variants x 2 policies x {args.reps} reps = {len(df)} runs in {time.time() - t0:.0f}s")
    print(f"wrote {out.with_suffix('.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
