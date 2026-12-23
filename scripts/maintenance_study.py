"""Maintenance strategy study: reactive vs preventive (interval sweep) vs predictive (sensor sweep),
plus a sensor deployment study: which stations should get sensors first?

Writes, for the dashboard:
  results/<scenario>/maintenance_study.csv   one row per variant x policy x replication
  results/<scenario>/sensor_deployment.csv   station-by-station predictive deployment (criticality policy)
  results/<scenario>/maintenance_study.json  metadata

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
DEPLOY_ERROR = 0.2   # realistic sensor for the deployment study; its threshold is tuned from the sweep
COST_COLUMNS = ["downtime_cost", "labor_cost", "repair_parts_cost", "pm_parts_base", "pm_parts_cost",
                "sensor_machines", "sensor_opex", "total_cost"]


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


def deployment_study(cfg, reps, seed, deploy_base, deploy_sensor):
    """Rank stations by sensor payback, then deploy cumulatively in that order.

    Stations without sensors keep `deploy_base` (the best sensor-free strategy), so the
    payback measures what the sensor adds on top of good preventive maintenance.
    """
    base = cfg.with_maintenance(**deploy_base, **deploy_sensor)
    capex = cfg.costs.sensor_capex_per_machine
    single = {"baseline": base}
    for s in cfg.stations:
        single[f"only {s.id}"] = base.with_maintenance(station_strategies=((s.id, "predictive"),))
    df1 = run_variants(single, ["Kritiklik"], reps, seed)
    mean = df1.groupby("variant")["total_cost"].mean()
    rank = []
    for s in cfg.stations:
        saving = mean["baseline"] - mean[f"only {s.id}"]          # per horizon, opex included
        months = cfg.horizon_days / 30.0
        payback = capex * s.machines / (saving / months) if saving > 0 else float("inf")
        rank.append((payback, s.id))
    order = [sid for _, sid in sorted(rank)]

    cumulative = {}
    for i in range(1, len(order) + 1):
        chosen = tuple((sid, "predictive") for sid in order[:i])
        cumulative[f"top {i}"] = base.with_maintenance(station_strategies=chosen)
    df2 = run_variants(cumulative, ["Kritiklik"], reps, seed)

    df1["stage"], df2["stage"] = "single", "cumulative"
    df1["stations"] = df1["variant"].str.replace("only ", "", regex=False).replace("baseline", "")
    df2["stations"] = df2["variant"].map(lambda v: ",".join(order[: int(v.split()[1])]))
    df2["rank"] = df2["variant"].map(lambda v: int(v.split()[1]))
    df1["rank"] = df1["stations"].map(lambda sid: order.index(sid) + 1 if sid else 0)
    return pd.concat([df1, df2], ignore_index=True), order


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: results/<config name>/maintenance_study")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    variants, meta = build_variants(cfg)
    t0 = time.time()
    df = run_variants(variants, ["FIFO", "Kritiklik"], args.reps, args.seed)
    df = df.merge(meta, on="variant", how="left")

    out = Path(args.out) if args.out else ROOT / "results" / Path(args.config).stem / "maintenance_study"
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = ["variant", "strategy", "pm_interval_factor", "health_threshold", "prediction_error",
            "pm_duration_factor", "policy", "replication", "throughput", "failures", "pms_completed",
            "technician_utilization", "unplanned_downtime_h", "planned_downtime_h",
            "bottleneck_mean_wait_h", "mean_availability", *COST_COLUMNS]
    df[keep].round(4).to_csv(out.with_suffix(".csv"), index=False)

    kr = df[(df["policy"] == "Kritiklik") & (df["strategy"] == "preventive") & (df["pm_duration_factor"] == 0.4)]
    best_k = float(kr.groupby("pm_interval_factor")["total_cost"].mean().idxmin())
    deploy_base = dict(strategy="preventive", pm_interval_factor=best_k)
    kp = df[(df["policy"] == "Kritiklik") & (df["strategy"] == "predictive") & (df["pm_duration_factor"] == 0.4)
            & (df["prediction_error"] == DEPLOY_ERROR)]
    best_thr = float(kp.groupby("health_threshold")["total_cost"].mean().idxmin())
    deploy_sensor = dict(health_threshold=best_thr, prediction_error=DEPLOY_ERROR)
    dep, order = deployment_study(cfg, args.reps, args.seed, deploy_base, deploy_sensor)
    dep_keep = ["stage", "variant", "stations", "rank", "replication", "throughput", "failures",
                "pms_completed", "technician_utilization", *COST_COLUMNS]
    dep[dep_keep].round(4).to_csv(out.parent / "sensor_deployment.csv", index=False)
    out.with_suffix(".json").write_text(json.dumps({
        "config": cfg_path.as_posix(),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "scenario": cfg.name,
        "technicians": cfg.technicians,
        "horizon_days": cfg.horizon_days,
        "replications": args.reps,
        "base_seed": args.seed,
        "deployment_baseline": deploy_base,
        "deployment_sensor": deploy_sensor,
        "deployment_order": order,
        "sensor_capex_per_machine": cfg.costs.sensor_capex_per_machine,
        "sensor_opex_per_machine_month": cfg.costs.sensor_opex_per_machine_month,
        "pm_parts_factor": cfg.maintenance.pm_parts_factor,
        "generated": date.today().isoformat(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(variants)} variants x 2 policies x {args.reps} reps + deployment ({len(dep)} runs) "
          f"in {time.time() - t0:.0f}s; deployment order: {order}")
    print(f"wrote {out.with_suffix('.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
