"""Fleet renewal study: which machines should be replaced first?

With the scenario's machine fleet switched on (models and ages), every machine is
replaced in turn by a new machine of its station's `replace_with` model, each with
the same failure scenarios (common random numbers). Machines are ranked by payback
(price / monthly benefit, benefit = cost saving + extra output x unit margin), then
replaced cumulatively in that order to show diminishing returns.

    uv run python scripts/fleet_study.py configs/textile.yaml --reps 30
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factorysim import load_config  # noqa: E402
from factorysim.economics import payback_months  # noqa: E402
from factorysim.experiments import run_variants  # noqa: E402

POLICY = "Kritiklik"
MAX_CUMULATIVE = 8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: results/<config name>/fleet_study")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    base = load_config(cfg_path).with_fleet(enabled=True)
    t0 = time.time()

    machines = {}   # variant -> (station, k, price)
    variants = {"baseline": base}
    for st in base.stations:
        if not st.replace_with or not st.units:
            continue
        price = base.fleet.model(st.replace_with).price
        for k in range(st.machines):
            name = f"replace {st.id}-{k + 1}"
            variants[name] = base.with_unit(st.id, k, st.replace_with, 0.0)
            machines[name] = (st, k, price)
    df1 = run_variants(variants, [POLICY], args.reps, args.seed)

    months = base.horizon_days / 30.0
    mean = df1.groupby("variant")[["total_cost", "throughput"]].mean() / months
    ranking = []
    for name, (st, k, price) in machines.items():
        benefit = (mean.loc["baseline", "total_cost"] - mean.loc[name, "total_cost"]
                   + (mean.loc[name, "throughput"] - mean.loc["baseline", "throughput"]) * base.unit_margin)
        ranking.append((payback_months(price, benefit), name))
    order = [n for _, n in sorted(ranking)]

    cumulative, cfg = {}, base
    for i, name in enumerate(order[:MAX_CUMULATIVE], start=1):
        st, k, _ = machines[name]
        cfg = cfg.with_unit(st.id, k, st.replace_with, 0.0)
        cumulative[f"top {i}"] = cfg
    df2 = run_variants(cumulative, [POLICY], args.reps, args.seed)

    def describe(df, stage):
        rows = []
        for name in df["variant"]:
            if name == "baseline":
                rows.append(("baseline", 0, "", "", "", 0.0, 0.0))
                continue
            if stage == "single":
                st, k, price = machines[name]
                key = name
            else:
                key = order[int(name.split()[1]) - 1]
                st, k, _ = machines[key]
                price = sum(machines[n][2] for n in order[: int(name.split()[1])])
            u = st.units[k]
            rows.append((stage, order.index(key) + 1 if stage == "single" else int(name.split()[1]),
                         st.id, f"{st.id}-{k + 1}", u.model or "", u.age, price))
        cols = ["stage", "rank", "station_id", "machine", "model", "age", "price"]
        return df.assign(**{c: [r[i] for r in rows] for i, c in enumerate(cols)})

    out_df = describe(df1, "single")
    out_df = out_df.assign(stage=out_df["stage"].where(out_df["variant"] != "baseline", "baseline"))
    out_df = pd.concat([out_df, describe(df2, "cumulative")], ignore_index=True)

    out = Path(args.out) if args.out else ROOT / "results" / cfg_path.stem / "fleet_study"
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = ["stage", "variant", "rank", "station_id", "machine", "model", "age", "price", "replication",
            "throughput", "failures", "technician_utilization", "downtime_cost", "labor_cost",
            "repair_parts_cost", "total_cost"]
    out_df[keep].round(4).to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".json").write_text(json.dumps({
        "config": cfg_path.as_posix(),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "scenario": base.name,
        "policy": POLICY,
        "technicians": base.technicians,
        "horizon_days": base.horizon_days,
        "replications": args.reps,
        "base_seed": args.seed,
        "unit_margin": base.unit_margin,
        "maintenance_strategy": base.maintenance.strategy,
        "order": order,
        "generated": date.today().isoformat(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(variants)} single + {len(cumulative)} cumulative variants x {args.reps} reps in "
          f"{time.time() - t0:.0f}s; top: {order[:5]}")
    print(f"wrote {out.with_suffix('.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
