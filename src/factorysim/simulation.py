"""Run one simulation and turn the raw model state into KPIs and tables."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .config import FactoryConfig
from .model import MIN_PER_HOUR, STATES, Factory
from .policies import make_policy


@dataclass
class SimulationResult:
    policy: str
    seed: int
    config: FactoryConfig
    kpis: dict[str, float]
    machines: pd.DataFrame = field(repr=False)
    repairs: pd.DataFrame = field(repr=False)
    output: pd.DataFrame = field(repr=False)


def run_simulation(config: FactoryConfig, policy: str, seed: int = 0) -> SimulationResult:
    factory = Factory(config, make_policy(policy), seed=seed)
    factory.run()
    return _collect(factory, policy, seed)


def _collect(factory: Factory, policy: str, seed: int) -> SimulationResult:
    cfg = factory.config
    horizon_h = cfg.horizon_min / MIN_PER_HOUR

    machine_rows = []
    for m in factory.machines:
        hours = {s: m.time_in_state.get(s, 0.0) / MIN_PER_HOUR for s in STATES}
        down_h = hours["waiting_repair"] + hours["in_repair"]
        machine_rows.append({
            "machine": m.id,
            "station": m.station.name,
            "station_id": m.station.id,
            **{f"{s}_h": h for s, h in hours.items()},
            "down_h": down_h,
            "availability": 1.0 - down_h / horizon_h,
            "failures": m.failures,
            "units": m.units_done,
            "downtime_cost": down_h * m.station.downtime_cost_per_hour,
        })
    machines = pd.DataFrame(machine_rows)

    repair_rows = []
    for r in factory.crew.completed:
        repair_rows.append({
            "machine": r.machine.id,
            "station": r.machine.station.name,
            "station_id": r.machine.station.id,
            "technician": r.technician,
            "requested_h": r.requested_at / MIN_PER_HOUR,
            "start_h": r.started_at / MIN_PER_HOUR,
            "end_h": r.finished_at / MIN_PER_HOUR,
            "wait_h": (r.started_at - r.requested_at) / MIN_PER_HOUR,
            "repair_h": r.repair_minutes / MIN_PER_HOUR,
            **{f"dispatch_{k}": v for k, v in r.score_at_dispatch.items()},
        })
    repairs = pd.DataFrame(repair_rows)

    output = (
        pd.DataFrame([(s.hour, s.finished) for s in factory.output_series], columns=["hour", "finished"])
        .drop_duplicates("hour", keep="last")
        .reset_index(drop=True)
    )

    ideal = cfg.bottleneck_capacity_per_min * cfg.horizon_min
    busy_h = sum(factory.crew.busy_minutes) / MIN_PER_HOUR
    downtime_cost = float(machines["downtime_cost"].sum())
    labor_cost = busy_h * cfg.technician_hourly_cost
    bottleneck_id = cfg.bottleneck_station.id

    kpis = {
        "throughput": float(factory.finished),
        "throughput_per_day": factory.finished / cfg.horizon_days,
        "ideal_throughput": ideal,
        "line_efficiency": factory.finished / ideal,
        "failures": float(machines["failures"].sum()),
        "repairs_completed": float(len(repairs)),
        "repairs_pending_at_end": float(len(factory.crew.pending)),
        "mean_wait_h": float(repairs["wait_h"].mean()) if len(repairs) else 0.0,
        "p90_wait_h": float(repairs["wait_h"].quantile(0.9)) if len(repairs) else 0.0,
        "bottleneck_mean_wait_h": (
            float(repairs.loc[repairs["station_id"] == bottleneck_id, "wait_h"].mean())
            if len(repairs) and (repairs["station_id"] == bottleneck_id).any() else 0.0
        ),
        "technician_utilization": busy_h / (horizon_h * cfg.technicians),
        "mean_availability": float(machines["availability"].mean()),
        "downtime_cost": downtime_cost,
        "labor_cost": labor_cost,
        "total_cost": downtime_cost + labor_cost,
    }
    return SimulationResult(policy, seed, cfg, kpis, machines, repairs, output)
