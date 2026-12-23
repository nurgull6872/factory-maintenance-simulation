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
    pms: pd.DataFrame = field(repr=False, default_factory=pd.DataFrame)
    technician_labels: list[str] = field(default_factory=list)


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
        down_h = hours["waiting_repair"] + hours["in_repair"] + hours["in_pm"]
        machine_rows.append({
            "machine": m.id,
            "model": m.params.model or "",
            "age": m.params.age,
            "station": m.station.name,
            "station_id": m.station.id,
            **{f"{s}_h": h for s, h in hours.items()},
            "down_h": down_h,
            "availability": 1.0 - down_h / horizon_h,
            "failures": m.failures,
            "pms": m.pms,
            "units": m.units_done,
            "downtime_cost": down_h * m.station.downtime_cost_per_hour,
        })
    machines = pd.DataFrame(machine_rows)

    labels = [t.label for t in factory.crew.technicians]
    shift_of = {t.index: t.label.split(" ")[0] if t.start_hour is not None else "" for t in factory.crew.technicians}
    repair_rows = []
    for r in factory.crew.completed:
        repair_rows.append({
            "machine": r.machine.id,
            "station": r.machine.station.name,
            "station_id": r.machine.station.id,
            "technician": r.technician,
            "technician_label": labels[r.technician],
            "shift": shift_of[r.technician],
            "skill": r.skill,
            "requested_h": r.requested_at / MIN_PER_HOUR,
            "start_h": r.started_at / MIN_PER_HOUR,
            "end_h": r.finished_at / MIN_PER_HOUR,
            "wait_h": (r.started_at - r.requested_at) / MIN_PER_HOUR,
            "travel_h": r.travel_minutes / MIN_PER_HOUR,
            "repair_h": r.repair_minutes / MIN_PER_HOUR,
            **{f"dispatch_{k}": v for k, v in r.score_at_dispatch.items()},
        })
    repairs = pd.DataFrame(repair_rows, columns=[
        "machine", "station", "station_id", "technician", "technician_label", "shift", "skill", "requested_h",
        "start_h", "end_h", "wait_h", "travel_h", "repair_h",
    ] if not repair_rows else None)

    pms = pd.DataFrame([{
        "machine": p.machine.id,
        "station": p.machine.station.name,
        "station_id": p.machine.station.id,
        "technician": p.technician,
        "technician_label": labels[p.technician],
        "requested_h": p.requested_at / MIN_PER_HOUR,
        "start_h": p.started_at / MIN_PER_HOUR,
        "end_h": p.finished_at / MIN_PER_HOUR,
        "wait_h": (p.started_at - p.requested_at) / MIN_PER_HOUR,
        "pm_h": p.pm_minutes / MIN_PER_HOUR,
    } for p in factory.crew.completed_pm], columns=[
        "machine", "station", "station_id", "technician", "technician_label", "requested_h", "start_h", "end_h",
        "wait_h", "pm_h",
    ])

    output = (
        pd.DataFrame([(s.hour, s.finished) for s in factory.output_series], columns=["hour", "finished"])
        .drop_duplicates("hour", keep="last")
        .reset_index(drop=True)
    )

    ideal = cfg.bottleneck_capacity_per_min * cfg.horizon_min
    crew = factory.crew
    busy_h = sum(crew.busy_minutes) / MIN_PER_HOUR
    overtime_h = sum(crew.overtime_minutes) / MIN_PER_HOUR
    duty_h = crew.duty_minutes / MIN_PER_HOUR
    downtime_cost = float(machines["downtime_cost"].sum())
    # hours actually spent on jobs, plus the legal premium on the overtime part of them
    labor_cost = (busy_h + overtime_h * cfg.crew.overtime_premium) * cfg.technician_hourly_cost
    repair_parts_cost = float(sum(r.machine.params.repair_parts_cost for r in factory.crew.completed))
    # PM parts at factor 1, so the dashboard can rescale them without re-running
    pm_parts_base = float(sum(p.machine.params.repair_parts_cost for p in factory.crew.completed_pm))
    pm_parts_cost = pm_parts_base * cfg.maintenance.pm_parts_factor
    months = cfg.horizon_days / 30.0
    sensor_opex = cfg.sensor_machines * cfg.costs.sensor_opex_per_machine_month * months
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
        "technician_utilization": busy_h / duty_h if duty_h else 0.0,
        "technicians_on_payroll": float(len(crew.technicians)),
        "duty_h": duty_h,
        "overtime_h": overtime_h,
        "travel_h": sum(crew.travel_minutes) / MIN_PER_HOUR,
        "elec_failures": float((repairs["skill"] == "elec").sum()) if len(repairs) else 0.0,
        "elec_mean_wait_h": (float(repairs.loc[repairs["skill"] == "elec", "wait_h"].mean())
                             if len(repairs) and (repairs["skill"] == "elec").any() else 0.0),
        "mech_mean_wait_h": (float(repairs.loc[repairs["skill"] == "mech", "wait_h"].mean())
                             if len(repairs) and (repairs["skill"] == "mech").any() else 0.0),
        "pms_completed": float(len(pms)),
        "unplanned_downtime_h": float((machines["waiting_repair_h"] + machines["in_repair_h"]).sum()),
        "planned_downtime_h": float(machines["in_pm_h"].sum()),
        "mean_availability": float(machines["availability"].mean()),
        "downtime_cost": downtime_cost,
        "labor_cost": labor_cost,
        "repair_parts_cost": repair_parts_cost,
        "pm_parts_base": pm_parts_base,
        "pm_parts_cost": pm_parts_cost,
        "sensor_machines": float(cfg.sensor_machines),
        "sensor_opex": sensor_opex,
        "total_cost": downtime_cost + labor_cost + repair_parts_cost + pm_parts_cost + sensor_opex,
    }
    return SimulationResult(policy, seed, cfg, kpis, machines, repairs, output, pms, labels)
