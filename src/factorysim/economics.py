"""Sensor investment economics on top of simulation results.

Simulation rows carry every cost component separately, so prices can be changed
after the fact (in the dashboard) without re-running the simulation:

    total = downtime + labor + parts_scale * (repair_parts + pm_parts_factor * pm_parts_base)
            + sensor_machines * opex_per_machine_month * months

Payback compares a sensor deployment with the best alternative that needs no
sensors (by default preventive maintenance at its best interval): the one-off
sensor capex divided by the monthly saving, which already includes sensor opex.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Prices:
    sensor_capex_per_machine: float
    sensor_opex_per_machine_month: float
    pm_parts_factor: float = 0.5
    parts_scale: float = 1.0      # multiplies all spare-parts costs
    horizon_days: float = 30.0

    @property
    def months(self) -> float:
        return self.horizon_days / 30.0


def recost(df: pd.DataFrame, prices: Prices) -> pd.DataFrame:
    """Return a copy of simulation rows with cost columns recomputed for `prices`."""
    out = df.copy()
    out["repair_parts_cost"] = df["repair_parts_cost"] * prices.parts_scale
    out["pm_parts_cost"] = df["pm_parts_base"] * prices.pm_parts_factor * prices.parts_scale
    out["sensor_opex"] = df["sensor_machines"] * prices.sensor_opex_per_machine_month * prices.months
    out["total_cost"] = (df["downtime_cost"] + df["labor_cost"] + out["repair_parts_cost"]
                         + out["pm_parts_cost"] + out["sensor_opex"])
    return out


def payback_months(capex: float, monthly_saving: float) -> float:
    """Months to recover `capex`; inf when the deployment does not save money."""
    if capex <= 0:
        return 0.0 if monthly_saving > 0 else math.inf
    return capex / monthly_saving if monthly_saving > 0 else math.inf


def investment_case(baseline: pd.DataFrame, candidate: pd.DataFrame, prices: Prices) -> dict:
    """Compare mean monthly cost of `candidate` against `baseline` (already recosted rows)."""
    base_m = baseline["total_cost"].mean() / prices.months
    cand_m = candidate["total_cost"].mean() / prices.months
    machines = float(candidate["sensor_machines"].mean())
    capex = machines * prices.sensor_capex_per_machine
    saving = base_m - cand_m
    return {
        "sensor_machines": machines,
        "capex": capex,
        "baseline_cost_month": base_m,
        "candidate_cost_month": cand_m,
        "monthly_saving": saving,
        "payback_months": payback_months(capex, saving),
        "first_year_net": 12 * saving - capex,
        "throughput_gain": float(candidate["throughput"].mean() - baseline["throughput"].mean()),
    }


def deployment_table(dep: pd.DataFrame, prices: Prices) -> pd.DataFrame:
    """Per-station (single) and cumulative payback from results/sensor_deployment.csv rows."""
    dep = recost(dep, prices)
    base = dep[(dep["stage"] == "single") & (dep["rank"] == 0)]
    rows = []
    for (stage, rank), g in dep[dep["rank"] > 0].groupby(["stage", "rank"]):
        case = investment_case(base, g, prices)
        rows.append({"stage": stage, "rank": int(rank), "stations": g["stations"].iloc[0], **case})
    table = pd.DataFrame(rows).sort_values(["stage", "rank"]).reset_index(drop=True)
    # marginal payback of each cumulative step: what the next station adds
    cum = table["stage"] == "cumulative"
    prev_capex = table.loc[cum, "capex"].shift(fill_value=0.0)
    prev_saving = table.loc[cum, "monthly_saving"].shift(fill_value=0.0)
    table.loc[cum, "marginal_capex"] = table.loc[cum, "capex"] - prev_capex
    table.loc[cum, "marginal_saving"] = table.loc[cum, "monthly_saving"] - prev_saving
    table.loc[cum, "marginal_payback_months"] = [
        payback_months(c, s) for c, s in zip(table.loc[cum, "marginal_capex"], table.loc[cum, "marginal_saving"])
    ]
    return table


def payback_grid(study: pd.DataFrame, prices: Prices, capex_values, baseline_variant: str,
                 policy: str = "Kritiklik") -> pd.DataFrame:
    """Payback (months) over sensor price x sensor quality (prediction error).

    For each prediction error the threshold with the lowest mean cost is used:
    a plant would tune the threshold to the sensor it bought.
    """
    df = recost(study[study["policy"] == policy], prices)
    base = df[df["variant"] == baseline_variant]
    pred = df[df["strategy"] == "predictive"]
    if "pm_duration_factor" in pred:
        pred = pred[pred["pm_duration_factor"] == base["pm_duration_factor"].iloc[0]]
    rows = []
    for err, g in pred.groupby("prediction_error"):
        best_var = g.groupby("variant")["total_cost"].mean().idxmin()
        best = g[g["variant"] == best_var]
        for capex in capex_values:
            p = Prices(capex, prices.sensor_opex_per_machine_month, prices.pm_parts_factor,
                       prices.parts_scale, prices.horizon_days)
            case = investment_case(base, best, p)
            rows.append({"prediction_error": err, "capex_per_machine": capex,
                         "threshold": float(best["health_threshold"].iloc[0]), **case})
    return pd.DataFrame(rows)


def crew_costs(df: pd.DataFrame, hourly_cost: float, wage_premium: float, overtime_premium: float) -> pd.DataFrame:
    """Replace the job-hours labour cost with the crew's payroll.

    payroll = (paid shift hours + wage_premium x shift hours of cross-trained technicians) x rate
              + overtime hours x rate x (1 + overtime_premium)

    The simulation's `labor_cost` only counts hours spent on jobs; comparing crews of
    different size needs the full payroll, since an idle technician is still paid.
    """
    out = df.copy()
    out["payroll"] = ((df["duty_h"] + wage_premium * df["trained_duty_h"]) * hourly_cost
                      + df["overtime_h"] * hourly_cost * (1 + overtime_premium))
    out["crew_total_cost"] = df["total_cost"] - df["labor_cost"] + out["payroll"]
    return out
