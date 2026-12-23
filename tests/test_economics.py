import math

import pandas as pd
import pytest

from factorysim import config_from_dict, run_simulation
from factorysim.economics import Prices, deployment_table, investment_case, payback_months, recost


def line(maintenance=None, costs=None):
    return config_from_dict({
        "name": "cost-test",
        "horizon_days": 20,
        "technicians": 2,
        "maintenance": maintenance or {},
        "costs": costs or {},
        "stations": [
            {"id": "a", "name": "A", "machines": 2, "process_time_min": 20, "mtbf_hours": 30, "mttr_hours": 3,
             "weibull_shape": 2.5, "downtime_cost_per_hour": 100, "repair_parts_cost": 500, "buffer_after": 8},
            {"id": "b", "name": "B", "machines": 1, "process_time_min": 9, "mtbf_hours": 30, "mttr_hours": 3,
             "weibull_shape": 2.5, "downtime_cost_per_hour": 300, "repair_parts_cost": 2000},
        ],
    })


def test_total_cost_is_sum_of_components():
    cfg = line({"strategy": "predictive", "pm_parts_factor": 0.5},
               {"sensor_capex_per_machine": 1000, "sensor_opex_per_machine_month": 30})
    k = run_simulation(cfg, "FIFO", seed=0).kpis
    parts = ["downtime_cost", "labor_cost", "repair_parts_cost", "pm_parts_cost", "sensor_opex"]
    assert k["total_cost"] == pytest.approx(sum(k[p] for p in parts))
    assert k["pm_parts_cost"] == pytest.approx(0.5 * k["pm_parts_base"])
    assert k["sensor_machines"] == 3
    assert k["sensor_opex"] == pytest.approx(3 * 30 * 20 / 30)


def test_repair_parts_follow_station_prices():
    r = run_simulation(line(), "FIFO", seed=1)
    n = r.repairs.groupby("station_id").size()
    assert r.kpis["repair_parts_cost"] == pytest.approx(500 * n.get("a", 0) + 2000 * n.get("b", 0))
    assert r.kpis["repair_parts_cost"] > 0
    assert r.kpis["pm_parts_cost"] == 0 and r.kpis["sensor_opex"] == 0


def test_station_strategy_override_only_monitors_chosen_station():
    cfg = line({"strategy": "reactive", "station_strategies": {"b": "predictive"}, "prediction_error": 0.0})
    assert cfg.sensor_machines == 1
    r = run_simulation(cfg, "FIFO", seed=2)
    assert r.kpis["pms_completed"] > 0
    assert set(r.pms["station_id"]) == {"b"}


def test_unknown_station_in_override_is_rejected():
    with pytest.raises(ValueError, match="unknown stations"):
        line({"station_strategies": {"zzz": "predictive"}})


def test_recost_matches_simulation_when_prices_are_unchanged():
    cfg = line({"strategy": "predictive", "pm_parts_factor": 0.5},
               {"sensor_capex_per_machine": 1000, "sensor_opex_per_machine_month": 30})
    df = pd.DataFrame([run_simulation(cfg, "FIFO", seed=s).kpis for s in range(3)])
    again = recost(df, Prices(1000, 30, 0.5, 1.0, 20))
    assert again["total_cost"].tolist() == pytest.approx(df["total_cost"].tolist())


def test_payback_months():
    assert payback_months(1200, 100) == 12
    assert math.isinf(payback_months(1200, -5))
    assert payback_months(0, 10) == 0


def _rows(variant, stage, rank, stations, cost, machines):
    base = dict(downtime_cost=cost, labor_cost=0.0, repair_parts_cost=0.0, pm_parts_base=0.0, pm_parts_cost=0.0,
                sensor_machines=machines, sensor_opex=0.0, total_cost=cost, throughput=100.0)
    return [dict(base, variant=variant, stage=stage, rank=rank, stations=stations, replication=r) for r in range(2)]


def test_deployment_table_payback_and_marginal_steps():
    dep = pd.DataFrame(
        _rows("baseline", "single", 0, "", 10_000, 0)
        + _rows("only x", "single", 1, "x", 8_000, 2)
        + _rows("top 1", "cumulative", 1, "x", 8_000, 2)
        + _rows("top 2", "cumulative", 2, "x,y", 7_500, 4)
    )
    t = deployment_table(dep, Prices(1_000, 0, horizon_days=30))
    cum = t[t["stage"] == "cumulative"].set_index("rank")
    assert cum.loc[1, "payback_months"] == pytest.approx(2_000 / 2_000)
    assert cum.loc[2, "marginal_payback_months"] == pytest.approx(2_000 / 500)
    case = investment_case(dep[dep["variant"] == "baseline"], dep[dep["variant"] == "only x"],
                           Prices(1_000, 0, horizon_days=30))
    assert case["first_year_net"] == pytest.approx(12 * 2_000 - 2_000)
