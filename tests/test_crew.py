import pytest

from factorysim import config_from_dict, run_simulation
from factorysim.config import CrewConfig, ShiftConfig
from factorysim.economics import crew_costs
from factorysim.model import Technician

import pandas as pd


def line(crew=None, elec=0.0):
    return config_from_dict({
        "name": "crew-test",
        "horizon_days": 10,
        "technicians": 2,
        "technician_hourly_cost": 100,
        "crew": crew or {},
        "stations": [
            {"id": "a", "name": "A", "machines": 2, "process_time_min": 20, "mtbf_hours": 20, "mttr_hours": 2,
             "weibull_shape": 2.0, "downtime_cost_per_hour": 100, "buffer_after": 8, "position_m": 0,
             "electrical_share": elec},
            {"id": "b", "name": "B", "machines": 1, "process_time_min": 9, "mtbf_hours": 20, "mttr_hours": 2,
             "weibull_shape": 2.0, "downtime_cost_per_hour": 300, "position_m": 300, "electrical_share": elec},
        ],
    })


def shifts(night=("mech",)):
    return [{"name": "D", "start_hour": 6, "technicians": ["mech", "elec"]},
            {"name": "E", "start_hour": 14, "technicians": ["mech", "elec"]},
            {"name": "N", "start_hour": 22, "technicians": list(night)}]


def test_disabled_crew_ignores_skills_and_positions():
    # positions and electrical shares change nothing while the crew is idealised
    base = run_simulation(line(), "Kritiklik", seed=3).kpis
    other = run_simulation(line(elec=0.6, crew={"enabled": False, "shifts": shifts()}), "Kritiklik", seed=3).kpis
    assert base["throughput"] == other["throughput"]
    assert base["total_cost"] == pytest.approx(other["total_cost"])
    assert other["travel_h"] == 0 and other["overtime_h"] == 0


def test_technicians_only_take_jobs_their_skill_covers():
    cfg = line(elec=0.5, crew={"enabled": True, "shifts": shifts(), "walk_speed_m_per_min": 50,
                               "workshop_position_m": 150})
    r = run_simulation(cfg, "FIFO", seed=1)
    skills = {i: lab.split("· ")[1] for i, lab in enumerate(r.technician_labels)}
    for row in r.repairs.itertuples():
        assert {"mech": "M", "elec": "E"}[row.skill] in skills[row.technician] or skills[row.technician] == "M+E"
    assert r.kpis["travel_h"] > 0


def test_repairs_start_only_on_shift_and_overtime_is_counted():
    cfg = line(elec=0.3, crew={"enabled": True, "shifts": shifts(), "walk_speed_m_per_min": 50})
    r = run_simulation(cfg, "FIFO", seed=2)
    starts = {0: 6, 1: 6, 2: 14, 3: 14, 4: 22}
    for row in r.repairs.itertuples():
        dispatch_h = row.start_h - row.travel_h
        phase = (dispatch_h - starts[row.technician]) % 24
        assert phase <= 8 + 1e-6
    assert r.kpis["overtime_h"] > 0
    assert r.kpis["duty_h"] == pytest.approx(5 * 8 * 10)


def test_electrical_failures_wait_longer_without_a_night_electrician():
    real = line(elec=0.5, crew={"enabled": True, "shifts": shifts()})
    trained = line(elec=0.5, crew={"enabled": True, "shifts": shifts(night=("both",))})
    w_real = sum(run_simulation(real, "FIFO", seed=s).kpis["elec_mean_wait_h"] for s in range(4))
    w_trained = sum(run_simulation(trained, "FIFO", seed=s).kpis["elec_mean_wait_h"] for s in range(4))
    assert w_trained < w_real


def test_shift_windows_wrap_around_midnight():
    night = Technician(0, "N", frozenset({"mech"}), start_hour=22, hours=8, position=0)
    assert night.minutes_to_shift_end(23 * 60) == pytest.approx(7 * 60)
    assert night.minutes_to_shift_end(5 * 60) == pytest.approx(60)
    assert night.minutes_to_shift_end(12 * 60) == 0
    assert night.minutes_to_shift_start(12 * 60) == pytest.approx(10 * 60)


def test_crew_helpers_and_validation():
    crew = CrewConfig(enabled=True, shifts=[ShiftConfig("N", 22, ("mech",))])
    assert crew.with_skills("N", 0, "both").shifts[0].technicians == ("both",)
    assert crew.with_extra("N", "elec").headcount == 2
    with pytest.raises(ValueError, match="unknown skills"):
        ShiftConfig("X", 0, ("plumber",))
    with pytest.raises(ValueError, match="at least one shift"):
        CrewConfig(enabled=True, shifts=())


def test_crew_costs_payroll():
    df = pd.DataFrame([{"duty_h": 100, "trained_duty_h": 50, "overtime_h": 10, "labor_cost": 999,
                        "total_cost": 5_999}])
    out = crew_costs(df, hourly_cost=10, wage_premium=0.1, overtime_premium=0.5)
    assert out["payroll"].iloc[0] == pytest.approx((100 + 5) * 10 + 10 * 15)
    assert out["crew_total_cost"].iloc[0] == pytest.approx(5_000 + 1_200)
