import pytest

from factorysim import config_from_dict, run_simulation
from factorysim.config import MaintenanceConfig
from factorysim.model import Factory
from factorysim.policies import FIFOPolicy


def line(**maintenance):
    return config_from_dict({
        "name": "pm-test",
        "horizon_days": 20,
        "technicians": 2,
        "maintenance": maintenance,
        "stations": [
            {"id": "a", "name": "A", "machines": 2, "process_time_min": 20, "mtbf_hours": 30,
             "mttr_hours": 3, "weibull_shape": 2.5, "downtime_cost_per_hour": 100, "buffer_after": 8},
            {"id": "b", "name": "B", "machines": 1, "process_time_min": 9, "mtbf_hours": 30,
             "mttr_hours": 3, "weibull_shape": 2.5, "downtime_cost_per_hour": 300},
        ],
    })


def test_reactive_never_does_planned_maintenance():
    r = run_simulation(line(), "FIFO", seed=0)
    assert r.kpis["pms_completed"] == 0
    assert r.kpis["planned_downtime_h"] == 0


def test_preventive_trades_failures_for_planned_stops():
    reactive = run_simulation(line(), "FIFO", seed=1).kpis
    prev = run_simulation(line(strategy="preventive", pm_interval_factor=0.4), "FIFO", seed=1).kpis
    assert prev["pms_completed"] > 0
    assert prev["failures"] < 0.5 * reactive["failures"]


def test_perfect_sensor_with_ample_crew_prevents_almost_all_failures():
    cfg = line(strategy="predictive", health_threshold=0.3, prediction_error=0.0).with_overrides(technicians=10)
    r = run_simulation(cfg, "FIFO", seed=2).kpis
    assert r["pms_completed"] > 20
    assert r["failures"] <= 1


def test_noisy_sensor_misses_some_failures():
    perfect = line(strategy="predictive", health_threshold=0.2, prediction_error=0.0)
    noisy = line(strategy="predictive", health_threshold=0.2, prediction_error=0.3)
    f_perfect = sum(run_simulation(perfect, "FIFO", seed=s).kpis["failures"] for s in range(3))
    f_noisy = sum(run_simulation(noisy, "FIFO", seed=s).kpis["failures"] for s in range(3))
    assert f_noisy > f_perfect


@pytest.mark.parametrize("strategy", ["preventive", "predictive"])
def test_state_times_add_up_with_pm(strategy):
    cfg = line(strategy=strategy, pm_interval_factor=0.5)
    r = run_simulation(cfg, "Kritiklik", seed=3)
    cols = ["working_h", "starved_h", "blocked_h", "waiting_repair_h", "in_repair_h", "in_pm_h"]
    assert r.machines[cols].sum(axis=1).to_numpy() == pytest.approx(cfg.horizon_min / 60)
    assert r.machines["pms"].sum() >= len(r.pms)  # a PM still running at the end is counted on the machine


def test_crew_never_exceeds_size_with_repairs_and_pm():
    cfg = line(strategy="preventive", pm_interval_factor=0.5)
    r = run_simulation(cfg, "FIFO", seed=4)
    spans = [(s, e) for s, e in zip(r.repairs["start_h"], r.repairs["end_h"])] + \
            [(s, e) for s, e in zip(r.pms["start_h"], r.pms["end_h"])]
    events = sorted([(s, 1) for s, _ in spans] + [(e, -1) for _, e in spans], key=lambda x: (x[0], x[1]))
    busy = peak = 0
    for _, d in events:
        busy += d
        peak = max(peak, busy)
    assert peak <= cfg.technicians


def test_pm_never_starts_while_a_repair_is_waiting():
    cfg = line(strategy="preventive", pm_interval_factor=0.5).with_overrides(technicians=1)
    f = Factory(cfg, FIFOPolicy(), seed=5)
    f.run()
    for pm in f.crew.completed_pm:
        waiting = [r for r in f.crew.completed if r.requested_at < pm.started_at < r.started_at]
        assert not waiting


def test_maintenance_config_validation():
    with pytest.raises(ValueError):
        MaintenanceConfig(strategy="sometimes")
    with pytest.raises(ValueError):
        MaintenanceConfig(health_threshold=1.5)
