from pathlib import Path

import pytest

from factorysim import config_from_dict, load_config, run_simulation
from factorysim.experiments import paired_difference, run_replications
from factorysim.model import Factory
from factorysim.policies import CriticalityPolicy, FIFOPolicy

ROOT = Path(__file__).resolve().parents[1]


def small_line(**overrides):
    """Three-station line; the middle station is the bottleneck."""
    d = {
        "name": "test",
        "horizon_days": 5,
        "technicians": 1,
        "stations": [
            {"id": "a", "name": "A", "machines": 1, "process_time_min": 10,
             "mtbf_hours": 20, "mttr_hours": 2, "downtime_cost_per_hour": 100, "buffer_after": 10},
            {"id": "b", "name": "B", "machines": 2, "process_time_min": 25,
             "mtbf_hours": 20, "mttr_hours": 2, "downtime_cost_per_hour": 500, "buffer_after": 10},
            {"id": "c", "name": "C", "machines": 1, "process_time_min": 8,
             "mtbf_hours": 20, "mttr_hours": 2, "downtime_cost_per_hour": 100},
        ],
    }
    d.update(overrides)
    return config_from_dict(d)


def no_failures(cfg):
    """Make failures practically impossible."""
    from dataclasses import replace

    return replace(cfg, stations=tuple(replace(s, mtbf_hours=1e12) for s in cfg.stations))


def test_textile_config_loads():
    cfg = load_config(ROOT / "configs" / "textile.yaml")
    assert len(cfg.stations) == 8
    assert cfg.bottleneck_station.id == "blowroom"


def test_config_rejects_missing_buffer():
    with pytest.raises(ValueError, match="buffer_after"):
        small_line(stations=[
            {"id": "a", "name": "A", "machines": 1, "process_time_min": 1,
             "mtbf_hours": 1, "mttr_hours": 1, "downtime_cost_per_hour": 1},
            {"id": "b", "name": "B", "machines": 1, "process_time_min": 1,
             "mtbf_hours": 1, "mttr_hours": 1, "downtime_cost_per_hour": 1},
        ])


def test_without_failures_line_runs_at_bottleneck_rate():
    cfg = no_failures(small_line())
    r = run_simulation(cfg, "FIFO", seed=0)
    assert r.kpis["failures"] == 0
    # bottleneck B: 2 machines / 25 min -> 0.08 units/min; small start-up effects allowed
    assert r.kpis["line_efficiency"] == pytest.approx(1.0, abs=0.01)


def test_units_are_conserved():
    cfg = small_line()
    f = Factory(cfg, FIFOPolicy(), seed=4)
    f.run()
    initial_wip = sum(round(s.buffer_after * cfg.initial_buffer_fill) for s in cfg.stations[:-1])
    started = sum(m.units_done for m in f.machines if m.station_index == 0)
    in_buffers = sum(b.level for b in f.buffers)
    in_process = sum(1 for m in f.machines if m.state != "starved" and m.station_index > 0) + \
        sum(1 for m in f.machines if m.station_index == 0)
    # every unit that entered the line is either finished, in a buffer, or on a machine
    assert started + initial_wip >= f.finished + in_buffers
    assert started + initial_wip <= f.finished + in_buffers + in_process


def test_state_times_add_up_to_horizon():
    cfg = small_line()
    r = run_simulation(cfg, "Kritiklik", seed=1)
    horizon_h = cfg.horizon_min / 60
    totals = r.machines[["working_h", "starved_h", "blocked_h", "waiting_repair_h", "in_repair_h"]].sum(axis=1)
    assert totals.to_numpy() == pytest.approx(horizon_h)


def test_same_seed_is_reproducible():
    cfg = small_line()
    a = run_simulation(cfg, "FIFO", seed=7).kpis
    b = run_simulation(cfg, "FIFO", seed=7).kpis
    assert a == b


def test_repairs_never_exceed_crew_size():
    cfg = small_line(technicians=2)
    r = run_simulation(cfg, "FIFO", seed=3)
    events = sorted([(t, 1) for t in r.repairs["start_h"]] + [(t, -1) for t in r.repairs["end_h"]],
                    key=lambda e: (e[0], e[1]))
    busy = peak = 0
    for _, delta in events:
        busy += delta
        peak = max(peak, busy)
    assert peak <= 2


def test_fifo_serves_in_arrival_order():
    r = run_simulation(small_line(), "FIFO", seed=5)
    assert r.repairs.sort_values("start_h")["requested_h"].is_monotonic_increasing


def test_criticality_prefers_station_that_stops_the_line():
    cfg = small_line()
    f = Factory(cfg, CriticalityPolicy(), seed=0)
    policy = CriticalityPolicy()
    a, b = f._by_station[0][0], f._by_station[1][0]
    # take both machines out of service, then compare their scores
    a.set_state("waiting_repair")
    b.set_state("waiting_repair")
    ra = f.crew.submit(a, 60)
    rb = f.crew.submit(b, 60)
    sa, sb = policy.explain(ra, f), policy.explain(rb, f)
    # A is a single machine: whole station down -> impact 1
    assert sa["impact"] == pytest.approx(1.0)
    # B still has a twin running at 0.04 units/min vs bottleneck 0.08 -> impact 0.5
    assert sb["impact"] == pytest.approx(0.5)
    assert policy.select([ra, rb], f) is rb  # higher cost (500 vs 100) outweighs lower impact


def test_paired_difference_direction():
    df = run_replications(small_line(), ["FIFO", "Kritiklik"], replications=3, workers=1)
    d = paired_difference(df, "downtime_cost", "Kritiklik", "FIFO", higher_is_better=False)
    assert d["n"] == 3
    assert 0.0 <= d["treatment_better_share"] <= 1.0
