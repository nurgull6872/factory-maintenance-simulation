import pandas as pd
import pytest

from factorysim import config_from_dict, load_config, run_simulation
from factorysim.economics import replacement_table


def line(fleet_enabled=True, units_a=None):
    return config_from_dict({
        "name": "fleet-test",
        "horizon_days": 15,
        "technicians": 1,
        "unit_margin": 100,
        "fleet": {
            "enabled": fleet_enabled,
            "aging": {"mtbf_loss_per_year": 0.02, "mttr_gain_per_year": 0.01, "parts_gain_per_year": 0.0},
            "models": {"old": {"name": "Old"},
                       "new": {"name": "New", "mtbf_factor": 1.5, "mttr_factor": 0.8, "speed_factor": 1.25,
                               "price": 1000}},
        },
        "stations": [
            {"id": "a", "name": "A", "machines": 2, "process_time_min": 20, "mtbf_hours": 20, "mttr_hours": 2,
             "weibull_shape": 2.0, "downtime_cost_per_hour": 100, "buffer_after": 8, "repair_parts_cost": 50,
             "replace_with": "new",
             "units": units_a or [{"model": "old", "age": 20}, {"model": "new", "age": 0}]},
            {"id": "b", "name": "B", "machines": 1, "process_time_min": 9, "mtbf_hours": 20, "mttr_hours": 2,
             "weibull_shape": 2.0, "downtime_cost_per_hour": 300},
        ],
    })


def test_machine_params_apply_model_and_age():
    cfg = line()
    a = cfg.stations[0]
    old, new = cfg.machine_params(a, 0), cfg.machine_params(a, 1)
    assert old.mtbf_hours == pytest.approx(20 * 0.98 ** 20)
    assert old.mttr_hours == pytest.approx(2 * 1.01 ** 20)
    assert new.mtbf_hours == pytest.approx(30) and new.process_time_min == pytest.approx(16)
    assert cfg.station_capacity(a) == pytest.approx(1 / 20 + 1 / 16)


def test_disabled_fleet_uses_station_parameters():
    on, off = line(), line(fleet_enabled=False)
    assert off.machine_params(off.stations[0], 0).mtbf_hours == 20
    plain = config_from_dict({**_strip_fleet(off)})
    r_off = run_simulation(off, "Kritiklik", seed=4).kpis
    r_plain = run_simulation(plain, "Kritiklik", seed=4).kpis
    assert r_off["throughput"] == r_plain["throughput"]
    assert r_off["total_cost"] == pytest.approx(r_plain["total_cost"])
    assert run_simulation(on, "Kritiklik", seed=4).kpis["throughput"] != r_off["throughput"]


def _strip_fleet(cfg):
    return {"name": cfg.name, "horizon_days": cfg.horizon_days, "technicians": cfg.technicians,
            "stations": [{k: getattr(s, k) for k in ("id", "name", "machines", "process_time_min", "mtbf_hours",
                                                       "mttr_hours", "weibull_shape", "downtime_cost_per_hour",
                                                       "buffer_after", "repair_parts_cost")} for s in cfg.stations]}


def test_replacing_an_old_machine_reduces_its_failures():
    cfg = line()
    new = cfg.with_unit("a", 0, "new", 0.0)
    f_old = sum(run_simulation(cfg, "FIFO", seed=s).machines.set_index("machine").loc["a-1", "failures"]
                for s in range(5))
    f_new = sum(run_simulation(new, "FIFO", seed=s).machines.set_index("machine").loc["a-1", "failures"]
                for s in range(5))
    assert f_new < f_old


def test_fleet_validation():
    with pytest.raises(ValueError, match="exactly 2 machines"):
        line(units_a=[{"model": "old", "age": 1}])
    with pytest.raises(ValueError, match="unknown machine model"):
        line(units_a=[{"model": "old", "age": 1}, {"model": "nope", "age": 1}])


def test_replacement_table_payback():
    rows = []
    for stage, variant, rank, cost, out, price in [("baseline", "baseline", 0, 1000, 100, 0),
                                                   ("single", "replace a-1", 1, 900, 101, 1200)]:
        for rep in range(2):
            rows.append(dict(stage=stage, variant=variant, rank=rank, station_id="a", machine="a-1", model="old",
                             age=20, price=price, replication=rep, throughput=out, total_cost=cost))
    t = replacement_table(pd.DataFrame(rows), unit_margin=100)
    r = t.iloc[0]
    assert r["benefit_month"] == pytest.approx(100 + 1 * 100)
    assert r["payback_months"] == pytest.approx(6)


def test_shipped_scenarios_load():
    for name in ("textile", "beverage"):
        cfg = load_config(f"configs/{name}.yaml").with_fleet(enabled=True).with_crew(enabled=True)
        assert cfg.bottleneck_station is not None
