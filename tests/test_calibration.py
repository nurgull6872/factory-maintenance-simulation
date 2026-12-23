import numpy as np
import pandas as pd
import pytest

from factorysim.calibration import (
    component_lifetimes,
    fit_weibull_censored,
    kaplan_meier,
    weibull_survival,
)


def censored_weibull_sample(n, shape, scale, censor_scale, seed):
    rng = np.random.default_rng(seed)
    life = scale * rng.weibull(shape, n)
    censor = censor_scale * rng.weibull(1.0, n)
    return np.minimum(life, censor), life <= censor


@pytest.mark.parametrize("shape", [0.8, 1.5, 2.5])
def test_fit_recovers_parameters_under_heavy_censoring(shape):
    t, e = censored_weibull_sample(20_000, shape, 100.0, 80.0, seed=1)
    assert 0.3 < e.mean() < 0.8  # substantial censoring
    f = fit_weibull_censored(t, e)
    assert f.shape == pytest.approx(shape, rel=0.03)
    assert f.scale == pytest.approx(100.0, rel=0.03)


def test_fit_is_scale_invariant():
    t, e = censored_weibull_sample(2_000, 2.0, 50.0, 60.0, seed=2)
    a = fit_weibull_censored(t, e)
    b = fit_weibull_censored(t * 24, e)  # days -> hours
    assert b.shape == pytest.approx(a.shape, rel=1e-6)
    assert b.scale == pytest.approx(a.scale * 24, rel=1e-6)


def test_ignoring_censoring_biases_life_short():
    t, e = censored_weibull_sample(10_000, 2.0, 100.0, 60.0, seed=3)
    proper = fit_weibull_censored(t, e)
    naive = fit_weibull_censored(t[e], e[e])
    assert naive.mean < 0.8 * proper.mean


def test_fit_rejects_bad_input():
    with pytest.raises(ValueError):
        fit_weibull_censored([1.0, 2.0], [True, False])  # one failure only
    with pytest.raises(ValueError):
        fit_weibull_censored([0.0, 2.0, 3.0], [True, True, True])


def test_kaplan_meier_without_censoring_is_empirical_survival():
    km = kaplan_meier([1, 2, 2, 4], [True, True, True, True])
    assert km["survival"].tolist() == pytest.approx([1.0, 0.75, 0.25, 0.0])


def test_kaplan_meier_tracks_weibull():
    t, e = censored_weibull_sample(20_000, 2.0, 100.0, 120.0, seed=4)
    km = kaplan_meier(t, e)
    for q in (50, 100, 150):
        s_km = km.loc[km["time"] <= q, "survival"].iloc[-1]
        assert s_km == pytest.approx(weibull_survival(q, 2.0, 100.0), abs=0.02)


def test_component_lifetimes_window_and_censoring():
    ts = pd.Timestamp
    maint = pd.DataFrame({
        "datetime": [ts("2014-12-01"), ts("2015-02-01"), ts("2015-03-01"), ts("2015-06-01")],
        "machineID": [1, 1, 1, 1],
        "comp": ["c1"] * 4,
    })
    failures = pd.DataFrame({"datetime": [ts("2015-03-01")], "machineID": [1], "comp": ["c1"]})
    lives = component_lifetimes(failures, maint, "2015-01-01", "2016-01-01")
    # 2014-12-01 life starts before the window -> dropped
    assert lives["start"].tolist() == [ts("2015-02-01"), ts("2015-03-01"), ts("2015-06-01")]
    assert lives["failure"].tolist() == [True, False, False]  # failure, planned, censored at end
    assert lives["duration_days"].iloc[0] == pytest.approx(28.0)
    assert lives["end"].iloc[-1] == ts("2016-01-01")
