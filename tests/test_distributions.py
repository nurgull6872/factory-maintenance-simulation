import math

import numpy as np
import pytest

from factorysim.distributions import (
    lognormal_params,
    sample_lognormal,
    sample_weibull,
    weibull_reliability,
    weibull_scale_from_mean,
)


@pytest.mark.parametrize("shape", [1.0, 1.5, 2.5])
def test_weibull_sample_mean_matches_target(shape):
    rng = np.random.default_rng(1)
    samples = [sample_weibull(rng, 100.0, shape) for _ in range(40_000)]
    assert np.mean(samples) == pytest.approx(100.0, rel=0.02)


def test_weibull_shape_one_is_exponential():
    assert weibull_scale_from_mean(50.0, 1.0) == pytest.approx(50.0)
    assert weibull_reliability(50.0, 50.0, 1.0) == pytest.approx(math.exp(-1))


def test_lognormal_mean_and_cv():
    rng = np.random.default_rng(2)
    s = np.array([sample_lognormal(rng, 2.0, 0.5) for _ in range(60_000)])
    assert s.mean() == pytest.approx(2.0, rel=0.02)
    assert s.std() / s.mean() == pytest.approx(0.5, rel=0.05)


def test_lognormal_zero_cv_is_deterministic():
    rng = np.random.default_rng(3)
    assert sample_lognormal(rng, 7.0, 0.0) == 7.0
    mu, sigma = lognormal_params(7.0, 0.0)
    assert sigma == 0.0 and math.exp(mu) == pytest.approx(7.0)
