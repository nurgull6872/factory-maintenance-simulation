"""Parameter conversions for the failure and repair distributions."""

from __future__ import annotations

import math

import numpy as np


def weibull_scale_from_mean(mean: float, shape: float) -> float:
    """Weibull scale (eta) that gives the requested mean for a given shape (beta)."""
    return mean / math.gamma(1.0 + 1.0 / shape)


def sample_weibull(rng: np.random.Generator, mean: float, shape: float) -> float:
    return weibull_scale_from_mean(mean, shape) * rng.weibull(shape)


def lognormal_params(mean: float, cv: float) -> tuple[float, float]:
    """(mu, sigma) of a lognormal with the given mean and coefficient of variation."""
    sigma2 = math.log(1.0 + cv * cv)
    return math.log(mean) - sigma2 / 2.0, math.sqrt(sigma2)


def sample_lognormal(rng: np.random.Generator, mean: float, cv: float) -> float:
    if cv <= 0:
        return mean
    mu, sigma = lognormal_params(mean, cv)
    return float(rng.lognormal(mu, sigma))


def weibull_reliability(age: float, mean: float, shape: float) -> float:
    """Probability of surviving past `age` operating hours since the last repair."""
    eta = weibull_scale_from_mean(mean, shape)
    return math.exp(-((age / eta) ** shape))
