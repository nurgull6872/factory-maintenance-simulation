"""Failure-model calibration from maintenance records (survival analysis).

A component's life runs from one replacement to the next. If the life ends in a
failure it is an *event*; if the component was replaced preventively, or the
observation window closed first, the life is *right-censored*: we only know it
lasted at least that long. Treating censored lives as failures (or dropping
them) biases the fitted life short, so the Weibull fit below maximizes the
censored likelihood.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

AZURE_PDM_FILES = ("PdM_failures.csv", "PdM_maint.csv", "PdM_machines.csv")


# ---- Weibull fit with right censoring ------------------------------------------------
@dataclass(frozen=True)
class WeibullFit:
    shape: float      # beta
    scale: float      # eta, same unit as the input durations
    n: int            # number of lives
    n_events: int     # lives that ended in failure
    loglik: float

    @property
    def mean(self) -> float:
        return self.scale * math.gamma(1.0 + 1.0 / self.shape)

    @property
    def censored_share(self) -> float:
        return 1.0 - self.n_events / self.n


def _shape_score(beta: float, t: np.ndarray, ln_t: np.ndarray, mean_ln_t_events: float) -> float:
    """Derivative of the profile log-likelihood in beta (up to a positive factor); increasing in beta."""
    tb = t ** beta
    return float((tb * ln_t).sum() / tb.sum() - 1.0 / beta - mean_ln_t_events)


def fit_weibull_censored(durations, events, lo: float = 0.05, hi: float = 20.0, tol: float = 1e-10) -> WeibullFit:
    """Maximum-likelihood Weibull fit for right-censored data.

    For a fixed shape beta the MLE of the scale has a closed form,
    eta^beta = sum(t_i^beta) / r with r failures, so the problem reduces to a
    one-dimensional root search on the profile score, solved by bisection.
    """
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=bool)
    if t.shape != e.shape or t.ndim != 1:
        raise ValueError("durations and events must be 1-D arrays of equal length")
    if (t <= 0).any():
        raise ValueError("durations must be positive")
    r = int(e.sum())
    if r < 2:
        raise ValueError("need at least two failures to fit a Weibull")

    unit = t.max()               # rescale for numerical stability; beta is scale-invariant
    ts = t / unit
    ln_t = np.log(ts)
    m = float(ln_t[e].mean())

    a, b = lo, hi
    if _shape_score(a, ts, ln_t, m) > 0 or _shape_score(b, ts, ln_t, m) < 0:
        raise ValueError("shape outside the search bracket")
    while b - a > tol:
        mid = 0.5 * (a + b)
        if _shape_score(mid, ts, ln_t, m) < 0:
            a = mid
        else:
            b = mid
    beta = 0.5 * (a + b)
    eta_s = (float((ts ** beta).sum()) / r) ** (1.0 / beta)

    z = ts / eta_s
    loglik = float(r * math.log(beta / eta_s) + (beta - 1.0) * np.log(z[e]).sum() - (z ** beta).sum())
    loglik -= r * math.log(unit)  # density back in original units
    return WeibullFit(shape=beta, scale=eta_s * unit, n=len(t), n_events=r, loglik=loglik)


def bootstrap_weibull(durations, events, n_boot: int = 500, seed: int = 0, level: float = 0.95) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap confidence intervals for shape and mean life."""
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=bool)
    rng = np.random.default_rng(seed)
    shapes, means = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        if e[idx].sum() < 2:
            continue
        f = fit_weibull_censored(t[idx], e[idx])
        shapes.append(f.shape)
        means.append(f.mean)
    q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    return {"shape": tuple(np.percentile(shapes, q)), "mean": tuple(np.percentile(means, q))}


def weibull_survival(t, shape: float, scale: float) -> np.ndarray:
    return np.exp(-((np.asarray(t, dtype=float) / scale) ** shape))


def kaplan_meier(durations, events) -> pd.DataFrame:
    """Non-parametric survival curve S(t) for right-censored data."""
    df = pd.DataFrame({"t": np.asarray(durations, float), "e": np.asarray(events, bool)})
    grouped = df.groupby("t")["e"].agg(["sum", "count"]).sort_index()
    at_risk = len(df) - grouped["count"].cumsum().shift(fill_value=0)
    survival = (1.0 - grouped["sum"] / at_risk).cumprod()
    out = pd.DataFrame({"time": grouped.index, "at_risk": at_risk.values,
                        "events": grouped["sum"].values, "survival": survival.values})
    return pd.concat([pd.DataFrame({"time": [0.0], "at_risk": [len(df)], "events": [0], "survival": [1.0]}), out],
                     ignore_index=True)


# ---- Azure PdM: build component lives ---------------------------------------------------
def load_azure_pdm(directory: str | Path) -> dict[str, pd.DataFrame]:
    directory = Path(directory)
    missing = [f for f in AZURE_PDM_FILES if not (directory / f).exists()]
    if missing:
        raise FileNotFoundError(f"missing {missing} in {directory}; run scripts/download_azure_pdm.py")
    failures = pd.read_csv(directory / "PdM_failures.csv", parse_dates=["datetime"])
    maint = pd.read_csv(directory / "PdM_maint.csv", parse_dates=["datetime"])
    machines = pd.read_csv(directory / "PdM_machines.csv")
    return {"failures": failures.rename(columns={"failure": "comp"}), "maint": maint, "machines": machines}


def component_lifetimes(
    failures: pd.DataFrame, maint: pd.DataFrame, start: str | pd.Timestamp, end: str | pd.Timestamp
) -> pd.DataFrame:
    """One row per component life: start, end, duration (days) and whether it ended in failure.

    Lives start at a replacement (maintenance record or failure). Only lives that
    start inside the failure-observation window [start, end) are kept: before
    `start` failures are not recorded, so a failure would masquerade as a planned
    replacement, and lives already running at `start` would over-represent long
    lives (left truncation). The last life of each component is censored at `end`.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    f = failures[["datetime", "machineID", "comp"]].assign(failure=True)
    m = maint[["datetime", "machineID", "comp"]].assign(failure=False)
    ev = (
        pd.concat([f, m])
        .groupby(["machineID", "comp", "datetime"], as_index=False)["failure"].max()  # failure + replacement = one event
        .sort_values(["machineID", "comp", "datetime"])
    )
    rows = []
    for (mid, comp), g in ev.groupby(["machineID", "comp"], sort=False):
        times = list(g["datetime"])
        fails = list(g["failure"])
        for k in range(len(times)):
            born = times[k]
            if born < start or born >= end:
                continue
            if k + 1 < len(times) and times[k + 1] <= end:
                stop, failed = times[k + 1], fails[k + 1]
            else:
                stop, failed = end, False
            if stop > born:
                rows.append((mid, comp, born, stop, failed))
    lives = pd.DataFrame(rows, columns=["machineID", "comp", "start", "end", "failure"])
    lives["duration_days"] = (lives["end"] - lives["start"]).dt.total_seconds() / 86400.0
    return lives
