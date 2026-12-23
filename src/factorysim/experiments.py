"""Monte Carlo experiments: replications, paired policy comparison, what-if sweeps.

Every policy is run with the same seeds (common random numbers), so the
difference between two policies on replication k is driven by the policy and
not by luck. That lets us use a paired comparison with a much tighter
confidence interval than comparing two independent samples.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import FactoryConfig
from .simulation import run_simulation

# Two-sided 95% Student-t critical values for small samples; normal beyond.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042}


def t_critical(df: int) -> float:
    if df <= 0:
        return math.nan
    candidates = [k for k in _T95 if k <= df]
    return _T95[max(candidates)] if df <= 30 else 1.96


def _run_one(args: tuple) -> dict:
    cfg, policy, seed, *tag = args
    r = run_simulation(cfg, policy, seed)
    row = {"policy": policy, "replication": seed, "technicians": cfg.technicians, **r.kpis}
    if tag:
        row["variant"] = tag[0]
    # mean wait for a technician per station, so the trade-off is visible per station
    waits = r.repairs.groupby("station_id")["wait_h"].mean() if len(r.repairs) else {}
    for s in cfg.stations:
        row[f"wait_h__{s.id}"] = float(waits.get(s.id, float("nan")))
    return row


def run_replications(
    config: FactoryConfig,
    policies: Iterable[str],
    replications: int,
    base_seed: int = 0,
    workers: int | None = None,
    progress: Callable[[float], None] | None = None,
) -> pd.DataFrame:
    """One row per (policy, replication) with all KPIs."""
    jobs = [(config, p, base_seed + k) for k in range(replications) for p in policies]
    return _execute(jobs, workers, progress)


def sweep_technicians(
    config: FactoryConfig,
    policies: Iterable[str],
    technician_counts: Iterable[int],
    replications: int,
    base_seed: int = 0,
    workers: int | None = None,
    progress: Callable[[float], None] | None = None,
) -> pd.DataFrame:
    policies = list(policies)
    jobs = [
        (config.with_overrides(technicians=n), p, base_seed + k)
        for n in technician_counts
        for k in range(replications)
        for p in policies
    ]
    return _execute(jobs, workers, progress)


def run_variants(
    variants: dict[str, FactoryConfig],
    policies: Iterable[str],
    replications: int,
    base_seed: int = 0,
    workers: int | None = None,
    progress: Callable[[float], None] | None = None,
) -> pd.DataFrame:
    """Run several configurations (e.g. maintenance strategies) on the same seeds.

    One row per (variant, policy, replication); `variant` holds the dict key.
    """
    policies = list(policies)
    jobs = [(cfg, p, base_seed + k, name) for name, cfg in variants.items()
            for k in range(replications) for p in policies]
    return _execute(jobs, workers, progress)


def _execute(jobs, workers, progress) -> pd.DataFrame:
    rows = []
    if workers == 1:
        for i, job in enumerate(jobs):
            rows.append(_run_one(job))
            if progress:
                progress((i + 1) / len(jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(_run_one, jobs)):
                rows.append(row)
                if progress:
                    progress((i + 1) / len(jobs))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, metrics: Iterable[str], by: str | list[str] = "policy") -> pd.DataFrame:
    """Mean and 95% CI half-width of each metric per group."""
    keys = [by] if isinstance(by, str) else list(by)
    out = []
    for key, g in df.groupby(keys):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        n = len(g)
        for m in metrics:
            mean = g[m].mean()
            half = t_critical(n - 1) * g[m].std(ddof=1) / math.sqrt(n) if n > 1 else math.nan
            row[f"{m}_mean"] = mean
            row[f"{m}_ci95"] = half
        out.append(row)
    return pd.DataFrame(out)


def paired_difference(
    df: pd.DataFrame, metric: str, treatment: str, baseline: str, higher_is_better: bool = True,
    col: str = "policy",
) -> dict[str, float]:
    """Paired treatment-minus-baseline difference over common-seed replications.

    `treatment_better_share` is the share of replications where the treatment
    beat the baseline, honouring the metric's direction.
    """
    wide = df.pivot_table(index="replication", columns=col, values=metric)
    diff = (wide[treatment] - wide[baseline]).dropna()
    n = len(diff)
    mean = float(diff.mean())
    half = t_critical(n - 1) * float(diff.std(ddof=1)) / math.sqrt(n) if n > 1 else math.nan
    base_mean = float(wide[baseline].mean())
    return {
        "metric": metric,
        "baseline_mean": base_mean,
        "treatment_mean": float(wide[treatment].mean()),
        "diff_mean": mean,
        "diff_ci_low": mean - half,
        "diff_ci_high": mean + half,
        "diff_pct": 100.0 * mean / base_mean if base_mean else math.nan,
        "treatment_better_share": float(np.mean(diff > 0 if higher_is_better else diff < 0)),
        "n": n,
    }
