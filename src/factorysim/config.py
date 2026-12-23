"""Factory configuration: loaded from YAML so the engine stays sector-agnostic."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class StationConfig:
    """A production stage made of identical parallel machines."""

    id: str
    name: str
    machines: int
    process_time_min: float          # minutes per unit on one machine
    mtbf_hours: float                # mean operating time between failures
    mttr_hours: float                # mean time to repair
    downtime_cost_per_hour: float    # cost of one machine being down while it constrains the line
    weibull_shape: float = 1.5       # >1 means wear-out (hazard grows with age)
    repair_cv: float = 0.5           # coefficient of variation of repair time (lognormal)
    process_cv: float = 0.0          # variability of processing time (0 = deterministic)
    buffer_after: int | None = None  # capacity of the buffer feeding the next station

    @property
    def capacity_per_min(self) -> float:
        """Design capacity of the station in units per minute."""
        return self.machines / self.process_time_min


@dataclass(frozen=True)
class CriticalityConfig:
    """Tuning of the criticality score (see policies.CriticalityPolicy)."""

    impact_floor: float = 0.1   # line impact when parallel machines can absorb the loss
    urgency_floor: float = 0.5  # urgency when neighbouring buffers are comfortable


@dataclass(frozen=True)
class FactoryConfig:
    name: str
    stations: tuple[StationConfig, ...]
    technicians: int = 2
    technician_hourly_cost: float = 0.0
    horizon_days: float = 30.0
    initial_buffer_fill: float = 0.5
    unit_name: str = "unit"
    currency: str = "TRY"
    description: str = ""
    criticality: CriticalityConfig = field(default_factory=CriticalityConfig)

    @property
    def horizon_min(self) -> float:
        return self.horizon_days * 24 * 60

    @property
    def bottleneck_capacity_per_min(self) -> float:
        return min(s.capacity_per_min for s in self.stations)

    @property
    def bottleneck_station(self) -> StationConfig:
        return min(self.stations, key=lambda s: s.capacity_per_min)

    @property
    def total_machines(self) -> int:
        return sum(s.machines for s in self.stations)

    def with_overrides(self, **changes: Any) -> "FactoryConfig":
        """Return a copy with top-level fields replaced (e.g. technicians=3)."""
        from dataclasses import replace

        return replace(self, **changes)


def _station_from_dict(d: dict[str, Any]) -> StationConfig:
    station = StationConfig(**d)
    if station.machines < 1:
        raise ValueError(f"station {station.id}: machines must be >= 1")
    for attr in ("process_time_min", "mtbf_hours", "mttr_hours", "weibull_shape"):
        if getattr(station, attr) <= 0:
            raise ValueError(f"station {station.id}: {attr} must be > 0")
    return station


def config_from_dict(d: dict[str, Any]) -> FactoryConfig:
    d = dict(d)
    stations = tuple(_station_from_dict(s) for s in d.pop("stations"))
    if not stations:
        raise ValueError("at least one station is required")
    ids = [s.id for s in stations]
    if len(set(ids)) != len(ids):
        raise ValueError("station ids must be unique")
    for s in stations[:-1]:
        if s.buffer_after is None or s.buffer_after < 1:
            raise ValueError(f"station {s.id}: buffer_after must be >= 1 (only the last station may omit it)")
    crit = CriticalityConfig(**d.pop("criticality", {}))
    return FactoryConfig(stations=stations, criticality=crit, **d)


def load_config(path: str | Path) -> FactoryConfig:
    with open(path, encoding="utf-8") as f:
        return config_from_dict(yaml.safe_load(f))
