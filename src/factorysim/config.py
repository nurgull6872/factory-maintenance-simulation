"""Factory configuration: loaded from YAML so the engine stays sector-agnostic."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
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
    repair_parts_cost: float = 0.0   # spare parts used by one failure repair
    position_m: float = 0.0          # location along the shop floor (technician walking distance)
    electrical_share: float = 0.0    # share of failures that need an electrical skill (rest: mechanical)

    @property
    def capacity_per_min(self) -> float:
        """Design capacity of the station in units per minute."""
        return self.machines / self.process_time_min


@dataclass(frozen=True)
class CriticalityConfig:
    """Tuning of the criticality score (see policies.CriticalityPolicy)."""

    impact_floor: float = 0.1   # line impact when parallel machines can absorb the loss
    urgency_floor: float = 0.5  # urgency when neighbouring buffers are comfortable


STRATEGIES = ("reactive", "preventive", "predictive")


@dataclass(frozen=True)
class MaintenanceConfig:
    """Planned-maintenance strategy. A planned maintenance (PM) renews the machine like a repair.

    reactive    no planned maintenance; machines are only repaired after failing.
    preventive  PM after `pm_interval_factor` x MTBF hours of operation, regardless of condition.
    predictive  a sensor estimates the remaining-life share; PM when the estimate drops below
                `health_threshold`. The estimate is off by a normal error with standard deviation
                `prediction_error` (share of the life), drawn once per life.
    """

    strategy: str = "reactive"
    pm_interval_factor: float = 0.6
    health_threshold: float = 0.25
    prediction_error: float = 0.10
    pm_duration_factor: float = 0.4   # PM duration as a share of the station's MTTR
    pm_parts_factor: float = 0.5      # PM parts cost as a share of the station's repair parts cost
    # per-station overrides of `strategy`, e.g. (("blowroom", "predictive"),)
    station_strategies: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if isinstance(self.station_strategies, dict):
            object.__setattr__(self, "station_strategies", tuple(self.station_strategies.items()))
        for _, strat in ((None, self.strategy), *self.station_strategies):
            if strat not in STRATEGIES:
                raise ValueError(f"maintenance strategy must be one of {STRATEGIES}, got {strat!r}")
        if self.pm_parts_factor < 0:
            raise ValueError("pm_parts_factor must be >= 0")
        if self.pm_interval_factor <= 0 or self.pm_duration_factor <= 0:
            raise ValueError("pm_interval_factor and pm_duration_factor must be > 0")
        if not 0 < self.health_threshold < 1:
            raise ValueError("health_threshold must be between 0 and 1")
        if self.prediction_error < 0:
            raise ValueError("prediction_error must be >= 0")

    def strategy_for(self, station_id: str) -> str:
        return dict(self.station_strategies).get(station_id, self.strategy)


@dataclass(frozen=True)
class CostConfig:
    """Sensor economics for predictive maintenance (per monitored machine)."""

    sensor_capex_per_machine: float = 0.0        # one-off hardware + installation
    sensor_opex_per_machine_month: float = 0.0   # subscription, connectivity, batteries


SKILLS = ("mech", "elec", "both")
SKILL_LABELS = {"mech": "M", "elec": "E", "both": "M+E"}


@dataclass(frozen=True)
class ShiftConfig:
    """A shift window, repeated every day, and the skills of the technicians on it."""

    name: str
    start_hour: float                     # hours after simulation start (0 = 00:00), modulo 24
    technicians: tuple[str, ...]          # one skill entry per technician: mech | elec | both
    hours: float = 8.0

    def __post_init__(self):
        object.__setattr__(self, "technicians", tuple(self.technicians))
        bad = [t for t in self.technicians if t not in SKILLS]
        if bad:
            raise ValueError(f"shift {self.name}: unknown skills {bad}; use {SKILLS}")
        if not 0 < self.hours <= 24:
            raise ValueError(f"shift {self.name}: hours must be in (0, 24]")


@dataclass(frozen=True)
class CrewConfig:
    """Realistic maintenance crew: shifts, skills and walking time.

    When `enabled` is false the crew is idealised: `FactoryConfig.technicians`
    generalists on duty around the clock who reach any machine instantly.
    """

    enabled: bool = False
    shifts: tuple[ShiftConfig, ...] = ()
    walk_speed_m_per_min: float = 60.0
    workshop_position_m: float = 0.0      # where technicians start each shift
    overtime_premium: float = 0.5         # extra pay share for overtime hours

    def __post_init__(self):
        shifts = tuple(s if isinstance(s, ShiftConfig) else ShiftConfig(**s) for s in self.shifts)
        object.__setattr__(self, "shifts", shifts)
        if self.enabled and not any(s.technicians for s in shifts):
            raise ValueError("crew.enabled needs at least one shift with technicians")
        if self.walk_speed_m_per_min <= 0:
            raise ValueError("walk_speed_m_per_min must be > 0")

    @property
    def headcount(self) -> int:
        return sum(len(s.technicians) for s in self.shifts)

    def with_skills(self, shift_name: str, index: int, skill: str) -> "CrewConfig":
        """Copy with one technician's skill changed (e.g. cross-training)."""
        shifts = []
        for s in self.shifts:
            techs = list(s.technicians)
            if s.name == shift_name:
                techs[index] = skill
            shifts.append(replace(s, technicians=tuple(techs)))
        return replace(self, shifts=tuple(shifts))

    def with_extra(self, shift_name: str, skill: str) -> "CrewConfig":
        """Copy with one more technician on a shift (e.g. a new hire)."""
        return replace(self, shifts=tuple(
            replace(s, technicians=s.technicians + (skill,)) if s.name == shift_name else s for s in self.shifts))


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
    maintenance: MaintenanceConfig = field(default_factory=MaintenanceConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    crew: CrewConfig = field(default_factory=CrewConfig)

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

    @property
    def sensor_machines(self) -> int:
        """Machines that need a sensor: those at stations running predictive maintenance."""
        return sum(s.machines for s in self.stations if self.maintenance.strategy_for(s.id) == "predictive")

    def with_overrides(self, **changes: Any) -> "FactoryConfig":
        """Return a copy with top-level fields replaced (e.g. technicians=3)."""
        return replace(self, **changes)

    def with_crew(self, crew: CrewConfig | None = None, **changes: Any) -> "FactoryConfig":
        """Return a copy with a new crew, or crew fields replaced (e.g. enabled=True)."""
        return replace(self, crew=replace(crew or self.crew, **changes))

    def with_maintenance(self, **changes: Any) -> "FactoryConfig":
        """Return a copy with maintenance fields replaced (e.g. strategy="predictive")."""
        return replace(self, maintenance=replace(self.maintenance, **changes))


def _station_from_dict(d: dict[str, Any]) -> StationConfig:
    station = StationConfig(**d)
    if station.machines < 1:
        raise ValueError(f"station {station.id}: machines must be >= 1")
    for attr in ("process_time_min", "mtbf_hours", "mttr_hours", "weibull_shape"):
        if getattr(station, attr) <= 0:
            raise ValueError(f"station {station.id}: {attr} must be > 0")
    if not 0 <= station.electrical_share <= 1:
        raise ValueError(f"station {station.id}: electrical_share must be between 0 and 1")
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
    maint = MaintenanceConfig(**d.pop("maintenance", {}))
    unknown = {sid for sid, _ in maint.station_strategies} - {s.id for s in stations}
    if unknown:
        raise ValueError(f"station_strategies refers to unknown stations: {sorted(unknown)}")
    costs = CostConfig(**d.pop("costs", {}))
    crew = CrewConfig(**d.pop("crew", {}))
    return FactoryConfig(stations=stations, criticality=crit, maintenance=maint, costs=costs, crew=crew, **d)


def load_config(path: str | Path) -> FactoryConfig:
    with open(path, encoding="utf-8") as f:
        return config_from_dict(yaml.safe_load(f))
