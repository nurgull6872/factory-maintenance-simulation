"""Factory configuration: loaded from YAML so the engine stays sector-agnostic."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class UnitConfig:
    """One physical machine of a station: its model (None = the station's base machine) and age."""

    model: str | None = None
    age: float = 0.0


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
    units: tuple[UnitConfig, ...] = ()   # per-machine model and age (used when fleet.enabled)
    replace_with: str | None = None      # machine model bought when a machine of this station is replaced

    def __post_init__(self):
        object.__setattr__(self, "units", tuple(u if isinstance(u, UnitConfig) else UnitConfig(**u)
                                                for u in self.units))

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


@dataclass(frozen=True)
class MachineModel:
    """A machine model, relative to the station's base parameters."""

    name: str
    mtbf_factor: float = 1.0      # x station MTBF
    mttr_factor: float = 1.0      # x station MTTR
    speed_factor: float = 1.0     # x station speed (process time is divided by it)
    parts_factor: float = 1.0     # x station repair parts cost
    price: float = 0.0            # purchase + installation of a new machine


@dataclass(frozen=True)
class AgingConfig:
    """How age worsens a machine (compounded per year)."""

    mtbf_loss_per_year: float = 0.0
    mttr_gain_per_year: float = 0.0
    parts_gain_per_year: float = 0.0


@dataclass(frozen=True)
class MachineParams:
    model: str | None
    age: float
    mtbf_hours: float
    mttr_hours: float
    process_time_min: float
    repair_parts_cost: float


@dataclass(frozen=True)
class FleetConfig:
    """Machine heterogeneity. Disabled: every machine is the station's base machine, age 0."""

    enabled: bool = False
    models: tuple[tuple[str, MachineModel], ...] = ()
    aging: AgingConfig = field(default_factory=AgingConfig)

    def __post_init__(self):
        models = self.models.items() if isinstance(self.models, dict) else self.models
        object.__setattr__(self, "models", tuple(
            (k, m if isinstance(m, MachineModel) else MachineModel(**m)) for k, m in models))
        if not isinstance(self.aging, AgingConfig):
            object.__setattr__(self, "aging", AgingConfig(**self.aging))

    def model(self, key: str) -> MachineModel:
        return dict(self.models)[key]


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
    unit_margin: float = 0.0          # contribution margin per finished unit (values extra output)
    currency: str = "TRY"
    description: str = ""
    criticality: CriticalityConfig = field(default_factory=CriticalityConfig)
    maintenance: MaintenanceConfig = field(default_factory=MaintenanceConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    crew: CrewConfig = field(default_factory=CrewConfig)
    fleet: FleetConfig = field(default_factory=FleetConfig)

    # ---- machine heterogeneity --------------------------------------------
    def machine_params(self, station: StationConfig, k: int) -> MachineParams:
        """Effective parameters of machine k of a station (model and age applied when the fleet is on)."""
        if not self.fleet.enabled or not station.units:
            return MachineParams(None, 0.0, station.mtbf_hours, station.mttr_hours, station.process_time_min,
                                 station.repair_parts_cost)
        unit = station.units[k]
        m = self.fleet.model(unit.model) if unit.model else MachineModel("base")
        a, g = unit.age, self.fleet.aging
        return MachineParams(
            unit.model, a,
            station.mtbf_hours * m.mtbf_factor * (1 - g.mtbf_loss_per_year) ** a,
            station.mttr_hours * m.mttr_factor * (1 + g.mttr_gain_per_year) ** a,
            station.process_time_min / m.speed_factor,
            station.repair_parts_cost * m.parts_factor * (1 + g.parts_gain_per_year) ** a,
        )

    def station_capacity(self, station: StationConfig) -> float:
        """Units per minute with every machine running."""
        if not self.fleet.enabled or not station.units:
            return station.capacity_per_min
        return sum(1.0 / self.machine_params(station, k).process_time_min for k in range(station.machines))

    def with_unit(self, station_id: str, k: int, model: str | None, age: float = 0.0) -> "FactoryConfig":
        """Copy with machine k of a station replaced (e.g. by a new machine of `model`)."""
        stations = []
        for st in self.stations:
            if st.id == station_id:
                units = list(st.units)
                units[k] = UnitConfig(model, age)
                st = replace(st, units=tuple(units))
            stations.append(st)
        return replace(self, stations=tuple(stations))

    def with_fleet(self, **changes: Any) -> "FactoryConfig":
        return replace(self, fleet=replace(self.fleet, **changes))

    @property
    def horizon_min(self) -> float:
        return self.horizon_days * 24 * 60

    @property
    def bottleneck_capacity_per_min(self) -> float:
        return min(self.station_capacity(s) for s in self.stations)

    @property
    def bottleneck_station(self) -> StationConfig:
        return min(self.stations, key=self.station_capacity)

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
    if station.units and len(station.units) != station.machines:
        raise ValueError(f"station {station.id}: units must list exactly {station.machines} machines")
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
    fleet = FleetConfig(**d.pop("fleet", {}))
    known = dict(fleet.models)
    for st in stations:
        for key in [u.model for u in st.units if u.model] + ([st.replace_with] if st.replace_with else []):
            if key not in known:
                raise ValueError(f"station {st.id}: unknown machine model {key!r}")
    return FactoryConfig(stations=stations, criticality=crit, maintenance=maint, costs=costs, crew=crew,
                         fleet=fleet, **d)


def load_config(path: str | Path) -> FactoryConfig:
    with open(path, encoding="utf-8") as f:
        return config_from_dict(yaml.safe_load(f))
