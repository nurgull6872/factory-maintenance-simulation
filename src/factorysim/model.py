"""SimPy model of a serial production line with parallel machines and a maintenance crew.

Layout
    [raw material] -> S0 -> B0 -> S1 -> B1 -> ... -> S(n-1) -> [finished goods]

Each station S(i) has `machines` identical machines that pull one unit from the
input buffer, process it, and push it to the output buffer. Machines fail after
a Weibull-distributed amount of *operating* time (they do not age while starved
or blocked). A failed machine joins the repair queue; free technicians pick the
next job using the dispatching policy.

The crew is idealised by default (generalists on duty around the clock who reach
any machine instantly). With `crew.enabled`, technicians work daily shifts, only
take failures their skill covers (mechanical / electrical), and walk to the
machine. A job still running at the end of a shift is finished as overtime.

Planned maintenance (PM), when the strategy asks for it, is requested while the
machine keeps running. Technicians do PM only when no repair is waiting. When a
technician starts a PM the machine is interrupted, stops for the PM, and comes
back as good as new, finishing the unit it was working on.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import simpy

from .config import SKILL_LABELS, FactoryConfig, StationConfig
from .distributions import sample_lognormal, sample_weibull
from .policies import Policy, RepairRequest

MIN_PER_HOUR = 60.0
EPS = 1e-9

STATES = ("working", "starved", "blocked", "waiting_repair", "in_repair", "in_pm")
DOWN_STATES = frozenset({"waiting_repair", "in_repair", "in_pm"})


@dataclass
class PMRequest:
    machine: "Machine"
    requested_at: float
    pm_minutes: float
    done: simpy.Event
    started_at: float | None = None
    finished_at: float | None = None
    technician: int | None = None
    dispatched_at: float | None = None


class Technician:
    """One technician: skills, shift window and current position on the floor."""

    def __init__(self, index: int, label: str, skills: frozenset[str], start_hour: float | None,
                 hours: float, position: float | None):
        self.index = index
        self.label = label
        self.skills = skills
        self.start_hour = start_hour        # None = on duty around the clock
        self.hours = hours
        self.home = position                # None = no walking (idealised crew)
        self.position = position

    def can_do(self, skill: str) -> bool:
        return skill in self.skills

    def _phase_min(self, now: float) -> float:
        return (now - self.start_hour * MIN_PER_HOUR) % (24 * MIN_PER_HOUR)

    def minutes_to_shift_end(self, now: float) -> float:
        """Minutes left in the current shift; 0 when off duty, inf for a 24/7 technician."""
        if self.start_hour is None:
            return math.inf
        left = self.hours * MIN_PER_HOUR - self._phase_min(now)
        return left if left > 1e-6 else 0.0

    def minutes_to_shift_start(self, now: float) -> float:
        return 24 * MIN_PER_HOUR - self._phase_min(now)


class Machine:
    def __init__(self, factory: "Factory", station_index: int, number: int, rng: np.random.Generator):
        self.factory = factory
        self.env = factory.env
        self.station_index = station_index
        self.station: StationConfig = factory.config.stations[station_index]
        self.id = f"{self.station.id}-{number + 1}"
        self.number = number
        self.params = factory.config.machine_params(self.station, number)
        # Independent streams keep runs with different policies and strategies
        # comparable (common random numbers). Order matters: new streams go last.
        (self._fail_rng, self._repair_rng, self._proc_rng, self._sensor_rng, self._pm_rng,
         self._kind_rng) = rng.spawn(6)

        self.state = "starved"
        self._state_since = 0.0
        self.time_in_state: dict[str, float] = defaultdict(float)
        self.failures = 0
        self.pms = 0
        self.units_done = 0
        self.pm_request: PMRequest | None = None
        self._new_life()

        self.process = self.env.process(self._run())

    # ---- life cycle -------------------------------------------------------
    def _new_life(self) -> None:
        """Start a fresh life after a repair or PM: new failure time and PM trigger."""
        hours = sample_weibull(self._fail_rng, self.params.mtbf_hours, self.station.weibull_shape)
        self._ttf = hours * MIN_PER_HOUR
        self._pm_left = self._sample_pm_trigger(self._ttf)
        self.pm_request = None

    def _sample_pm_trigger(self, ttf: float) -> float:
        """Operating minutes from now until a PM is requested (inf = never)."""
        m = self.factory.config.maintenance
        strategy = m.strategy_for(self.station.id)
        if strategy == "preventive":
            return m.pm_interval_factor * self.params.mtbf_hours * MIN_PER_HOUR
        if strategy == "predictive":
            # observed health = true remaining share + error; request PM when observed < threshold
            error = float(self._sensor_rng.normal(0.0, m.prediction_error)) if m.prediction_error > 0 else 0.0
            trigger_health = m.health_threshold - error
            if trigger_health <= 0:
                return math.inf        # the sensor misses it: the machine will fail first
            return ttf * (1.0 - min(trigger_health, 1.0))
        return math.inf

    def _sample_repair(self) -> float:
        hours = sample_lognormal(self._repair_rng, self.params.mttr_hours, self.station.repair_cv)
        return hours * MIN_PER_HOUR

    def _sample_pm(self) -> float:
        mean = self.factory.config.maintenance.pm_duration_factor * self.params.mttr_hours
        return sample_lognormal(self._pm_rng, mean, self.station.repair_cv) * MIN_PER_HOUR

    def _sample_process(self) -> float:
        return sample_lognormal(self._proc_rng, self.params.process_time_min, self.station.process_cv)

    # ---- state bookkeeping ---------------------------------------------
    def set_state(self, new: str) -> None:
        now = self.env.now
        self.time_in_state[self.state] += now - self._state_since
        self.state = new
        self._state_since = now

    def finalize(self) -> None:
        self.set_state(self.state)

    @property
    def is_down(self) -> bool:
        return self.state in DOWN_STATES

    # ---- behaviour -------------------------------------------------------
    def _run(self):
        f = self.factory
        inp = f.input_buffer(self.station_index)
        out = f.output_buffer(self.station_index)
        while True:
            if inp is not None:
                yield from self._wait(inp.get(1), "starved")

            remaining = self._sample_process()
            while remaining > EPS:
                self.set_state("working")
                step = min(remaining, self._ttf, self._pm_left)
                start = self.env.now
                try:
                    yield self.env.timeout(step)
                    interrupted = None
                except simpy.Interrupt as intr:
                    interrupted = intr.cause
                elapsed = self.env.now - start
                remaining -= elapsed
                self._ttf -= elapsed
                self._pm_left -= elapsed

                if interrupted is not None:
                    yield from self._do_pm(interrupted)
                elif self._ttf <= EPS:
                    yield from self._fail_and_wait()
                elif self._pm_left <= EPS and self.pm_request is None:
                    self.pm_request = f.crew.submit_pm(self, self._sample_pm())
                    self._pm_left = math.inf

            if out is not None:
                yield from self._wait(out.put(1), "blocked")
            else:
                f.finished += 1
            self.units_done += 1

    def _wait(self, event: simpy.Event, state: str):
        """Wait for a buffer event; a PM that starts meanwhile is carried out, then waiting resumes."""
        while True:
            self.set_state(state)
            try:
                yield event
                return
            except simpy.Interrupt as intr:
                yield from self._do_pm(intr.cause)

    def _do_pm(self, req: PMRequest):
        self.set_state("in_pm")
        self.pms += 1
        yield req.done
        self._new_life()

    def _fail_and_wait(self):
        self.failures += 1
        self.set_state("waiting_repair")
        if self.pm_request is not None:          # too late: the repair renews the machine anyway
            self.factory.crew.cancel_pm(self.pm_request)
        kind = "elec" if self._kind_rng.random() < self.station.electrical_share else "mech"
        req = self.factory.crew.submit(self, self._sample_repair(), kind)
        yield req.done
        self._new_life()


class RepairCrew:
    """Technicians share one job pool: repairs first (by policy), planned maintenance when idle."""

    def __init__(self, factory: "Factory", policy: Policy):
        self.factory = factory
        self.env = factory.env
        self.policy = policy
        cfg = factory.config
        self.walk_speed = cfg.crew.walk_speed_m_per_min
        self.technicians = self._build_technicians(cfg)
        self.pending: list[RepairRequest] = []
        self.pending_pm: list[PMRequest] = []
        self.completed: list[RepairRequest] = []
        self.completed_pm: list[PMRequest] = []
        n = len(self.technicians)
        self.busy_minutes = [0.0] * n        # travel + work
        self.travel_minutes = [0.0] * n
        self.overtime_minutes = [0.0] * n
        self._seq = 0
        self._wakeup = self.env.event()
        for tech in self.technicians:
            self.env.process(self._technician(tech))

    @staticmethod
    def _build_technicians(cfg: FactoryConfig) -> list[Technician]:
        both = frozenset({"mech", "elec"})
        if not cfg.crew.enabled:
            return [Technician(i, f"Teknisyen {i + 1}", both, None, 24.0, None) for i in range(cfg.technicians)]
        techs = []
        for shift in cfg.crew.shifts:
            for j, skill in enumerate(shift.technicians):
                skills = both if skill == "both" else frozenset({skill})
                label = f"{shift.name} {j + 1} · {SKILL_LABELS[skill]}"
                techs.append(Technician(len(techs), label, skills, shift.start_hour, shift.hours,
                                        cfg.crew.workshop_position_m))
        return techs

    @property
    def duty_minutes(self) -> float:
        """Paid on-duty minutes over the horizon (without overtime)."""
        horizon = self.factory.config.horizon_min
        return sum(horizon if t.start_hour is None else horizon * t.hours / 24 for t in self.technicians)

    def travel_time(self, tech: Technician, machine: Machine) -> float:
        if tech.position is None:
            return 0.0
        return abs(tech.position - machine.station.position_m) / self.walk_speed

    def _notify(self) -> None:
        if not self._wakeup.triggered:
            self._wakeup.succeed()

    def submit(self, machine: Machine, repair_minutes: float, kind: str = "mech") -> RepairRequest:
        req = RepairRequest(
            machine=machine,
            requested_at=self.env.now,
            repair_minutes=repair_minutes,
            done=self.env.event(),
            seq=self._seq,
            skill=kind,
        )
        self._seq += 1
        self.pending.append(req)
        self._notify()
        return req

    def submit_pm(self, machine: Machine, pm_minutes: float) -> PMRequest:
        req = PMRequest(machine=machine, requested_at=self.env.now, pm_minutes=pm_minutes, done=self.env.event())
        self.pending_pm.append(req)
        self._notify()
        return req

    def cancel_pm(self, req: PMRequest) -> None:
        if req in self.pending_pm:
            self.pending_pm.remove(req)

    def _work(self, tech: Technician, travel: float, minutes: float, shift_left: float):
        """Walk, then work; time past the end of the shift counts as overtime."""
        yield self.env.timeout(minutes)
        total = travel + minutes               # booked when the job is done, like completed repairs
        self.busy_minutes[tech.index] += total
        self.travel_minutes[tech.index] += travel
        if shift_left != math.inf:
            self.overtime_minutes[tech.index] += max(0.0, total - shift_left)

    def _technician(self, tech: Technician):
        while True:
            shift_left = tech.minutes_to_shift_end(self.env.now)
            if shift_left <= 0:                              # off duty until the next shift
                yield self.env.timeout(tech.minutes_to_shift_start(self.env.now))
                tech.position = tech.home
                continue

            eligible = [r for r in self.pending if tech.can_do(r.skill)]
            if eligible:
                req = self.policy.select(eligible, self.factory, tech)
                req.score_at_dispatch = self.policy.explain(req, self.factory, tech)
                self.pending.remove(req)
                req.technician = tech.index
                req.dispatched_at = self.env.now
                travel = self.travel_time(tech, req.machine)
                req.travel_minutes = travel
                if travel > 0:
                    yield self.env.timeout(travel)
                    tech.position = req.machine.station.position_m
                req.started_at = self.env.now
                req.machine.set_state("in_repair")
                yield from self._work(tech, travel, req.repair_minutes, shift_left)
                req.finished_at = self.env.now
                self.completed.append(req)
                req.done.succeed()
                continue

            if self.pending_pm:
                pm = self.pending_pm.pop(0)                  # oldest request first
                machine = pm.machine
                if machine.is_down or machine.pm_request is not pm:
                    continue                                 # machine failed in the meantime
                travel = self.travel_time(tech, machine)
                if travel > 0:
                    yield self.env.timeout(travel)
                    tech.position = machine.station.position_m
                    if machine.is_down or machine.pm_request is not pm:
                        self.busy_minutes[tech.index] += travel   # wasted walk
                        self.travel_minutes[tech.index] += travel
                        continue
                pm.technician = tech.index
                pm.started_at = self.env.now
                machine.process.interrupt(pm)
                yield from self._work(tech, travel, pm.pm_minutes, shift_left)
                pm.finished_at = self.env.now
                self.completed_pm.append(pm)
                pm.done.succeed()
                continue

            # nothing this technician can do: wait for a new job or the end of the shift
            if self._wakeup.triggered:
                self._wakeup = self.env.event()
            if shift_left == math.inf:
                yield self._wakeup
            else:
                yield self._wakeup | self.env.timeout(shift_left)


@dataclass
class OutputSample:
    hour: float
    finished: int


class Factory:
    def __init__(self, config: FactoryConfig, policy: Policy, seed: int = 0):
        self.config = config
        self.env = simpy.Environment()
        self.finished = 0
        self.output_series: list[OutputSample] = []

        n = len(config.stations)
        self.buffers: list[simpy.Container] = []
        for s in config.stations[:-1]:
            init = int(round(s.buffer_after * config.initial_buffer_fill))
            self.buffers.append(simpy.Container(self.env, capacity=s.buffer_after, init=init))

        self.crew = RepairCrew(self, policy)

        root = np.random.default_rng(seed)
        station_rngs = root.spawn(n)
        self.machines: list[Machine] = []
        self._by_station: list[list[Machine]] = []
        for i, s in enumerate(config.stations):
            machine_rngs = station_rngs[i].spawn(s.machines)
            group = [Machine(self, i, k, machine_rngs[k]) for k in range(s.machines)]
            self._by_station.append(group)
            self.machines.extend(group)

        self.env.process(self._sample_output())

    # ---- line topology ----------------------------------------------------
    def input_buffer(self, station_index: int) -> simpy.Container | None:
        return None if station_index == 0 else self.buffers[station_index - 1]

    def output_buffer(self, station_index: int) -> simpy.Container | None:
        return None if station_index == len(self.config.stations) - 1 else self.buffers[station_index]

    def input_buffer_fill(self, station_index: int) -> float:
        """Fill ratio of the buffer feeding the station (0 for the first station)."""
        b = self.input_buffer(station_index)
        return 0.0 if b is None else b.level / b.capacity

    def output_buffer_fill(self, station_index: int) -> float:
        """Fill ratio of the buffer after the station (1 for the last: nothing to starve)."""
        b = self.output_buffer(station_index)
        return 1.0 if b is None else b.level / b.capacity

    def station_up_count(self, station_index: int) -> int:
        return sum(1 for m in self._by_station[station_index] if not m.is_down)

    def station_up_capacity(self, station_index: int) -> float:
        """Units per minute the station can make with the machines that are up."""
        st = self.config.stations[station_index]
        if not self.config.fleet.enabled or not st.units:
            return self.station_up_count(station_index) / st.process_time_min
        return sum(1.0 / m.params.process_time_min for m in self._by_station[station_index] if not m.is_down)

    # ---- run ---------------------------------------------------------------
    def _sample_output(self):
        while True:
            self.output_series.append(OutputSample(self.env.now / MIN_PER_HOUR, self.finished))
            yield self.env.timeout(MIN_PER_HOUR)

    def run(self) -> None:
        self.env.run(until=self.config.horizon_min)
        for m in self.machines:
            m.finalize()
        self.output_series.append(OutputSample(self.env.now / MIN_PER_HOUR, self.finished))
