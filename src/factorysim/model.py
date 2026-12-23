"""SimPy model of a serial production line with parallel machines and a repair crew.

Layout
    [raw material] -> S0 -> B0 -> S1 -> B1 -> ... -> S(n-1) -> [finished goods]

Each station S(i) has `machines` identical machines that pull one unit from the
input buffer, process it, and push it to the output buffer. Machines fail after
a Weibull-distributed amount of *operating* time (they do not age while starved
or blocked). A failed machine joins the repair queue; free technicians pick the
next job using the dispatching policy.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import simpy

from .config import FactoryConfig, StationConfig
from .distributions import sample_lognormal, sample_weibull
from .policies import Policy, RepairRequest

MIN_PER_HOUR = 60.0

STATES = ("working", "starved", "blocked", "waiting_repair", "in_repair")
DOWN_STATES = frozenset({"waiting_repair", "in_repair"})


class Machine:
    def __init__(self, factory: "Factory", station_index: int, number: int, rng: np.random.Generator):
        self.factory = factory
        self.env = factory.env
        self.station_index = station_index
        self.station: StationConfig = factory.config.stations[station_index]
        self.id = f"{self.station.id}-{number + 1}"
        # Separate streams for failures, repairs and processing keep runs with
        # different policies comparable (common random numbers).
        self._fail_rng, self._repair_rng, self._proc_rng = rng.spawn(3)

        self.state = "starved"
        self._state_since = 0.0
        self.time_in_state: dict[str, float] = defaultdict(float)
        self.failures = 0
        self.units_done = 0
        self._ttf = self._sample_ttf()

        self.env.process(self._run())

    # ---- sampling -------------------------------------------------------
    def _sample_ttf(self) -> float:
        hours = sample_weibull(self._fail_rng, self.station.mtbf_hours, self.station.weibull_shape)
        return hours * MIN_PER_HOUR

    def _sample_repair(self) -> float:
        hours = sample_lognormal(self._repair_rng, self.station.mttr_hours, self.station.repair_cv)
        return hours * MIN_PER_HOUR

    def _sample_process(self) -> float:
        return sample_lognormal(self._proc_rng, self.station.process_time_min, self.station.process_cv)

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
                self.set_state("starved")
                yield inp.get(1)

            self.set_state("working")
            remaining = self._sample_process()
            while remaining > 0:
                if self._ttf <= remaining:
                    yield self.env.timeout(self._ttf)
                    remaining -= self._ttf
                    yield from self._fail_and_wait()
                    self.set_state("working")
                    self._ttf = self._sample_ttf()
                else:
                    yield self.env.timeout(remaining)
                    self._ttf -= remaining
                    remaining = 0

            if out is not None:
                self.set_state("blocked")
                yield out.put(1)
            else:
                f.finished += 1
            self.units_done += 1

    def _fail_and_wait(self):
        self.failures += 1
        self.set_state("waiting_repair")
        req = self.factory.crew.submit(self, self._sample_repair())
        yield req.done


class RepairCrew:
    """Technicians that pull jobs from a shared queue using a dispatching policy."""

    def __init__(self, factory: "Factory", size: int, policy: Policy):
        self.factory = factory
        self.env = factory.env
        self.policy = policy
        self.pending: list[RepairRequest] = []
        self.completed: list[RepairRequest] = []
        self.busy_minutes = [0.0] * size
        self._seq = 0
        self._wakeup = self.env.event()
        for tech in range(size):
            self.env.process(self._technician(tech))

    def submit(self, machine: Machine, repair_minutes: float) -> RepairRequest:
        req = RepairRequest(
            machine=machine,
            requested_at=self.env.now,
            repair_minutes=repair_minutes,
            done=self.env.event(),
            seq=self._seq,
        )
        self._seq += 1
        self.pending.append(req)
        if not self._wakeup.triggered:
            self._wakeup.succeed()
        return req

    def _technician(self, tech: int):
        while True:
            while not self.pending:
                if self._wakeup.triggered:
                    self._wakeup = self.env.event()
                yield self._wakeup
            req = self.policy.select(self.pending, self.factory)
            req.score_at_dispatch = self.policy.explain(req, self.factory)
            self.pending.remove(req)
            req.technician = tech
            req.started_at = self.env.now
            req.machine.set_state("in_repair")
            yield self.env.timeout(req.repair_minutes)
            req.finished_at = self.env.now
            self.busy_minutes[tech] += req.repair_minutes
            self.completed.append(req)
            req.done.succeed()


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

        self.crew = RepairCrew(self, config.technicians, policy)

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
