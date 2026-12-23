"""Repair dispatching policies.

When a technician becomes free, the policy picks which pending repair to do next.
Policies are evaluated *at dispatch time*, so a dynamic policy sees the line as it
is at that moment (buffer levels, which parallel machines are still running).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import simpy

    from .model import Factory, Machine, Technician


@dataclass
class RepairRequest:
    machine: "Machine"
    requested_at: float           # sim minutes
    repair_minutes: float         # actual duration (unknown to policies)
    done: "simpy.Event"
    seq: int                      # arrival order, used for FIFO and tie-breaking
    started_at: float | None = None
    finished_at: float | None = None
    technician: int | None = None
    score_at_dispatch: dict[str, float] = field(default_factory=dict)
    skill: str = "mech"           # skill the failure needs: mech | elec
    dispatched_at: float | None = None
    travel_minutes: float = 0.0


class Policy(Protocol):
    name: str

    def select(self, pending: list[RepairRequest], factory: "Factory",
               technician: "Technician | None" = None) -> RepairRequest: ...

    def explain(self, request: RepairRequest, factory: "Factory",
                technician: "Technician | None" = None) -> dict[str, float]: ...


class FIFOPolicy:
    """First come, first served: the common shop-floor practice (baseline)."""

    name = "FIFO"

    def select(self, pending: list[RepairRequest], factory: "Factory",
               technician: "Technician | None" = None) -> RepairRequest:
        return min(pending, key=lambda r: r.seq)

    def explain(self, request: RepairRequest, factory: "Factory",
                technician: "Technician | None" = None) -> dict[str, float]:
        return {"queue_position": float(request.seq)}


class CriticalityPolicy:
    """Repair the machine whose downtime costs the most per hour of technician time.

        score = downtime_cost_per_hour * line_impact * urgency / expected_repair_hours

    line_impact (impact_floor .. 1)
        Does losing this machine drop its station below the line's bottleneck
        capacity? If parallel twins can absorb the loss the impact is low;
        if the whole station is down it is 1.

    urgency (urgency_floor .. 1)
        Risk that the outage spreads: the buffer after the station is about to
        run empty (downstream starves) or the buffer before it is about to fill
        up (upstream gets blocked).

    Dividing by expected repair time is the WSPT rule (weighted shortest
    processing time), which minimises weighted waiting cost on a single server.
    With a realistic crew the technician's walking time is part of the
    processing time, so a nearby job of equal value is preferred.
    """

    name = "Kritiklik"

    def select(self, pending: list[RepairRequest], factory: "Factory",
               technician: "Technician | None" = None) -> RepairRequest:
        # highest score wins; earlier request wins ties
        return max(pending, key=lambda r: (self.explain(r, factory, technician)["score"], -r.seq))

    def explain(self, request: RepairRequest, factory: "Factory",
                technician: "Technician | None" = None) -> dict[str, float]:
        cfg = factory.config.criticality
        machine = request.machine
        st = machine.station

        remaining_capacity = factory.station_up_capacity(machine.station_index)
        bottleneck = factory.config.bottleneck_capacity_per_min
        shortfall = max(0.0, 1.0 - remaining_capacity / bottleneck)
        impact = max(cfg.impact_floor, shortfall)

        starve_risk = 1.0 - factory.output_buffer_fill(machine.station_index)
        block_risk = factory.input_buffer_fill(machine.station_index)
        spread_risk = max(starve_risk, block_risk)
        urgency = cfg.urgency_floor + (1.0 - cfg.urgency_floor) * spread_risk

        travel_h = factory.crew.travel_time(technician, machine) / 60.0 if technician is not None else 0.0
        expected_h = machine.params.mttr_hours      # model and age are known to the planner
        score = st.downtime_cost_per_hour * impact * urgency / (expected_h + travel_h)
        return {
            "score": score,
            "impact": impact,
            "urgency": urgency,
            "starve_risk": starve_risk,
            "block_risk": block_risk,
            "cost_per_hour": st.downtime_cost_per_hour,
            "expected_repair_h": expected_h,
            "travel_h": travel_h,
        }


POLICIES: dict[str, type] = {
    FIFOPolicy.name: FIFOPolicy,
    CriticalityPolicy.name: CriticalityPolicy,
}


def make_policy(name: str) -> Policy:
    try:
        return POLICIES[name]()
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {list(POLICIES)}") from None
