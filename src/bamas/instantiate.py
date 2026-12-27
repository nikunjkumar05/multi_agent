"""Assign roles to provisioned instances (paper p.4).

linear/star    -> all executors
feedback       -> highest-weight slot is the critic
planner_driven -> highest = planner, second-highest = critic
"""
from __future__ import annotations

from collections.abc import Sequence

from .ilp import ProvisionedModel
from .models import AgentSlot


def _assign_slot_roles(slots: list[AgentSlot], topology: str) -> list[AgentSlot]:
    t = topology.lower()
    if not slots:
        raise ValueError("provision returned zero LLMs (nothing to instantiate)")

    # Best -> worst by ILP weight; deterministic tie-break.
    slots.sort(key=lambda s: (-s.weight, s.tier_index, s.model))

    if t in ("linear", "star"):
        return slots
    if t == "feedback":
        slots[0].role = "critic"                     # audit-only role
        return slots
    if t == "planner_driven":
        slots[0].role = "planner"                    # orchestrator
        if len(slots) > 1:
            slots[1].role = "critic"                  # audit-only role
        return slots
    raise ValueError(f"unknown topology: {topology!r}")


def with_roles(agents: Sequence[AgentSlot], topology: str) -> list[AgentSlot]:
    """Copy existing agents and re-apply topology roles (used by projections)."""
    if not agents:
        return []
    slots = [AgentSlot(model=a.model, tier=a.tier, tier_index=a.tier_index,
                       weight=a.weight, role="executor") for a in agents]
    return _assign_slot_roles(slots, topology)


def assign_roles(provisioned: Sequence[ProvisionedModel], topology: str) -> list[AgentSlot]:
    slots: list[AgentSlot] = []
    for pm in provisioned:
        for _ in range(pm.instances):
            slots.append(AgentSlot(model=pm.model, tier=pm.tier,
                                   tier_index=pm.tier_index,
                                   weight=pm.tier_weight, role="executor"))
    return _assign_slot_roles(slots, topology)