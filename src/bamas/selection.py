"""Lightweight topology selection shared by estimation and execution."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .budget import BudgetBand

if TYPE_CHECKING:
    from .rl.policy import Policy

_TOPOLOGIES = ("linear", "star", "feedback", "planner_driven")


def choose_topology(
    task: str,
    budget_usd: float,
    *,
    topology: str | None = None,
    policy: Policy | None = None,
    policy_path: str | Path | None = None,
    band: str | BudgetBand | None = None,
) -> str:
    """Return an explicit topology or deterministic policy selection.

    Policy imports are deferred so ``estimate --topology ...`` does not pay
    numpy/policy import cost.
    """
    if topology is not None:
        chosen = topology.strip().lower()
        if chosen not in _TOPOLOGIES:
            raise ValueError(f"unknown topology: {chosen!r}")
        return chosen

    from .rl.policy import DEFAULT_POLICY_PATH, load_or_train_policy

    active_policy = (
        policy
        if policy is not None
        else load_or_train_policy(policy_path or DEFAULT_POLICY_PATH)
    )
    if band is None:
        initial_band = "healthy"
    elif isinstance(band, BudgetBand):
        initial_band = band.value
    else:
        initial_band = band
    return active_policy.select_topology(
        task,
        budget_usd,
        band=initial_band,
        deterministic=True,
    )


__all__ = ["choose_topology"]
