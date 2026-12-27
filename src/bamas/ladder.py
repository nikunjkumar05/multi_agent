"""Degradation ladder: cost-ordered, strictly downward (N2/N3)."""
from __future__ import annotations

DEGRADATION_LADDER: tuple[str, ...] = (
    "planner_driven",
    "feedback",
    "star",
    "linear",
)


def next_rung(topology: str) -> str | None:
    """Return the next cheaper topology on the ladder, or None at linear."""
    try:
        idx = DEGRADATION_LADDER.index(topology)
    except ValueError:
        return None
    if idx + 1 >= len(DEGRADATION_LADDER):
        return None
    return DEGRADATION_LADDER[idx + 1]
