"""Shared dataclasses for execution results."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AgentSlot:
    model: str
    tier: str
    tier_index: int
    weight: float
    role: str        # executor | critic | planner


@dataclass
class StepResult:
    index: int
    kind: str        # plan | execute | critique | synthesize | audit
    agent: str       # model name
    role: str
    output: str
    tokens_in: int
    tokens_out: int
    cost_usd: float   # DELTA for this step only (N7)


@dataclass(frozen=True)
class AuditEvent:
    """N9: every gate evaluation / degradation / stop is auditable."""
    kind: str                  # gate | degradation | tier_downgrade | projection_fallback | stop | circuit_breaker
    from_topology: str
    to_topology: str | None
    action: str
    reason: str
    tokens: int                # cumulative tokens at event time
    cost_usd: float            # cumulative realized spend at event time
    spent_fraction: float      # cost_usd / budget_usd


@dataclass(frozen=True)
class DegradationRecord:
    """One topology transition performed by the Phase 4 orchestrator."""
    from_topology: str
    to_topology: str
    reason: str
    spent_fraction: float
    cost_usd: float
    tokens: int
    fallback: bool = False


@dataclass
class RunResult:
    task: str
    topology: str      # initial topology chosen for this run
    status: str        # completed | budget_exhausted | max_rounds | circuit_breaker | ...
    final_answer: str
    steps: list[StepResult]
    total_cost_usd: float
    total_tokens: int
    final_topology: str = ""                 # last topology executed (gated runs)
    degradations: list[DegradationRecord] = field(default_factory=list)
    audit_events: list[AuditEvent] = field(default_factory=list)
    audit_id: str = ""                       # persistent run/audit identifier (Phase 7)