"""Phase 4 orchestrator: budget-gated execution + crash-safe degradation (N1/N2/N4).

Flow: plan/provision (outside) -> run topology graph -> on gate interrupt:
project state to the next topology -> update_state -> ainvoke(None) on a new
compiled graph sharing the same checkpointer/thread. Accepted artifacts live
in non-annotated state; only ``steps`` is reducer-merged and preserved by the
LangGraph checkpointer across graph switches.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Sequence
from typing import Any, cast

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from .audit import AuditLog
from .budget import BudgetTracker
from .config import settings
from .gates import GateAction, sync_budget_from_state
from .graphs import build_topology_graph
from .ilp import ProvisionError, provision
from .instantiate import assign_roles
from .ladder import DEGRADATION_LADDER, next_rung
from .llm import LLMClient
from .models import AgentSlot, AuditEvent, DegradationRecord, RunResult
from .projection import carry_state, project_state
from .state import BamasState, best_output, initial_state

__all__ = [
    "DEGRADATION_LADDER",
    "execute_gated",
    "project_with_fallback",
]


# Types round-tripped through the LangGraph checkpointer that are not in the
# serializer's built-in safe set. Registering them explicitly silences the
# "Deserializing unregistered type" warning (permissive mode).
_CHECKPOINT_ALLOWED_MSGPACK_MODULES = [("bamas.models", "AgentSlot"), ("bamas.models", "StepResult")]


def make_checkpointer() -> MemorySaver:
    """MemorySaver whose serializer knows BAMAS's custom state types."""
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=_CHECKPOINT_ALLOWED_MSGPACK_MODULES,
        pickle_fallback=True,
    )
    return MemorySaver(serde=serde)


class _RunTimeout(Exception):
    """Internal signal: the global degradation wall clock expired."""


def _extract_interrupt(result: Any) -> dict[str, Any] | None:
    if not isinstance(result, dict):
        return None
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    value = interrupts[0].value
    return value if isinstance(value, dict) else {"action": str(value)}


def _read_state(graph: Any, config: dict[str, Any], fallback: BamasState) -> BamasState:
    try:
        values = graph.get_state(config).values
    except Exception:  # noqa: BLE001 - defensive checkpoint read; never crash the loop
        values = None
    if not values:
        return fallback
    return cast(BamasState, values)


def _make_result(
    *,
    task: str,
    initial_topology: str,
    final_topology: str,
    snapshot: BamasState | dict[str, Any],
    budget: BudgetTracker,
    degradations: list[DegradationRecord],
    audit: AuditLog,
    status_override: str | None = None,
) -> RunResult:
    sync_budget_from_state(budget, snapshot)
    steps = list(snapshot.get("steps") or [])
    status = status_override or snapshot.get("status") or "completed"
    if status == "running":
        # Defensive: a compiled graph should always end on a terminal status.
        status = "completed"
    return RunResult(
        task=task,
        topology=initial_topology,
        status=status,
        final_answer=snapshot.get("final_answer") or best_output(snapshot),
        steps=steps,
        total_cost_usd=sum(s.cost_usd for s in steps),
        total_tokens=sum(s.tokens_in + s.tokens_out for s in steps),
        final_topology=final_topology,
        degradations=list(degradations),
        audit_events=audit.events(),
        audit_id=audit.run_id,
    )


def project_with_fallback(
    state: BamasState | dict[str, Any],
    from_topology: str,
    to_topology: str,
    *,
    visited: set[str],
    budget: BudgetTracker,
    audit: AuditLog,
) -> tuple[str, dict[str, Any], bool]:
    """Project to target; on failure fall back to linear, then current topology.

    Returns ``(actual_target, projected_update, used_identity_fallback)``.
    Never raises for projection failures; all fallbacks are audited.
    """
    candidates: list[str] = [to_topology]
    if (
        to_topology != "linear"
        and from_topology != "linear"
        and "linear" not in visited
    ):
        candidates.append("linear")

    for idx, target in enumerate(candidates):
        if target in visited and target != from_topology:
            continue
        try:
            projected = project_state(state, from_topology, target)
        except Exception as exc:  # noqa: BLE001 - N4: projection failure must never crash the run
            audit.record(AuditEvent(
                kind="projection_fallback",
                from_topology=from_topology,
                to_topology=target,
                action="projection_error",
                reason=f"{type(exc).__name__}: {exc}",
                tokens=budget.consumed_tokens,
                cost_usd=budget.consumed_usd,
                spent_fraction=budget.fraction_spent,
            ))
            continue
        if idx > 0:
            audit.record(AuditEvent(
                kind="projection_fallback",
                from_topology=from_topology,
                to_topology=target,
                action="fallback_linear",
                reason=f"projection_to_{to_topology}_failed",
                tokens=budget.consumed_tokens,
                cost_usd=budget.consumed_usd,
                spent_fraction=budget.fraction_spent,
            ))
        return target, projected, False

    carried = carry_state(state, topology=from_topology)
    audit.record(AuditEvent(
        kind="projection_fallback",
        from_topology=from_topology,
        to_topology=from_topology,
        action="continue_current",
        reason="all_projections_failed",
        tokens=budget.consumed_tokens,
        cost_usd=budget.consumed_usd,
        spent_fraction=budget.fraction_spent,
    ))
    return from_topology, carried, True


async def execute_gated(
    task: str,
    agents: Sequence[AgentSlot],
    llm: LLMClient,
    budget: BudgetTracker,
    *,
    topology: str = "linear",
    pool: Sequence[str] = (),
    t_out: int = 500,
    max_tokens: int = 512,
    max_rounds: int = 4,
    slots_per_model: int = 3,
    checkpointer: Any | None = None,
    audit: AuditLog | None = None,
) -> RunResult:
    """Execute a BAMAS run through LangGraph gates + degradation orchestrator."""
    if topology not in ("linear", "star", "feedback", "planner_driven"):
        raise ValueError(f"unknown topology: {topology!r}")

    audit = AuditLog() if audit is None else audit
    checkpointer = make_checkpointer() if checkpointer is None else checkpointer
    config: dict[str, Any] = {"configurable": {"thread_id": uuid.uuid4().hex}}
    state_pool = list(pool) if pool else list(dict.fromkeys(a.model for a in agents))
    state = initial_state(
        task=task,
        topology=topology,
        agents=list(agents),
        pool=state_pool,
        t_out=t_out,
        max_tokens=max_tokens,
        max_rounds=max_rounds,
        base_consumed_usd=budget.consumed_usd,
        base_consumed_tokens=budget.consumed_tokens,
    )
    initial_snapshot = state

    current_topology = topology
    visited: set[str] = {topology}
    degradations: list[DegradationRecord] = []
    started = time.monotonic()

    graph = build_topology_graph(
        current_topology, llm=llm, budget=budget, audit=audit, checkpointer=checkpointer
    )
    next_input: Any = state

    async def call_graph(g: Any, inp: Any) -> Any:
        remaining_s = settings.degrade_wall_clock_s - (time.monotonic() - started)
        if remaining_s <= 0:
            raise _RunTimeout
        try:
            return await asyncio.wait_for(g.ainvoke(inp, config), timeout=remaining_s)
        except TimeoutError as exc:
            raise _RunTimeout from exc

    while True:
        try:
            outcome = await call_graph(graph, next_input)
        except _RunTimeout:
            snapshot = _read_state(graph, config, initial_snapshot)
            sync_budget_from_state(budget, snapshot)
            audit.record(AuditEvent(
                kind="stop",
                from_topology=current_topology,
                to_topology=None,
                action="timed_out",
                reason=f"wall_clock_{settings.degrade_wall_clock_s:g}s",
                tokens=budget.consumed_tokens,
                cost_usd=budget.consumed_usd,
                spent_fraction=budget.fraction_spent,
            ))
            return _make_result(
                task=task, initial_topology=topology, final_topology=current_topology,
                snapshot=snapshot, budget=budget, degradations=degradations,
                audit=audit, status_override="timed_out",
            )

        payload = _extract_interrupt(outcome)
        snapshot = _read_state(graph, config, initial_snapshot)

        if payload is None:
            sync_budget_from_state(budget, snapshot)
            if snapshot.get("status") == "circuit_breaker":
                audit.record(AuditEvent(
                    kind="circuit_breaker",
                    from_topology=current_topology,
                    to_topology=None,
                    action="emergency_stop",
                    reason="circuit_breaker_110",
                    tokens=budget.consumed_tokens,
                    cost_usd=budget.consumed_usd,
                    spent_fraction=budget.fraction_spent,
                ))
            return _make_result(
                task=task, initial_topology=topology, final_topology=current_topology,
                snapshot=snapshot, budget=budget, degradations=degradations, audit=audit,
            )

        sync_budget_from_state(budget, snapshot)
        action = payload.get("action")

        if time.monotonic() - started > settings.degrade_wall_clock_s:
            audit.record(AuditEvent(
                kind="stop",
                from_topology=current_topology,
                to_topology=None,
                action="timed_out",
                reason=f"wall_clock_{settings.degrade_wall_clock_s:g}s",
                tokens=budget.consumed_tokens,
                cost_usd=budget.consumed_usd,
                spent_fraction=budget.fraction_spent,
            ))
            return _make_result(
                task=task, initial_topology=topology, final_topology=current_topology,
                snapshot=snapshot, budget=budget, degradations=degradations,
                audit=audit, status_override="timed_out",
            )

        degrade_reason: str | None = None
        degrade_target: str | None = None
        tier_failed = False

        if action == GateAction.DOWNGRADE_TIERS.value:
            remaining_budget = budget.remaining()
            try:
                if remaining_budget <= 0:
                    raise ProvisionError("no remaining budget")
                prov = provision(
                    list(snapshot.get("pool") or []),
                    remaining_budget,
                    t_out=int(snapshot.get("t_out", t_out)),
                    slots_per_model=slots_per_model,
                    price_table=budget.price_table,
                )
                new_agents = assign_roles(prov.selected, current_topology)
                detail = ",".join(f"{p.model}x{p.instances}" for p in prov.selected)
            except (ProvisionError, ValueError) as exc:
                fallback = (
                    "linear"
                    if budget.fraction_spent >= settings.fast_path_at
                    else (next_rung(current_topology) or current_topology)
                )
                if fallback == current_topology:
                    carried = carry_state(snapshot, topology=current_topology)
                    carried["tier_downgraded"] = True
                    audit.record(AuditEvent(
                        kind="tier_downgrade",
                        from_topology=current_topology,
                        to_topology=current_topology,
                        action="continue_current",
                        reason=f"provision_failed:{type(exc).__name__}: {exc}",
                        tokens=budget.consumed_tokens,
                        cost_usd=budget.consumed_usd,
                        spent_fraction=budget.fraction_spent,
                    ))
                    new_graph = build_topology_graph(
                        current_topology, llm=llm, budget=budget, audit=audit,
                        checkpointer=checkpointer,
                    )
                    new_graph.update_state(config, carried)
                    graph = new_graph
                    next_input = None
                    continue
                audit.record(AuditEvent(
                    kind="tier_downgrade",
                    from_topology=current_topology,
                    to_topology=fallback,
                    action="fallback_degrade",
                    reason=f"provision_failed:{type(exc).__name__}: {exc}",
                    tokens=budget.consumed_tokens,
                    cost_usd=budget.consumed_usd,
                    spent_fraction=budget.fraction_spent,
                ))
                degrade_reason = f"tier_reprovision_failed:{type(exc).__name__}"
                degrade_target = fallback
                tier_failed = True
            else:
                carried = carry_state(
                    snapshot, topology=current_topology, agents=new_agents
                )
                carried["tier_downgraded"] = True
                audit.record(AuditEvent(
                    kind="tier_downgrade",
                    from_topology=current_topology,
                    to_topology=current_topology,
                    action="downgrade_tiers",
                    reason=f"reprovisioned:{detail}",
                    tokens=budget.consumed_tokens,
                    cost_usd=budget.consumed_usd,
                    spent_fraction=budget.fraction_spent,
                ))
                new_graph = build_topology_graph(
                    current_topology, llm=llm, budget=budget, audit=audit,
                    checkpointer=checkpointer,
                )
                new_graph.update_state(config, carried)
                graph = new_graph
                next_input = None
                continue
        elif action == GateAction.DEGRADE.value:
            degrade_reason = str(payload.get("reason") or "degrade")
            target = payload.get("to_topology")
            degrade_target = str(target) if target else None
        else:
            audit.record(AuditEvent(
                kind="stop",
                from_topology=current_topology,
                to_topology=None,
                action=str(action),
                reason="unexpected_interrupt_action",
                tokens=budget.consumed_tokens,
                cost_usd=budget.consumed_usd,
                spent_fraction=budget.fraction_spent,
            ))
            return _make_result(
                task=task, initial_topology=topology, final_topology=current_topology,
                snapshot=snapshot, budget=budget, degradations=degradations,
                audit=audit, status_override="budget_exhausted",
            )

        # ── Degradation handling (original DEGRADE or tier-provision fallback) ──
        if len(degradations) >= settings.max_degradations:
            audit.record(AuditEvent(
                kind="stop",
                from_topology=current_topology,
                to_topology=None,
                action="max_degradations",
                reason=f"max_{settings.max_degradations}_degradations_reached",
                tokens=budget.consumed_tokens,
                cost_usd=budget.consumed_usd,
                spent_fraction=budget.fraction_spent,
            ))
            return _make_result(
                task=task, initial_topology=topology, final_topology=current_topology,
                snapshot=snapshot, budget=budget, degradations=degradations,
                audit=audit, status_override="max_degradations",
            )

        if degrade_target is None:
            degrade_target = (
                "linear"
                if budget.fraction_spent >= settings.fast_path_at
                else next_rung(current_topology)
            )
        if degrade_target is None:
            degrade_target = current_topology
        if degrade_target in visited:
            audit.record(AuditEvent(
                kind="stop",
                from_topology=current_topology,
                to_topology=degrade_target,
                action="cycle_detected",
                reason=f"already_visited:{degrade_target}",
                tokens=budget.consumed_tokens,
                cost_usd=budget.consumed_usd,
                spent_fraction=budget.fraction_spent,
            ))
            return _make_result(
                task=task, initial_topology=topology, final_topology=current_topology,
                snapshot=snapshot, budget=budget, degradations=degradations,
                audit=audit, status_override="cycle_detected",
            )

        actual_target, projected, identity_fallback = project_with_fallback(
            snapshot, current_topology, degrade_target,
            visited=visited, budget=budget, audit=audit,
        )
        reason = degrade_reason or "degrade"
        degradations.append(DegradationRecord(
            from_topology=current_topology,
            to_topology=actual_target,
            reason=reason,
            spent_fraction=budget.fraction_spent,
            cost_usd=budget.consumed_usd,
            tokens=budget.consumed_tokens,
            fallback=identity_fallback,
        ))
        audit.record(AuditEvent(
            kind="degradation",
            from_topology=current_topology,
            to_topology=actual_target,
            action="degrade",
            reason=reason + (":identity_fallback" if identity_fallback else ""),
            tokens=budget.consumed_tokens,
            cost_usd=budget.consumed_usd,
            spent_fraction=budget.fraction_spent,
        ))
        if actual_target != current_topology:
            visited.add(actual_target)
        current_topology = actual_target

        if tier_failed:
            # Failed tier re-provisioning degrades one rung; don't retry it there.
            projected["tier_downgraded"] = True
        new_graph = build_topology_graph(
            current_topology, llm=llm, budget=budget, audit=audit,
            checkpointer=checkpointer,
        )
        new_graph.update_state(config, projected)
        graph = new_graph
        next_input = None
