"""Shared recorded-execution helper for the Phase 7 CLI and HTTP API."""
from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from pathlib import Path

from .audit import AuditLog, AuditStore, EventCallback
from .budget import BudgetBand
from .estimate import DEFAULT_POOL
from .execute import run_task
from .llm import LLMClient
from .models import RunResult
from .rl.policy import Policy

log = logging.getLogger(__name__)


async def execute_recorded(
    task: str,
    budget_usd: float,
    *,
    llm: LLMClient,
    store: AuditStore,
    audit_id: str | None = None,
    topology: str | None = None,
    pool: Sequence[str] = DEFAULT_POOL,
    t_out: int = 500,
    max_tokens: int = 512,
    max_rounds: int = 4,
    slots_per_model: int = 3,
    price_table: dict[str, tuple[float, float]] | None = None,
    policy: Policy | None = None,
    policy_path: str | Path | None = None,
    band: str | BudgetBand | None = None,
    on_event: EventCallback | None = None,
) -> RunResult:
    """Create a run row, execute with live event persistence, then finalize it.

    ``AuditLog.record`` writes each event immediately, so ``GET /audit/{id}`` and
    ``bamas report`` can inspect progress even if execution later fails.  On an
    exception the run row is marked ``failed`` with the exception summary.
    """
    run_id = audit_id or uuid.uuid4().hex
    store.create_run(run_id, task, budget_usd, topology=topology or "")
    audit = AuditLog(run_id=run_id, store=store, on_event=on_event)
    try:
        result = await run_task(
            task,
            budget_usd,
            llm=llm,
            topology=topology,
            pool=pool,
            t_out=t_out,
            max_tokens=max_tokens,
            max_rounds=max_rounds,
            slots_per_model=slots_per_model,
            price_table=price_table,
            policy=policy,
            policy_path=policy_path,
            band=band,
            audit=audit,
        )
    except Exception as exc:
        try:
            store.fail_run(run_id, f"{type(exc).__name__}: {exc}")
        except Exception:
            log.exception("failed to mark run %s as failed", run_id)
        raise
    store.finish_run(run_id, result)
    return result


__all__ = ["execute_recorded"]
