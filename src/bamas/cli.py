"""Phase 7 CLI: ``bamas estimate``, ``bamas run``, ``bamas report``.

Run with ``python -m bamas.cli ...`` or the installed ``bamas`` console script.
All commands are offline-safe with ``--mock``; no network is used by estimate
or report.  ``run --stream-events`` emits audit events as newline-delimited JSON
on stdout while execution is in progress.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TextIO

from . import __version__

if TYPE_CHECKING:
    from .llm import LLMClient, OpenAICompatibleClient
    from .models import AuditEvent, RunResult

BAND_CHOICES = ("healthy", "tier_downgrade", "structural", "structural_degrade", "critical")
TOPOLOGY_CHOICES = ("linear", "star", "feedback", "planner_driven")
DEFAULT_POOL_TEXT = "deepseek-v3,gpt-4.1-nano"


def _configure_utf8_streams() -> None:
    """Best-effort: force stdout/stderr to UTF-8 so Unicode output (em-dashes,
    curly quotes, etc.) never raises UnicodeEncodeError on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _parse_pool(raw: str) -> list[str]:
    pool = [item.strip() for item in raw.split(",") if item.strip()]
    if len(set(pool)) < 2:
        raise ValueError("--pool must list at least 2 distinct models")
    return list(dict.fromkeys(pool))


def _add_policy_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--pool",
        default=DEFAULT_POOL_TEXT,
        help="comma-separated candidate models (default: deepseek-v3,gpt-4.1-nano)",
    )
    parser.add_argument("--t-out", type=int, default=500, help="estimated output tokens (default 500)")
    parser.add_argument(
        "--slots-per-model", type=int, default=3, help="max ILP instances per model"
    )
    parser.add_argument(
        "--policy-path",
        default=None,
        help="policy checkpoint path (default artifacts/policy.json; trains synthetic fallback if absent)",
    )
    parser.add_argument(
        "--topology",
        choices=TOPOLOGY_CHOICES,
        default=None,
        help="force a topology instead of consulting the policy",
    )
    parser.add_argument("--band", choices=BAND_CHOICES, default=None, help="policy budget band")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bamas",
        description="BAMAS budget-aware multi-agent CLI (estimate, run, report).",
    )
    parser.add_argument("--version", action="version", version=f"bamas {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    estimate = sub.add_parser(
        "estimate", help="dry-run: topology, tiers, estimated cost, headroom, risk"
    )
    estimate.add_argument("task", help="task description")
    estimate.add_argument("--budget", type=float, required=True, help="budget in USD")
    _add_policy_args(estimate)
    estimate.add_argument("--json", dest="as_json", action="store_true", help="JSON output")
    estimate.set_defaults(func=_cmd_estimate)

    run = sub.add_parser(
        "run", help="execute a task, persist audit + trace, print result"
    )
    run.add_argument("task", help="task description")
    run.add_argument("--budget", type=float, required=True, help="budget in USD")
    _add_policy_args(run)
    run.add_argument("--max-tokens", type=int, default=512, help="max output tokens per call")
    run.add_argument("--max-rounds", type=int, default=4, help="feedback max rounds")
    run.add_argument(
        "--mock",
        action="store_true",
        help="use the deterministic offline MockLLM (no API calls)",
    )
    run.add_argument(
        "--db",
        default=None,
        help="SQLite path/URL or Postgres URL (default: DATABASE_URL or sqlite:///./bamas.db)",
    )
    run.add_argument("--json", dest="as_json", action="store_true", help="print result as JSON")
    run.add_argument(
        "--stream-events",
        action="store_true",
        help="emit audit events as live NDJSON lines on stdout",
    )
    run.set_defaults(func=_cmd_run)

    report = sub.add_parser(
        "report", help="show the latest (or requested) run's cost/degradations/audit trace"
    )
    report.add_argument("--audit-id", default=None, help="specific audit id (default: latest run)")
    report.add_argument(
        "--db",
        default=None,
        help="SQLite path/URL or Postgres URL (default: DATABASE_URL or sqlite:///./bamas.db)",
    )
    report.add_argument("--json", dest="as_json", action="store_true", help="JSON output")
    report.set_defaults(func=_cmd_report)
    return parser


def _print_estimate_human(estimate: dict[str, Any]) -> None:
    print(f"Topology: {estimate['topology']}")
    print("Provisioned tiers:")
    for tier in estimate["tiers"]:
        print(
            f"  - {tier['tier']} {tier['model']} x{tier['instances']} "
            f"(weight={tier['tier_weight']:g}, est/call=${tier['est_call_cost_usd']:.6f})"
        )
    roles = " ".join(f"{a['role']}={a['model']}" for a in estimate["agents"])
    print(f"Roles: {roles}")
    print(f"Estimated allocation cost: ${estimate['estimated_cost_usd']:.6f}")
    print(f"Budget: ${estimate['budget_usd']:.6f}")
    print(
        f"Headroom: ${estimate['headroom_usd']:.6f} "
        f"({estimate['budget_headroom_pct']:.2f}%)"
    )
    print(f"Risk: {estimate['risk_level']}")
    if estimate.get("budget_warning"):
        print(f"Warning: {estimate['budget_warning']}")
    print(
        f"Scope: {estimate['estimate_scope']} "
        f"(prices {estimate['price_table_date']}, arena {estimate['arena_snapshot']})"
    )


def _cmd_estimate(args: argparse.Namespace) -> int:
    from .estimate import estimate_task

    est = estimate_task(
        args.task,
        args.budget,
        topology=args.topology,
        pool=_parse_pool(args.pool),
        t_out=args.t_out,
        slots_per_model=args.slots_per_model,
        policy_path=args.policy_path,
        band=args.band,
    )
    if args.as_json:
        print(json.dumps(est, indent=2, default=str))
    else:
        _print_estimate_human(est)
    return 0


def _live_client() -> OpenAICompatibleClient:
    from .config import settings
    from .llm import LLMConfigurationError, OpenAICompatibleClient

    client = OpenAICompatibleClient.from_env()
    configured_base = os.getenv("OPENAI_BASE_URL") or settings.openai_base_url
    default_openai = configured_base.strip().rstrip("/") in (
        "https://api.openai.com/v1",
        "https://api.openai.com",
    )
    if not client.api_key and default_openai:
        raise LLMConfigurationError(
            "OPENAI_API_KEY is not set; set it, point OPENAI_BASE_URL at a local "
            "OpenAI-compatible endpoint, or pass --mock"
        )
    return client


def _print_run_human(result: RunResult, *, file: TextIO | None = None) -> None:
    output = sys.stdout if file is None else file

    def p(*args: object) -> None:
        print(*args, file=output)

    final_topology = result.final_topology or result.topology
    p(f"Audit ID: {result.audit_id}")
    p(f"Status: {result.status}")
    p(f"Topology: {result.topology} -> {final_topology}")
    p(f"Cost: ${result.total_cost_usd:.6f} | Tokens: {result.total_tokens}")
    p(f"Final answer: {result.final_answer}")
    p(f"Steps ({len(result.steps)}):")
    for step in result.steps:
        out = step.output.replace("\n", " ")
        if len(out) > 140:
            out = out[:137] + "..."
        p(
            f"  [{step.index}] {step.kind}/{step.role} {step.agent} "
            f"in={step.tokens_in} out={step.tokens_out} ${step.cost_usd:.6f} | {out}"
        )
    p(f"Degradations ({len(result.degradations)}):")
    for deg in result.degradations:
        p(
            f"  - {deg.from_topology} -> {deg.to_topology}: {deg.reason} "
            f"at {deg.spent_fraction * 100:.1f}% (${deg.cost_usd:.6f}, {deg.tokens} tok)"
        )
    p(f"Audit trace ({len(result.audit_events)} events):")
    for event in result.audit_events:
        p(
            f"  - {event.kind}: {event.from_topology} -> {event.to_topology or '-'} | "
            f"{event.action} | {event.reason} | {event.spent_fraction * 100:.1f}% | "
            f"${event.cost_usd:.6f}"
        )


def _cmd_run(args: argparse.Namespace) -> int:
    from .audit import event_to_dict, open_audit_store, run_result_to_dict
    from .llm import MockLLM
    from .runtime import execute_recorded

    pool = _parse_pool(args.pool)
    llm: LLMClient = MockLLM() if args.mock else _live_client()
    store = open_audit_store(args.db)
    audit_id = uuid.uuid4().hex
    stream_events = bool(args.stream_events)

    def on_event(event: AuditEvent) -> None:
        if stream_events:
            payload: dict[str, Any] = {
                "type": "audit_event",
                "audit_id": audit_id,
                **event_to_dict(event),
            }
            print(json.dumps(payload, default=str), flush=True)

    try:
        result = asyncio.run(
            execute_recorded(
                args.task,
                args.budget,
                llm=llm,
                store=store,
                audit_id=audit_id,
                topology=args.topology,
                pool=pool,
                t_out=args.t_out,
                max_tokens=args.max_tokens,
                max_rounds=args.max_rounds,
                slots_per_model=args.slots_per_model,
                policy_path=args.policy_path,
                band=args.band,
                on_event=on_event if stream_events else None,
            )
        )
    finally:
        store.close()

    if args.as_json:
        payload = run_result_to_dict(result)
        if stream_events:
            payload = {"type": "result", **payload}
            print(json.dumps(payload, default=str))
        else:
            print(json.dumps(payload, indent=2, default=str))
    elif stream_events:
        _print_run_human(result, file=sys.stderr)
    else:
        _print_run_human(result)
    return 0


def _print_report_human(audit: dict[str, Any]) -> None:
    run = audit["run"]
    events = audit["events"]
    final_topology = run.get("final_topology") or run.get("topology") or "-"
    print(f"Audit ID: {audit['audit_id']}")
    print(f"Task: {run.get('task', '')}")
    print(f"Status: {run.get('status', '')}")
    if run.get("error"):
        print(f"Error: {run['error']}")
    print(f"Topology: {run.get('topology') or '-'} -> {final_topology}")
    budget = float(run.get("budget_usd") or 0.0)
    cost = float(run.get("total_cost_usd") or 0.0)
    pct = 100.0 * cost / budget if budget > 0 else 0.0
    print(
        f"Cost: ${cost:.6f} of ${budget:.6f} ({pct:.1f}%) | "
        f"Tokens: {run.get('total_tokens', 0)}"
    )
    print(f"Final answer: {run.get('final_answer', '')}")
    degradations = run.get("degradations") or []
    print(f"Degradations ({len(degradations)}):")
    for deg in degradations:
        print(
            f"  - {deg.get('from_topology')} -> {deg.get('to_topology')}: "
            f"{deg.get('reason')} at {float(deg.get('spent_fraction', 0.0)) * 100:.1f}% "
            f"(${float(deg.get('cost_usd', 0.0)):.6f}, {deg.get('tokens', 0)} tok)"
        )
    print(f"Audit events ({len(events)}):")
    for event in events:
        print(
            f"  #{event.get('seq', '?')} {event.get('kind')}: "
            f"{event.get('from_topology')} -> {event.get('to_topology') or '-'} | "
            f"{event.get('action')} | {event.get('reason')} | "
            f"{float(event.get('spent_fraction', 0.0)) * 100:.1f}% | "
            f"${float(event.get('cost_usd', 0.0)):.6f}"
        )


def _cmd_report(args: argparse.Namespace) -> int:
    from .audit import open_audit_store

    store = open_audit_store(args.db)
    try:
        if args.audit_id:
            audit = store.get_audit(args.audit_id)
        else:
            latest = store.latest_run()
            audit = store.get_audit(str(latest["audit_id"])) if latest else None
    finally:
        store.close()
    if audit is None:
        target = f"audit id {args.audit_id!r}" if args.audit_id else "any recorded run"
        print(f"error: no run found for {target}", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(audit, indent=2, default=str))
    else:
        _print_report_human(audit)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_streams()
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary returns clean exit code
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover - module entrypoint
    raise SystemExit(main())
