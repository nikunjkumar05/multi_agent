"""Optional Phase 7 FastAPI wrapper (install ``bamas[server]``).

Endpoints: ``POST /execute``, ``GET /audit/{id}``, ``GET /health``.

OSS mode intentionally has **no authentication**.  A startup warning is always
printed because JWTs passed through by an external proxy are not verified here;
do not expose this wrapper publicly without a gateway.
"""
from __future__ import annotations

import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import __version__
from .audit import AuditStore, open_audit_store, run_result_to_dict
from .config import settings
from .estimate import DEFAULT_POOL
from .ilp import ProvisionError
from .llm import (
    LLMClient,
    LLMConfigurationError,
    LLMError,
    LLMRequestError,
    OpenAICompatibleClient,
)
from .runtime import execute_recorded

log = logging.getLogger("bamas.api")

_NO_AUTH_WARNING = (
    "SECURITY: BAMAS OSS API has no authentication and does not verify JWTs; "
    "JWT passthrough is not validated. Bind to localhost or place this service "
    "behind an authenticated gateway before exposing it."
)


class ExecuteRequest(BaseModel):
    task: str = Field(..., min_length=1, description="Plain-English task description")
    budget_usd: float = Field(..., gt=0.0, le=1_000_000.0, description="Budget in USD")
    topology: str | None = Field(
        default=None, description="Optional override: linear|star|feedback|planner_driven"
    )
    band: str | None = Field(default=None, description="Optional policy budget band")
    pool: list[str] | None = Field(
        default=None, description="Optional candidate model list (at least 2 distinct)"
    )
    max_rounds: int = Field(default=4, ge=1, le=32)
    max_tokens: int = Field(default=512, ge=1, le=32768)


def _client_from_env() -> OpenAICompatibleClient:
    client = OpenAICompatibleClient.from_env()
    base = os.getenv("OPENAI_BASE_URL") or settings.openai_base_url
    default_openai = base.strip().rstrip("/") in (
        "https://api.openai.com/v1",
        "https://api.openai.com",
    )
    if not client.api_key and default_openai:
        raise LLMConfigurationError(
            "OpenAI-compatible provider is not configured: set OPENAI_API_KEY, "
            "or OPENAI_BASE_URL for a local endpoint, or inject llm= into create_app()"
        )
    return client


def create_app(
    *,
    llm: LLMClient | None = None,
    store: AuditStore | None = None,
    database_url: str | Path | None = None,
) -> FastAPI:
    """App factory; per-app resources live on ``app.state`` (no module globals)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        active_store = store if store is not None else open_audit_store(database_url)
        app.state.audit_store = active_store
        app.state.llm = llm
        log.warning(_NO_AUTH_WARNING)
        try:
            yield
        finally:
            active_store.close()

    app = FastAPI(
        title="BAMAS — Budget-Aware Multi-Agent System",
        description=(
            "Minimal Phase 7 execution/audit wrapper. OSS mode has no auth; "
            "JWT passthrough is not verified."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    def _llm_for(request: Request) -> LLMClient:
        active = getattr(request.app.state, "llm", None)
        if active is None:
            active = _client_from_env()
            request.app.state.llm = active
        return active

    @app.get("/health")
    async def health(request: Request) -> dict[str, str]:
        active_store: AuditStore = request.app.state.audit_store
        return {
            "status": "ok",
            "version": __version__,
            "storage": active_store.backend,
        }

    @app.post("/execute")
    async def execute(req: ExecuteRequest, request: Request) -> dict[str, Any]:
        active_store: AuditStore = request.app.state.audit_store
        try:
            client = _llm_for(request)
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        try:
            result = await execute_recorded(
                req.task,
                req.budget_usd,
                llm=client,
                store=active_store,
                topology=req.topology,
                band=req.band,
                pool=req.pool if req.pool is not None else list(DEFAULT_POOL),
                max_rounds=req.max_rounds,
                max_tokens=req.max_tokens,
            )
        except (ProvisionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMRequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return run_result_to_dict(result)

    @app.get("/audit/{audit_id}")
    async def get_audit(audit_id: str, request: Request) -> dict[str, Any]:
        active_store: AuditStore = request.app.state.audit_store
        audit = active_store.get_audit(audit_id)
        if audit is None:
            raise HTTPException(status_code=404, detail=f"no audit record for {audit_id!r}")
        return audit

    return app


app = create_app()

if __name__ == "__main__":  # pragma: no cover - optional server entrypoint
    import uvicorn

    host = os.getenv("BAMAS_HOST", "127.0.0.1")
    port = int(os.getenv("BAMAS_PORT", "8000"))
    uvicorn.run("bamas.api:app", host=host, port=port)
