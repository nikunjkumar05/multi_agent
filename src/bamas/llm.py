"""LLM clients: protocol, scripted/mock test doubles, OpenAI-compatible HTTP."""
from __future__ import annotations

import asyncio
import json
import math
import os
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .config import settings

DEFAULT_BASE_URL = "https://api.openai.com/v1"
USER_AGENT = f"bamas/{settings.app_version}"


class LLMError(RuntimeError):
    """Base class for provider/client errors surfaced to CLI/API callers."""


class LLMConfigurationError(LLMError):
    """Invalid client configuration (for example malformed model map JSON)."""


class LLMRequestError(LLMError):
    """Provider request failed; includes HTTP status when available."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    model: str


class LLMClient(Protocol):
    async def acall(
        self, *, model: str, messages: list[dict[str, Any]], max_tokens: int = 512
    ) -> LLMResult:
        ...  # pragma: no cover - protocol


class ScriptedLLM:
    """Returns queued responses in order; records every call.
    Deterministic and offline — use this in ALL tests.
    """

    def __init__(self, responses: list[LLMResult]):
        self._q: deque[LLMResult] = deque(responses)
        self.calls: list[dict[str, Any]] = []

    async def acall(
        self, *, model: str, messages: list[dict[str, Any]], max_tokens: int = 512
    ) -> LLMResult:
        self.calls.append({"model": model, "messages": messages, "max_tokens": max_tokens})
        if not self._q:
            raise RuntimeError("ScriptedLLM: response queue exhausted (test supplied too few)")
        return self._q.popleft()


def scripted(
    text: str,
    model: str = "gpt-4.1-nano",
    tokens_in: int = 100,
    tokens_out: int = 40,
) -> LLMResult:
    """Test helper to build a scripted response with plausible token counts."""
    return LLMResult(text=text, tokens_in=tokens_in, tokens_out=tokens_out, model=model)


class MockLLM:
    """Deterministic offline client for CLI/API demos and tests.

    Replies in the shape each paper topology expects (numbered plan, APPROVED
    critique, etc.) and reports fixed token counts so cost accounting is
    exercised without any network access.
    """

    def __init__(self, *, tokens_in: int = 100, tokens_out: int = 40) -> None:
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def _content_text(messages: Sequence[Mapping[str, Any]]) -> str:
        if not messages:
            return ""
        content = messages[-1].get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "\n".join(parts)
        return str(content)

    def _reply(self, prompt: str, model: str) -> str:
        lowered = prompt.lower()
        if "reply with a short numbered list of steps" in lowered:
            return "1. Analyze the task\n2. Produce the final answer"
        if "reply with approved or revise" in lowered:
            return "APPROVED: mock critic accepts the answer"
        if "synthesize the best final answer" in lowered:
            return "Mock synthesized final answer."
        task = prompt
        if "Task:" in prompt:
            task = prompt.split("Task:", 1)[1].strip().splitlines()[0]
        elif task:
            task = task.splitlines()[0]
        snippet = task.strip()[:80] or "empty task"
        return f"Mock answer ({model}): {snippet}"

    async def acall(
        self, *, model: str, messages: list[dict[str, Any]], max_tokens: int = 512
    ) -> LLMResult:
        self.calls.append({"model": model, "messages": messages, "max_tokens": max_tokens})
        text = self._reply(self._content_text(messages), model)
        return LLMResult(
            text=text,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            model=model,
        )


def _estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def _content_to_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return None


class OpenAICompatibleClient:
    """Minimal async client for ``/v1/chat/completions``-style endpoints.

    Uses only the standard library (``urllib`` inside ``asyncio.to_thread``) so
    the core install needs no provider SDK.  ``model_map`` translates BAMAS pool
    names (e.g. ``deepseek-v3``) to provider model IDs; unmapped names pass
    through unchanged.
    """

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        model_map: Mapping[str, str] | None = None,
        timeout: float = 60.0,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be > 0")
        cleaned = base_url.strip().rstrip("/") or DEFAULT_BASE_URL
        self.endpoint = (
            cleaned if cleaned.endswith("/chat/completions") else cleaned + "/chat/completions"
        )
        self.api_key = api_key.strip()
        self.model_map = {str(k): str(v) for k, v in (model_map or {}).items()}
        self.timeout = float(timeout)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> OpenAICompatibleClient:
        source: Mapping[str, str] = os.environ if env is None else env
        api_key = source.get("OPENAI_API_KEY") or settings.openai_api_key
        base_url = source.get("OPENAI_BASE_URL") or settings.openai_base_url
        timeout_raw = source.get("BAMAS_API_TIMEOUT") or str(settings.openai_timeout_s)
        try:
            timeout = float(timeout_raw)
        except ValueError as exc:
            raise LLMConfigurationError(
                f"invalid BAMAS_API_TIMEOUT value: {timeout_raw!r}"
            ) from exc
        map_raw = source.get("BAMAS_MODEL_MAP") or settings.bamas_model_map
        model_map: dict[str, str] = {}
        if map_raw.strip():
            try:
                parsed = json.loads(map_raw)
            except json.JSONDecodeError as exc:
                raise LLMConfigurationError(
                    "BAMAS_MODEL_MAP must be a JSON object of alias -> provider model"
                ) from exc
            if not isinstance(parsed, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in parsed.items()
            ):
                raise LLMConfigurationError(
                    "BAMAS_MODEL_MAP must be a JSON object mapping strings to strings"
                )
            model_map = dict(parsed)
        return cls(
            api_key=api_key,
            base_url=base_url,
            model_map=model_map,
            timeout=timeout,
        )

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.endpoint, data=data, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
            except Exception:  # noqa: BLE001 - best-effort error body
                detail = ""
            suffix = f": {detail}" if detail else ""
            raise LLMRequestError(
                f"LLM request failed with HTTP {exc.code}{suffix}", status=exc.code
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise LLMRequestError(f"LLM request failed: {reason}") from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMRequestError("LLM endpoint returned non-JSON response") from exc
        if not isinstance(parsed, dict):
            raise LLMRequestError("LLM endpoint returned an unexpected JSON shape")
        return parsed

    async def acall(
        self, *, model: str, messages: list[dict[str, Any]], max_tokens: int = 512
    ) -> LLMResult:
        upstream_model = self.model_map.get(model, model)
        payload: dict[str, Any] = {
            "model": upstream_model,
            "messages": messages,
            "max_tokens": int(max_tokens),
        }
        data = await asyncio.to_thread(self._post, payload)

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMRequestError("LLM response missing choices")
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        content = _content_to_text(message.get("content")) if isinstance(message, dict) else None
        if content is None:
            raise LLMRequestError("LLM response missing assistant message content")

        usage = data.get("usage")
        estimated_in = sum(
            _estimate_tokens(str(item.get("content", "")))
            for item in messages
            if isinstance(item, dict)
        ) or 1
        if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
            tokens_in = max(0, int(usage["prompt_tokens"]))
        else:
            tokens_in = estimated_in
        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
            tokens_out = max(0, int(usage["completion_tokens"]))
        else:
            tokens_out = _estimate_tokens(content)

        response_model = data.get("model")
        return LLMResult(
            text=content,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            model=response_model if isinstance(response_model, str) else upstream_model,
        )


__all__ = [
    "DEFAULT_BASE_URL",
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "LLMRequestError",
    "LLMResult",
    "MockLLM",
    "OpenAICompatibleClient",
    "ScriptedLLM",
    "scripted",
]
