"""Phase 7 — offline mock and OpenAI-compatible provider adapter."""
from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from typing import Any, Self

import pytest

from bamas.llm import (
    LLMConfigurationError,
    LLMRequestError,
    MockLLM,
    OpenAICompatibleClient,
)


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


@pytest.mark.asyncio
async def test_mock_llm_matches_topology_prompt_shapes() -> None:
    llm = MockLLM(tokens_in=123, tokens_out=45)
    plan = await llm.acall(
        model="deepseek-v3",
        messages=[
            {
                "role": "user",
                "content": "Task:\nSolve 17 * 23\nReply with a short numbered list of steps.",
            }
        ],
    )
    assert plan.text.startswith("1. ")
    assert "\n2. " in plan.text
    assert (plan.tokens_in, plan.tokens_out, plan.model) == (123, 45, "deepseek-v3")

    critique = await llm.acall(
        model="deepseek-v3",
        messages=[
            {
                "role": "user",
                "content": "Task:\nx\nReview strictly. Reply with APPROVED or REVISE: <reason>.",
            }
        ],
    )
    assert critique.text.startswith("APPROVED")

    synth = await llm.acall(
        model="gpt-4.1-nano",
        messages=[
            {
                "role": "user",
                "content": "Task:\nx\n\nCandidates:\n- a: 1\n\nSynthesize the best final answer.",
            }
        ],
    )
    assert synth.text == "Mock synthesized final answer."

    answer = await llm.acall(
        model="gpt-4.1-nano",
        messages=[{"role": "user", "content": "Task:\nWrite a Python function\nSolve it."}],
    )
    assert "Write a Python function" in answer.text
    assert len(llm.calls) == 4


@pytest.mark.asyncio
async def test_openai_compatible_client_maps_model_and_parses_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads((request.data or b"{}").decode("utf-8"))
        return _FakeResponse(
            {
                "model": "provider/deepseek-chat",
                "choices": [{"message": {"role": "assistant", "content": "hello back"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        api_key="sk-test",
        base_url="https://example.test/v1/",
        model_map={"deepseek-v3": "provider/deepseek-chat"},
        timeout=12.5,
    )
    result = await client.acall(
        model="deepseek-v3",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
    )
    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["timeout"] == 12.5
    headers = {k.lower(): v for k, v in captured["headers"].items()}
    assert headers["authorization"] == "Bearer sk-test"
    assert headers["content-type"] == "application/json"
    assert headers["user-agent"] == "bamas/0.1.0"
    assert captured["body"] == {
        "model": "provider/deepseek-chat",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 64,
    }
    assert result.text == "hello back"
    assert (result.tokens_in, result.tokens_out) == (11, 7)
    assert result.model == "provider/deepseek-chat"


@pytest.mark.asyncio
async def test_openai_client_falls_back_to_estimated_tokens_and_handles_list_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        return _FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": [{"type": "text", "text": "hello world"}],
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient(base_url="https://local.test/v1/chat/completions")
    result = await client.acall(
        model="gpt-4.1-nano",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert result.text == "hello world"
    assert result.tokens_in == 1
    assert result.tokens_out == 3  # ceil(len("hello world") / 4)
    assert result.model == "gpt-4.1-nano"


@pytest.mark.asyncio
async def test_openai_client_maps_http_error_to_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(request: urllib.request.Request, timeout: float) -> Any:
        raise urllib.error.HTTPError(
            request.full_url,
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"error":"bad key"}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient(api_key="bad", base_url="https://example.test/v1")
    with pytest.raises(LLMRequestError) as exc_info:
        await client.acall(model="gpt-4.1-nano", messages=[{"role": "user", "content": "hi"}])
    assert exc_info.value.status == 401
    assert "HTTP 401" in str(exc_info.value)
    assert "bad key" in str(exc_info.value)


@pytest.mark.asyncio
async def test_openai_client_rejects_bad_network_and_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_urlopen(request: urllib.request.Request, timeout: float) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    client = OpenAICompatibleClient(base_url="https://example.test/v1")
    with pytest.raises(LLMRequestError, match="connection refused"):
        await client.acall(model="gpt-4.1-nano", messages=[{"role": "user", "content": "hi"}])

    def bad_shape(request: urllib.request.Request, timeout: float) -> _FakeResponse:
        return _FakeResponse({"choices": []})

    monkeypatch.setattr(urllib.request, "urlopen", bad_shape)
    with pytest.raises(LLMRequestError, match="missing choices"):
        await client.acall(model="gpt-4.1-nano", messages=[{"role": "user", "content": "hi"}])


def test_openai_client_from_env_parses_config_and_rejects_invalid() -> None:
    client = OpenAICompatibleClient.from_env(
        {
            "OPENAI_API_KEY": "sk-env",
            "OPENAI_BASE_URL": "https://gateway.example/v1",
            "BAMAS_API_TIMEOUT": "9.5",
            "BAMAS_MODEL_MAP": '{"deepseek-v3": "deepseek-chat"}',
        }
    )
    assert client.api_key == "sk-env"
    assert client.endpoint == "https://gateway.example/v1/chat/completions"
    assert client.timeout == 9.5
    assert client.model_map == {"deepseek-v3": "deepseek-chat"}

    with pytest.raises(LLMConfigurationError, match="BAMAS_MODEL_MAP"):
        OpenAICompatibleClient.from_env({"BAMAS_MODEL_MAP": "not-json"})
    with pytest.raises(LLMConfigurationError, match="mapping strings to strings"):
        OpenAICompatibleClient.from_env({"BAMAS_MODEL_MAP": '{"deepseek-v3": 3}'})
    with pytest.raises(LLMConfigurationError, match="BAMAS_API_TIMEOUT"):
        OpenAICompatibleClient.from_env({"BAMAS_API_TIMEOUT": "soon"})
    with pytest.raises(ValueError, match="timeout"):
        OpenAICompatibleClient(timeout=0)
