"""LLM wrapper tests (Ollama and Gemini over httpx.MockTransport, no network).

The wrapper is transport-only: request shapes match the providers' documented
HTTP APIs, failures map to typed errors, and API keys never appear in errors
or logs.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.llm import (
    GeminiLLM,
    LLMResponseError,
    LLMUnavailableError,
    OllamaLLM,
    UnavailableLLM,
    build_llm,
)

OLLAMA_URL = "http://localhost:11434/api/chat"
SECRET_KEY = "gemini-secret-key-should-never-be-logged"


async def _no_sleep(_: float) -> None:
    return None


def _settings(**overrides) -> Settings:
    options: dict = {"database_path": Path("unused-llm-test.db")}
    options.update(overrides)
    return Settings(**options)


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


def test_ollama_request_shape_and_json_parsing():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "url": str(request.url),
                "method": request.method,
                "headers": request.headers,
                "body": json.loads(request.content),
            }
        )
        return httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "message": {"role": "assistant", "content": json.dumps({"ok": True})},
                "done": True,
            },
        )

    llm = OllamaLLM(
        base_url="http://localhost:11434/",
        model="llama3.2:3b",
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(
        llm.generate_json(
            system="SYSTEM RULES", user='{"caller_transcript":"hi"}', max_tokens=300
        )
    )
    assert result == {"ok": True}
    assert llm.name == "ollama:llama3.2:3b"

    assert len(seen) == 1
    request = seen[0]
    assert request["method"] == "POST"
    assert request["url"] == OLLAMA_URL
    assert request["body"] == {
        "model": "llama3.2:3b",
        "stream": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": "SYSTEM RULES"},
            {"role": "user", "content": '{"caller_transcript":"hi"}'},
        ],
        "options": {"temperature": 0, "num_predict": 300},
    }


def test_ollama_strips_markdown_json_fences():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": '```json\n{"condition": "burns", "query": "cool a burn"}\n```'
                }
            },
        )

    llm = OllamaLLM(model="m", transport=httpx.MockTransport(handler))
    result = asyncio.run(llm.generate_json(system="s", user="u"))
    assert result == {"condition": "burns", "query": "cool a burn"}


def test_llm_rejects_non_object_or_invalid_json():
    contents = iter(["not json at all", "[1, 2, 3]"])
    llm = OllamaLLM(
        model="m",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"message": {"content": next(contents)}})
        ),
    )
    for _ in range(2):
        with pytest.raises(LLMResponseError) as excinfo:
            asyncio.run(llm.generate_json(system="s", user="u"))
        assert excinfo.value.code == "llm_invalid_json"


def test_ollama_retries_transient_errors_then_succeeds():
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("connection refused", request=request)
        if attempts == 2:
            return httpx.Response(503, json={"error": "loading model"})
        return httpx.Response(200, json={"message": {"content": '{"ok": 1}'}})

    llm = OllamaLLM(
        model="m",
        max_attempts=3,
        transport=httpx.MockTransport(handler),
        sleep=fake_sleep,
    )
    assert asyncio.run(llm.generate_json(system="s", user="u")) == {"ok": 1}
    assert attempts == 3
    assert sleeps == [0.5, 1.0]


def test_ollama_gives_up_with_typed_error_after_max_attempts():
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("slow model", request=request)

    llm = OllamaLLM(
        model="m",
        max_attempts=2,
        transport=httpx.MockTransport(handler),
        sleep=_no_sleep,
    )
    with pytest.raises(LLMUnavailableError) as excinfo:
        asyncio.run(llm.generate(system="s", user="u"))
    assert attempts == 2
    assert excinfo.value.code == "ollama_timeout"


def test_ollama_retry_exhaustion_reports_last_status_code():
    llm = OllamaLLM(
        model="m",
        max_attempts=2,
        transport=httpx.MockTransport(lambda _: httpx.Response(429, json={})),
        sleep=_no_sleep,
    )
    with pytest.raises(LLMUnavailableError) as excinfo:
        asyncio.run(llm.generate(system="s", user="u"))
    assert excinfo.value.code == "ollama_http_429"


def test_ollama_client_error_is_not_retried():
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404, json={"error": "model not found"})

    llm = OllamaLLM(
        model="missing",
        max_attempts=3,
        transport=httpx.MockTransport(handler),
        sleep=_no_sleep,
    )
    with pytest.raises(LLMUnavailableError) as excinfo:
        asyncio.run(llm.generate(system="s", user="u"))
    assert attempts == 1
    assert excinfo.value.code == "ollama_http_404"


def test_ollama_empty_message_is_a_response_error():
    llm = OllamaLLM(
        model="m",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"done": True})),
    )
    with pytest.raises(LLMResponseError) as excinfo:
        asyncio.run(llm.generate(system="s", user="u"))
    assert excinfo.value.code == "ollama_bad_response"


def test_non_json_http_body_is_a_response_error():
    llm = OllamaLLM(
        model="m",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text="<html>oops</html>")),
    )
    with pytest.raises(LLMResponseError) as excinfo:
        asyncio.run(llm.generate_json(system="s", user="u"))
    assert excinfo.value.code == "ollama_bad_response"


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------


def test_gemini_request_shape_and_response_parsing():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "url": str(request.url),
                "headers": request.headers,
                "body": json.loads(request.content),
            }
        )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": '{"steps": ['},
                                {"text": '], "avoid": []}'},
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    llm = GeminiLLM(
        api_key=SECRET_KEY,
        model="models/gemini-2.5-flash",
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(llm.generate_json(system="SYSTEM", user="USER", max_tokens=50))
    assert result == {"steps": [], "avoid": []}
    assert llm.name == "gemini:gemini-2.5-flash"

    request = seen[0]
    assert request["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent"
    )
    assert request["headers"]["x-goog-api-key"] == SECRET_KEY
    assert request["body"] == {
        "systemInstruction": {"parts": [{"text": "SYSTEM"}]},
        "contents": [{"role": "user", "parts": [{"text": "USER"}]}],
        "generationConfig": {
            "maxOutputTokens": 50,
            "responseMimeType": "application/json",
        },
    }
    # Gemini 3.x deprecates sampling parameters; never send them.
    generation_config = request["body"]["generationConfig"]
    for deprecated in ("temperature", "topP", "top_p", "topK", "top_k"):
        assert deprecated not in generation_config


def test_gemini_ignores_thought_parts_and_thought_signature():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "text": "internal reasoning that is not JSON",
                                    "thought": True,
                                },
                                {
                                    "text": '{"condition": "burns", "query": "cool a burn"}',
                                    "thoughtSignature": "opaque-signature",
                                },
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    llm = GeminiLLM(
        api_key=SECRET_KEY,
        model="gemini-3.5-flash-lite",
        transport=httpx.MockTransport(handler),
    )
    result = asyncio.run(llm.generate_json(system="s", user="u"))
    assert result == {"condition": "burns", "query": "cool a burn"}


def test_gemini_blocked_or_empty_response_raises_without_leaking_key(caplog):
    responses = iter(
        [
            httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}),
            httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": "  "}]}}]}
            ),
            httpx.Response(500, json={"error": {"message": f"bad key {SECRET_KEY}"}}),
        ]
    )

    llm = GeminiLLM(
        api_key=SECRET_KEY,
        model="gemini-2.5-flash",
        max_attempts=1,
        transport=httpx.MockTransport(lambda _: next(responses)),
        sleep=_no_sleep,
    )
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMResponseError) as blocked:
            asyncio.run(llm.generate(system="s", user="u"))
        assert blocked.value.code == "gemini_blocked"

        with pytest.raises(LLMResponseError) as empty:
            asyncio.run(llm.generate(system="s", user="u"))
        assert empty.value.code == "gemini_empty_response"

        with pytest.raises(LLMUnavailableError) as failed:
            asyncio.run(llm.generate(system="s", user="u"))
        assert failed.value.code == "gemini_http_500"

    assert SECRET_KEY not in str(blocked.value)
    assert SECRET_KEY not in str(empty.value)
    assert SECRET_KEY not in str(failed.value)
    assert SECRET_KEY not in caplog.text
    assert all(
        SECRET_KEY not in record.getMessage() for record in caplog.records
    )


# ---------------------------------------------------------------------------
# build_llm wiring
# ---------------------------------------------------------------------------


def test_build_llm_none_is_disabled_and_raises_typed_error():
    llm = build_llm("none", _settings())
    assert isinstance(llm, UnavailableLLM)
    assert llm.name == "disabled"
    with pytest.raises(LLMUnavailableError) as excinfo:
        asyncio.run(llm.generate(system="s", user="u"))
    assert excinfo.value.code == "llm_disabled"


def test_build_llm_ollama_uses_base_url_and_model():
    llm = build_llm(
        "Ollama",
        _settings(
            llm_model="qwen2.5:3b",
            llm_base_url="http://127.0.0.1:11434/",
            llm_timeout_seconds=5.0,
            llm_max_attempts=3,
        ),
    )
    assert isinstance(llm, OllamaLLM)
    assert llm.name == "ollama:qwen2.5:3b"


def test_build_llm_gemini_without_key_is_unconfigured_safe_fallback():
    llm = build_llm(
        "gemini",
        _settings(llm_model="gemini-2.5-flash", llm_api_key="   "),
    )
    assert isinstance(llm, UnavailableLLM)
    assert llm.name == "gemini:gemini-2.5-flash(unconfigured)"
    with pytest.raises(LLMUnavailableError) as excinfo:
        asyncio.run(llm.generate(system="s", user="u"))
    assert excinfo.value.code == "llm_not_configured"


def test_build_llm_gemini_with_key_builds_client():
    llm = build_llm(
        "gemini",
        _settings(llm_model="gemini-2.5-flash", llm_api_key=SECRET_KEY),
        transport=httpx.MockTransport(lambda _: httpx.Response(500)),
        sleep=_no_sleep,
    )
    assert isinstance(llm, GeminiLLM)
    assert llm.name == "gemini:gemini-2.5-flash"
    assert SECRET_KEY not in repr(llm)
    assert SECRET_KEY not in str(llm)


def test_build_llm_rejects_invalid_provider_and_missing_model():
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        build_llm("mystery", _settings())
    with pytest.raises(ValueError, match="LLM_MODEL"):
        build_llm("ollama", _settings(llm_model=""))
    with pytest.raises(ValueError, match="LLM_MODEL"):
        build_llm("gemini", _settings(llm_model=""))
