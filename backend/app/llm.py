"""LLM provider wrapper (Ollama and Gemini) over plain HTTP.

No vendor SDK is required. The wrapper only handles transport and JSON
parsing; prompts, transcript handling, and grounding checks live in
``app.guidance`` and ``app.pipeline``.

Providers (``LLM_PROVIDER``):
* ``none``   - disabled; every call raises ``LLMUnavailableError`` and the call
               pipeline uses its safe localized fallback.
* ``ollama`` - local Ollama server, ``POST {LLM_BASE_URL}/api/chat`` with
               ``stream: false`` and ``format: "json"``.
* ``gemini`` - Google Gemini API, ``POST /v1beta/models/{model}:generateContent``
               with the key in the ``x-goog-api-key`` header.

Secrets (``LLM_API_KEY``), caller transcripts, prompts, and model output are
never logged. Only safe error codes and HTTP statuses are logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx

from .config import DEFAULT_OLLAMA_BASE_URL, Settings

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_RETRYABLE_STATUSES = frozenset({408, 425, 429})
_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*|\s*```\s*$")


class LLMError(RuntimeError):
    """Base class for recoverable LLM failures."""

    def __init__(self, message: str, *, code: str = "llm_error") -> None:
        super().__init__(message)
        self.code = code


class LLMUnavailableError(LLMError):
    """Provider is disabled, unconfigured, rate-limited, or failing."""


class LLMResponseError(LLMError):
    """Provider answered, but the response was blocked, empty, or not JSON."""


def _strip_json_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_RE.sub("", cleaned).strip()
    return cleaned


class LLMClient(ABC):
    name: str = "llm"

    @abstractmethod
    async def generate(self, *, system: str, user: str, max_tokens: int = 900) -> str:
        """Return the raw text content of one model reply."""

    async def generate_json(
        self, *, system: str, user: str, max_tokens: int = 900
    ) -> dict[str, Any]:
        """Return one JSON object from the model, or raise ``LLMResponseError``."""

        text = await self.generate(system=system, user=user, max_tokens=max_tokens)
        try:
            data = json.loads(_strip_json_fence(text))
        except (TypeError, ValueError) as exc:
            raise LLMResponseError(
                "LLM returned text that is not valid JSON.", code="llm_invalid_json"
            ) from exc
        if not isinstance(data, dict):
            raise LLMResponseError(
                "LLM JSON response must be an object.", code="llm_invalid_json"
            )
        return data


async def _sleep_default(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def _post_json(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    max_attempts: int,
    transport: httpx.AsyncBaseTransport | None,
    sleep: Callable[[float], Any],
    provider: str,
) -> dict[str, Any]:
    last_code = f"{provider}_unreachable"
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            async with httpx.AsyncClient(
                timeout=timeout_seconds, transport=transport
            ) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException:
            last_code = f"{provider}_timeout"
        except httpx.TransportError:
            last_code = f"{provider}_unreachable"
        else:
            status = response.status_code
            if 200 <= status < 300:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise LLMResponseError(
                        "LLM returned a non-JSON HTTP response.",
                        code=f"{provider}_bad_response",
                    ) from exc
                if not isinstance(data, dict):
                    raise LLMResponseError(
                        "LLM returned an unexpected HTTP response.",
                        code=f"{provider}_bad_response",
                    )
                return data
            if status in _RETRYABLE_STATUSES or status >= 500:
                last_code = f"{provider}_http_{status}"
            else:
                raise LLMUnavailableError(
                    f"LLM request was rejected (HTTP {status}).",
                    code=f"{provider}_http_{status}",
                )
        if attempt < max_attempts:
            logger.warning(
                "LLM provider %s attempt %d failed (%s); retrying.",
                provider,
                attempt,
                last_code,
            )
            await sleep(0.5 * (2 ** (attempt - 1)))
    raise LLMUnavailableError(
        f"LLM provider {provider} is unavailable.", code=last_code
    )


class OllamaLLM(LLMClient):
    """Local Ollama chat endpoint returning JSON."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str,
        timeout_seconds: float = 30.0,
        max_attempts: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Any] | None = None,
    ) -> None:
        self._url = base_url.rstrip("/") + "/api/chat"
        self._model = model
        self._timeout = timeout_seconds
        self._max_attempts = max_attempts
        self._transport = transport
        self._sleep = sleep or _sleep_default
        self.name = f"ollama:{model}"

    async def generate(self, *, system: str, user: str, max_tokens: int = 900) -> str:
        payload = {
            "model": self._model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": 0, "num_predict": int(max_tokens)},
        }
        data = await _post_json(
            self._url,
            headers={"Content-Type": "application/json"},
            payload=payload,
            timeout_seconds=self._timeout,
            max_attempts=self._max_attempts,
            transport=self._transport,
            sleep=self._sleep,
            provider="ollama",
        )
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError(
                "Ollama response contained no message content.",
                code="ollama_bad_response",
            )
        return content


class GeminiLLM(LLMClient):
    """Google Gemini generateContent endpoint returning JSON."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        max_attempts: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Any] | None = None,
    ) -> None:
        model_id = model.strip()
        if model_id.startswith("models/"):
            model_id = model_id[len("models/") :]
        self._model_id = model_id
        self._api_key = api_key
        self._url = f"{GEMINI_API_BASE}/{quote(model_id, safe='-._~')}:generateContent"
        self._timeout = timeout_seconds
        self._max_attempts = max_attempts
        self._transport = transport
        self._sleep = sleep or _sleep_default
        self.name = f"gemini:{model_id}"

    async def generate(self, *, system: str, user: str, max_tokens: int = 900) -> str:
        # Gemini 3.x (e.g. gemini-3.5-flash-lite) deprecates sampling parameters
        # temperature / topP / topK; omit them rather than sending ignored or
        # eventually rejected fields.
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "maxOutputTokens": int(max_tokens),
                "responseMimeType": "application/json",
            },
        }
        data = await _post_json(
            self._url,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
            payload=payload,
            timeout_seconds=self._timeout,
            max_attempts=self._max_attempts,
            transport=self._transport,
            sleep=self._sleep,
            provider="gemini",
        )
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LLMResponseError(
                "Gemini response was blocked or contained no candidates.",
                code="gemini_blocked",
            )
        first = candidates[0]
        content = first.get("content") if isinstance(first, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        texts: list[str] = []
        if isinstance(parts, list):
            for part in parts:
                if not isinstance(part, dict):
                    continue
                # Thinking models may return internal thought parts alongside the
                # answer. They are not model output and must not be concatenated
                # into the JSON body. ``thoughtSignature`` metadata is ignored.
                if part.get("thought") is True:
                    continue
                if isinstance(part.get("text"), str):
                    texts.append(part["text"])
        joined = "".join(texts).strip()
        if not joined:
            raise LLMResponseError(
                "Gemini response contained no text.", code="gemini_empty_response"
            )
        return joined


class UnavailableLLM(LLMClient):
    """Placeholder for disabled or unconfigured LLM access (safe fallback)."""

    def __init__(self, name: str, *, code: str, message: str) -> None:
        self.name = name
        self._code = code
        self._message = message

    async def generate(self, *, system: str, user: str, max_tokens: int = 900) -> str:
        raise LLMUnavailableError(self._message, code=self._code)


def build_llm(
    provider: str,
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Callable[[float], Any] | None = None,
) -> LLMClient:
    name = (provider or "none").strip().lower()
    if name in ("", "none", "disabled"):
        return UnavailableLLM(
            "disabled", code="llm_disabled", message="LLM guidance is disabled."
        )
    if name == "ollama":
        model = settings.llm_model.strip()
        if not model:
            raise ValueError("LLM_MODEL is required when LLM_PROVIDER is 'ollama'.")
        return OllamaLLM(
            base_url=settings.llm_base_url.strip() or DEFAULT_OLLAMA_BASE_URL,
            model=model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_attempts=settings.llm_max_attempts,
            transport=transport,
            sleep=sleep,
        )
    if name == "gemini":
        model = settings.llm_model.strip()
        if not model:
            raise ValueError("LLM_MODEL is required when LLM_PROVIDER is 'gemini'.")
        api_key = settings.llm_api_key.strip()
        if not api_key:
            return UnavailableLLM(
                f"gemini:{model}(unconfigured)",
                code="llm_not_configured",
                message="Gemini API key is not configured.",
            )
        return GeminiLLM(
            api_key=api_key,
            model=model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_attempts=settings.llm_max_attempts,
            transport=transport,
            sleep=sleep,
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Use 'none', 'ollama', or 'gemini'."
    )
