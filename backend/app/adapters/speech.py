"""Speech adapter boundary.

Two provider families live behind the STT/TTS interfaces:

* Mock: typed text in (``mock-typed``) and browser ``speechSynthesis`` out
  (``mock-browser-speechSynthesis``). No audio leaves the backend.
* Bhashini ULCA: real Pipeline Config + Pipeline Compute calls following the
  official docs at https://bhashini.gitbook.io/bhashini-apis/ :
    1. ``POST https://meity-auth.ulcacontrib.org/ulca/apis/v0/model/getModelsPipeline``
       with ``userID`` and ``ulcaApiKey`` headers. The response supplies the
       per-language ``serviceId`` and the ``pipelineInferenceAPIEndPoint``
       (``callbackUrl`` + ``inferenceApiKey`` name/value for auth).
    2. ``POST`` the task payload to that ``callbackUrl`` with the returned
       auth header.
  Selecting ``bhashini`` wraps it in a fallback chain: if credentials are
  missing, the language is unsupported, or the network/provider fails, the
  mock adapter handles the turn instead. Typed text therefore still works
  while Bhashini is configured, and phrase replies fall back to browser voice.

Bhashini credentials and tokens are never logged. Only safe error codes and
HTTP statuses are logged.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from ..config import Settings

logger = logging.getLogger(__name__)

BHASHINI_PIPELINE_CONFIG_URL = (
    "https://meity-auth.ulcacontrib.org/ulca/apis/v0/model/getModelsPipeline"
)
_BHASHINI_AUDIO_FORMATS = frozenset({"wav", "flac", "mp3"})
_AUDIO_MIME_BY_FORMAT = {
    "wav": "audio/wav",
    "flac": "audio/flac",
    "mp3": "audio/mpeg",
    "ogg": "audio/ogg",
    "webm": "audio/webm",
}


class SpeechError(RuntimeError):
    """Base class for recoverable speech adapter failures."""


class SpeechUnavailableError(SpeechError):
    """Provider is missing, rate-limited, or temporarily failing."""

    def __init__(self, message: str, *, code: str = "speech_unavailable") -> None:
        super().__init__(message)
        self.code = code


class SpeechInputError(SpeechError):
    """The caller's input could not be used (for example, empty audio/text)."""


@dataclass
class TranscriptResult:
    text: str
    language: str
    provider: str


@dataclass
class SynthesizedSpeech:
    text: str
    language: str
    lang_tag: str
    mode: str = "browser_speech"
    audio_base64: str | None = None
    audio_mime: str | None = None
    provider: str = "mock-browser-speechSynthesis"
    cached: bool = False


class STTAdapter(ABC):
    name: str = "base-stt"

    @abstractmethod
    async def transcribe(
        self,
        *,
        language: str,
        mock_text: str | None = None,
        audio: bytes | None = None,
        audio_format: str = "wav",
        sampling_rate: int = 16000,
    ) -> TranscriptResult:
        """Return a transcript for one caller turn."""


class TTSAdapter(ABC):
    name: str = "base-tts"

    @abstractmethod
    async def synthesize(
        self,
        *,
        text: str,
        language: str,
        lang_tag: str,
    ) -> SynthesizedSpeech:
        """Turn bot text into something the frontend can play."""


# ---------------------------------------------------------------------------
# Mock adapters
# ---------------------------------------------------------------------------


class MockSTT(STTAdapter):
    """Typed-text stand-in for speech recognition."""

    name = "mock-typed"

    async def transcribe(
        self,
        *,
        language: str,
        mock_text: str | None = None,
        audio: bytes | None = None,
        audio_format: str = "wav",
        sampling_rate: int = 16000,
    ) -> TranscriptResult:
        if mock_text is None:
            # Never pretend recorded audio was transcribed by the mock.
            raise SpeechUnavailableError(
                "Mock STT accepts typed text only; recorded audio needs STT_PROVIDER=bhashini.",
                code="mock_requires_typed_text",
            )
        cleaned = mock_text.strip()
        if not cleaned:
            raise SpeechInputError("No speech text was provided.")
        return TranscriptResult(text=cleaned, language=language, provider=self.name)


class MockTTS(TTSAdapter):
    """Frontend playback stand-in: the browser's speechSynthesis speaks the text."""

    name = "mock-browser-speechSynthesis"

    async def synthesize(
        self,
        *,
        text: str,
        language: str,
        lang_tag: str,
    ) -> SynthesizedSpeech:
        cleaned = text.strip()
        if not cleaned:
            raise SpeechError("Cannot synthesize empty text.")
        return SynthesizedSpeech(
            text=cleaned,
            language=language,
            lang_tag=lang_tag,
            mode="browser_speech",
            audio_base64=None,
            audio_mime=None,
            provider=self.name,
            cached=False,
        )


# ---------------------------------------------------------------------------
# Bhashini ULCA pipeline helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BhashiniEndpoint:
    callback_url: str
    auth_name: str
    auth_value: str
    service_id: str


def _bad_bhashini_response(operation: str) -> SpeechUnavailableError:
    return SpeechUnavailableError(
        f"Bhashini {operation} returned an unexpected response.",
        code="bhashini_bad_response",
    )


class _BhashiniClient:
    """Two-step ULCA flow shared by the ASR and TTS adapters.

    One instance belongs to one adapter/task type. Pipeline Config results are
    cached in-process per (language, voice) and refreshed automatically if the
    compute endpoint reports an auth failure.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        task_type: str,
        pipeline_id: str,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._task_type = task_type
        self._pipeline_id = pipeline_id
        self._transport = transport
        self._sleep = sleep or asyncio.sleep
        self._cache: dict[tuple[str, str], tuple[float, _BhashiniEndpoint]] = {}

    def _missing_settings(self) -> list[str]:
        missing: list[str] = []
        if not self._settings.bhashini_user_id:
            missing.append("BHASHINI_USER_ID")
        if not self._settings.bhashini_ulca_api_key:
            missing.append("BHASHINI_ULCA_API_KEY")
        if not self._pipeline_id:
            missing.append(
                "BHASHINI_ASR_PIPELINE_ID"
                if self._task_type == "asr"
                else "BHASHINI_TTS_PIPELINE_ID"
            )
        return missing

    def _ensure_configured(self) -> None:
        missing = self._missing_settings()
        if missing:
            raise SpeechUnavailableError(
                "Bhashini is not configured; missing " + ", ".join(missing) + ".",
                code="bhashini_not_configured",
            )

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=self._settings.bhashini_timeout_seconds,
            transport=self._transport,
        )

    async def _post_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        *,
        payload: dict[str, Any],
        headers: dict[str, str],
        operation: str,
    ) -> dict[str, Any]:
        attempts = max(1, self._settings.bhashini_max_attempts)
        for attempt in range(attempts):
            try:
                response = await client.post(url, json=payload, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt + 1 < attempts:
                    await self._sleep(0.25 * (2**attempt))
                    continue
                raise SpeechUnavailableError(
                    f"Bhashini {operation} request failed (network error).",
                    code="bhashini_unreachable",
                ) from exc

            status = response.status_code
            if status in (401, 403):
                raise SpeechUnavailableError(
                    f"Bhashini {operation} authentication failed (HTTP {status}).",
                    code="bhashini_auth_failed",
                )
            if status in (408, 425, 429) or status >= 500:
                if attempt + 1 < attempts:
                    await self._sleep(0.25 * (2**attempt))
                    continue
                if status == 429:
                    code = "bhashini_rate_limited"
                elif status >= 500:
                    code = "bhashini_server_error"
                else:
                    code = "bhashini_unreachable"
                raise SpeechUnavailableError(
                    f"Bhashini {operation} failed after {attempts} attempt(s) (HTTP {status}).",
                    code=code,
                )
            if status >= 400:
                raise SpeechUnavailableError(
                    f"Bhashini {operation} was rejected (HTTP {status}).",
                    code="bhashini_rejected",
                )
            try:
                data = response.json()
            except ValueError as exc:
                raise _bad_bhashini_response(operation) from exc
            if not isinstance(data, dict):
                raise _bad_bhashini_response(operation)
            return data

        raise SpeechUnavailableError(  # pragma: no cover - loop always returns/raises
            f"Bhashini {operation} failed.",
            code="bhashini_server_error",
        )

    def _select_service_id(
        self,
        data: dict[str, Any],
        *,
        language: str,
        gender: str | None,
    ) -> str:
        entries = data.get("pipelineResponseConfig")
        if not isinstance(entries, list):
            raise _bad_bhashini_response("pipeline config")

        matching: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("taskType") or "").lower() != self._task_type:
                continue
            configs = entry.get("config")
            if not isinstance(configs, list):
                continue
            for item in configs:
                if not isinstance(item, dict):
                    continue
                lang_cfg = item.get("language")
                if not isinstance(lang_cfg, dict):
                    continue
                if str(lang_cfg.get("sourceLanguage") or "").lower() == language.lower():
                    matching.append(item)

        if not matching:
            raise SpeechUnavailableError(
                f"Bhashini {self._task_type.upper()} does not support language '{language}' "
                "for the configured pipeline.",
                code="bhashini_language_not_supported",
            )

        usable = [
            item for item in matching if str(item.get("serviceId") or "").strip()
        ]
        if not usable:
            raise _bad_bhashini_response("pipeline config")

        chosen = usable[0]
        if self._task_type == "tts" and gender:
            for item in usable:
                voices = item.get("supportedVoices", item.get("supportedVoice"))
                if isinstance(voices, str):
                    voices = [voices]
                if isinstance(voices, list) and any(
                    str(voice).strip().lower() == gender for voice in voices
                ):
                    chosen = item
                    break
        return str(chosen["serviceId"]).strip()

    def _parse_endpoint(
        self,
        data: dict[str, Any],
        *,
        language: str,
        gender: str | None,
    ) -> _BhashiniEndpoint:
        endpoint = data.get("pipelineInferenceAPIEndPoint")
        if not isinstance(endpoint, dict):
            # The docs page spells this key with a trailing "EnfPoint" in one
            # place; accept both to stay compatible with the documented shape.
            endpoint = data.get("pipelineInferenceAPIEnfPoint")
        if not isinstance(endpoint, dict):
            raise _bad_bhashini_response("pipeline config")

        callback_url = str(
            endpoint.get("callbackUrl") or endpoint.get("callbackURL") or ""
        ).strip()
        if not callback_url.startswith(("http://", "https://")):
            raise _bad_bhashini_response("pipeline config")

        api_key = endpoint.get("inferenceApiKey")
        if not isinstance(api_key, dict):
            raise _bad_bhashini_response("pipeline config")
        auth_name = str(api_key.get("name") or "").strip()
        auth_value = str(api_key.get("value") or "").strip()
        if (
            not auth_name
            or not auth_value
            or "\r" in auth_name
            or "\n" in auth_name
            or "\r" in auth_value
            or "\n" in auth_value
        ):
            raise _bad_bhashini_response("pipeline config")

        service_id = self._select_service_id(data, language=language, gender=gender)
        return _BhashiniEndpoint(
            callback_url=callback_url,
            auth_name=auth_name,
            auth_value=auth_value,
            service_id=service_id,
        )

    async def _fetch_endpoint(
        self,
        client: httpx.AsyncClient,
        *,
        language: str,
        gender: str | None,
    ) -> _BhashiniEndpoint:
        payload = {
            "pipelineTasks": [{"taskType": self._task_type}],
            "pipelineRequestConfig": {"pipelineId": self._pipeline_id},
        }
        headers = {
            "userID": self._settings.bhashini_user_id,
            "ulcaApiKey": self._settings.bhashini_ulca_api_key,
            "Accept": "application/json",
        }
        data = await self._post_json(
            client,
            BHASHINI_PIPELINE_CONFIG_URL,
            payload=payload,
            headers=headers,
            operation="pipeline config",
        )
        return self._parse_endpoint(data, language=language, gender=gender)

    @staticmethod
    def _cache_key(language: str, gender: str | None) -> tuple[str, str]:
        return (language.lower(), (gender or "").lower())

    def _store_endpoint(
        self, key: tuple[str, str], endpoint: _BhashiniEndpoint
    ) -> None:
        ttl = self._settings.bhashini_config_ttl_seconds
        if ttl > 0:
            self._cache[key] = (time.monotonic() + ttl, endpoint)

    async def _get_endpoint(
        self,
        client: httpx.AsyncClient,
        *,
        cache_key: tuple[str, str],
        language: str,
        gender: str | None,
    ) -> _BhashiniEndpoint:
        cached = self._cache.get(cache_key)
        if cached is not None:
            expires_at, endpoint = cached
            if expires_at > time.monotonic():
                return endpoint
            self._cache.pop(cache_key, None)
        endpoint = await self._fetch_endpoint(client, language=language, gender=gender)
        self._store_endpoint(cache_key, endpoint)
        return endpoint

    async def compute(
        self,
        *,
        language: str,
        gender: str | None,
        build_payload: Callable[[_BhashiniEndpoint], dict[str, Any]],
    ) -> dict[str, Any]:
        self._ensure_configured()
        cache_key = self._cache_key(language, gender)
        async with self._new_client() as client:
            endpoint = await self._get_endpoint(
                client, cache_key=cache_key, language=language, gender=gender
            )
            for attempt in range(2):
                headers = {
                    endpoint.auth_name: endpoint.auth_value,
                    "Accept": "application/json",
                }
                try:
                    return await self._post_json(
                        client,
                        endpoint.callback_url,
                        payload=build_payload(endpoint),
                        headers=headers,
                        operation="pipeline compute",
                    )
                except SpeechUnavailableError as exc:
                    if exc.code == "bhashini_auth_failed" and attempt == 0:
                        # Inference keys can rotate; refresh the config once.
                        self._cache.pop(cache_key, None)
                        endpoint = await self._fetch_endpoint(
                            client, language=language, gender=gender
                        )
                        self._store_endpoint(cache_key, endpoint)
                        logger.info(
                            "Refreshed Bhashini pipeline config for %s after auth failure.",
                            self._task_type,
                        )
                        continue
                    raise
        raise SpeechUnavailableError(  # pragma: no cover
            "Bhashini pipeline compute failed.",
            code="bhashini_bad_response",
        )


# ---------------------------------------------------------------------------
# Bhashini adapters
# ---------------------------------------------------------------------------


class BhashiniSTT(STTAdapter):
    """ULCA ASR: base64 audio -> transcript, using the two-step documented flow."""

    name = "bhashini"

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._client = _BhashiniClient(
            settings,
            task_type="asr",
            pipeline_id=settings.bhashini_asr_pipeline_id,
            transport=transport,
            sleep=sleep,
        )

    async def transcribe(
        self,
        *,
        language: str,
        mock_text: str | None = None,
        audio: bytes | None = None,
        audio_format: str = "wav",
        sampling_rate: int = 16000,
    ) -> TranscriptResult:
        if audio is None:
            raise SpeechUnavailableError(
                "Bhashini ASR needs recorded audio; use the audio endpoint or the mock typed path.",
                code="bhashini_audio_required",
            )
        if not audio:
            raise SpeechInputError("Audio must not be empty.")
        fmt = (audio_format or "").strip().lower()
        if fmt not in _BHASHINI_AUDIO_FORMATS:
            raise SpeechInputError("Bhashini ASR supports wav, flac, or mp3 audio.")
        if sampling_rate < 8000:
            raise SpeechInputError("Audio sampling rate must be at least 8000 Hz.")

        audio_b64 = base64.b64encode(audio).decode("ascii")

        def build_payload(endpoint: _BhashiniEndpoint) -> dict[str, Any]:
            return {
                "pipelineTasks": [
                    {
                        "taskType": "asr",
                        "config": {
                            "language": {"sourceLanguage": language},
                            "serviceId": endpoint.service_id,
                            "audioFormat": fmt,
                            "samplingRate": sampling_rate,
                        },
                    }
                ],
                "inputData": {
                    "input": [{"source": None}],
                    "audio": [{"audioContent": audio_b64}],
                },
            }

        data = await self._client.compute(
            language=language, gender=None, build_payload=build_payload
        )
        text = _parse_asr_transcript(data)
        return TranscriptResult(text=text, language=language, provider=self.name)


class BhashiniTTS(TTSAdapter):
    """ULCA TTS: text -> base64 audio the browser can play directly."""

    name = "bhashini"

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._client = _BhashiniClient(
            settings,
            task_type="tts",
            pipeline_id=settings.bhashini_tts_pipeline_id,
            transport=transport,
            sleep=sleep,
        )

    async def synthesize(
        self,
        *,
        text: str,
        language: str,
        lang_tag: str,
    ) -> SynthesizedSpeech:
        cleaned = text.strip()
        if not cleaned:
            raise SpeechError("Cannot synthesize empty text.")
        gender = self._settings.bhashini_tts_gender

        def build_payload(endpoint: _BhashiniEndpoint) -> dict[str, Any]:
            return {
                "pipelineTasks": [
                    {
                        "taskType": "tts",
                        "config": {
                            "language": {"sourceLanguage": language},
                            "serviceId": endpoint.service_id,
                            "gender": gender,
                        },
                    }
                ],
                "inputData": {
                    "input": [{"source": cleaned}],
                    "audio": [{"audioContent": None}],
                },
            }

        data = await self._client.compute(
            language=language, gender=gender, build_payload=build_payload
        )
        audio_b64, audio_mime = _parse_tts_audio(data)
        return SynthesizedSpeech(
            text=cleaned,
            language=language,
            lang_tag=lang_tag,
            mode="audio",
            audio_base64=audio_b64,
            audio_mime=audio_mime,
            provider=self.name,
            cached=False,
        )


def _parse_asr_transcript(data: dict[str, Any]) -> str:
    responses = data.get("pipelineResponse")
    if not isinstance(responses, list):
        raise _bad_bhashini_response("ASR")
    task = next(
        (
            item
            for item in responses
            if isinstance(item, dict)
            and str(item.get("taskType") or "").lower() == "asr"
        ),
        None,
    )
    if task is None:
        raise _bad_bhashini_response("ASR")
    output = task.get("output")
    if not isinstance(output, list):
        raise _bad_bhashini_response("ASR")
    for item in output:
        if not isinstance(item, dict):
            continue
        source = item.get("source")
        if isinstance(source, str) and source.strip():
            return source.strip()
    raise SpeechInputError(
        "Speech recognition returned no text. Please say it again."
    )


def _parse_tts_audio(data: dict[str, Any]) -> tuple[str, str]:
    responses = data.get("pipelineResponse")
    if not isinstance(responses, list):
        raise _bad_bhashini_response("TTS")
    task = next(
        (
            item
            for item in responses
            if isinstance(item, dict)
            and str(item.get("taskType") or "").lower() == "tts"
        ),
        None,
    )
    if task is None:
        raise _bad_bhashini_response("TTS")
    audio = task.get("audio")
    if not isinstance(audio, list) or not audio:
        raise _bad_bhashini_response("TTS")
    first = audio[0]
    raw = first.get("audioContent") if isinstance(first, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        raise _bad_bhashini_response("TTS")
    compact = "".join(raw.split())
    try:
        base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise _bad_bhashini_response("TTS") from exc

    config = task.get("config")
    fmt = "wav"
    if isinstance(config, dict):
        fmt = str(config.get("audioFormat") or "wav").strip().lower()
    mime = _AUDIO_MIME_BY_FORMAT.get(fmt, "application/octet-stream")
    return compact, mime


# ---------------------------------------------------------------------------
# Fallback wrappers
# ---------------------------------------------------------------------------


class FallbackSTT(STTAdapter):
    def __init__(self, primary: STTAdapter, fallback: STTAdapter) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = f"fallback({primary.name}->{fallback.name})"

    async def transcribe(
        self,
        *,
        language: str,
        mock_text: str | None = None,
        audio: bytes | None = None,
        audio_format: str = "wav",
        sampling_rate: int = 16000,
    ) -> TranscriptResult:
        try:
            return await self.primary.transcribe(
                language=language,
                mock_text=mock_text,
                audio=audio,
                audio_format=audio_format,
                sampling_rate=sampling_rate,
            )
        except SpeechUnavailableError as exc:
            logger.warning(
                "STT provider %s unavailable (%s); using %s",
                self.primary.name,
                exc.code,
                self.fallback.name,
            )
            return await self.fallback.transcribe(
                language=language,
                mock_text=mock_text,
                audio=audio,
                audio_format=audio_format,
                sampling_rate=sampling_rate,
            )


class FallbackTTS(TTSAdapter):
    def __init__(self, primary: TTSAdapter, fallback: TTSAdapter) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = f"fallback({primary.name}->{fallback.name})"

    async def synthesize(
        self,
        *,
        text: str,
        language: str,
        lang_tag: str,
    ) -> SynthesizedSpeech:
        try:
            return await self.primary.synthesize(text=text, language=language, lang_tag=lang_tag)
        except SpeechUnavailableError as exc:
            logger.warning(
                "TTS provider %s unavailable (%s); using %s",
                self.primary.name,
                exc.code,
                self.fallback.name,
            )
            return await self.fallback.synthesize(
                text=text, language=language, lang_tag=lang_tag
            )


def build_stt(
    provider: str,
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Callable[[float], Any] | None = None,
) -> STTAdapter:
    name = (provider or "mock").strip().lower()
    if name == "mock":
        return MockSTT()
    if name == "bhashini":
        return FallbackSTT(
            BhashiniSTT(settings, transport=transport, sleep=sleep), MockSTT()
        )
    raise ValueError(f"Unsupported STT_PROVIDER '{provider}'. Use 'mock' or 'bhashini'.")


def build_tts(
    provider: str,
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Callable[[float], Any] | None = None,
) -> TTSAdapter:
    name = (provider or "mock").strip().lower()
    if name == "mock":
        return MockTTS()
    if name == "bhashini":
        return FallbackTTS(
            BhashiniTTS(settings, transport=transport, sleep=sleep), MockTTS()
        )
    raise ValueError(f"Unsupported TTS_PROVIDER '{provider}'. Use 'mock' or 'bhashini'.")
