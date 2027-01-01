"""Bhashini ULCA speech adapter tests (no real network calls).

All HTTP traffic goes through ``httpx.MockTransport``. The handler asserts the
documented Pipeline Config + Pipeline Compute request shapes from
https://bhashini.gitbook.io/bhashini-apis/ so any drift from the documented
payloads fails the tests.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.adapters.speech import (
    BHASHINI_PIPELINE_CONFIG_URL,
    BhashiniSTT,
    BhashiniTTS,
    SpeechInputError,
    SpeechUnavailableError,
    build_stt,
    build_tts,
)
from app.config import Settings
from app.main import create_app

ASR_COMPUTE_URL = "https://asr.inference.example.test/v1/compute"
TTS_COMPUTE_URL = "https://tts.inference.example.test/v1/compute"
USER_ID = "bhashini-user-id-123"
ULCA_KEY = "ulca-secret-key-456"
ASR_PIPELINE_ID = "asr-pipeline-789"
TTS_PIPELINE_ID = "tts-pipeline-012"


def _settings(**overrides) -> Settings:
    options = {
        "database_path": Path("unused-adapter-test.db"),
        "stt_provider": "bhashini",
        "tts_provider": "bhashini",
        "bhashini_user_id": USER_ID,
        "bhashini_ulca_api_key": ULCA_KEY,
        "bhashini_asr_pipeline_id": ASR_PIPELINE_ID,
        "bhashini_tts_pipeline_id": TTS_PIPELINE_ID,
        "bhashini_tts_gender": "female",
        "bhashini_timeout_seconds": 2.0,
        "bhashini_max_attempts": 2,
        "bhashini_config_ttl_seconds": 600.0,
    }
    options.update(overrides)
    return Settings(**options)


async def _no_sleep(_: float) -> None:
    return None


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# ---------------------------------------------------------------------------
# Bhashini ASR
# ---------------------------------------------------------------------------


def test_bhashini_asr_uses_documented_pipeline_config_and_compute_flow():
    audio = b"RIFF-fake-wav-audio-bytes"
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append({"url": str(request.url), "headers": request.headers, "body": body})
        if str(request.url) == BHASHINI_PIPELINE_CONFIG_URL:
            assert request.method == "POST"
            assert request.headers["userID"] == USER_ID
            assert request.headers["ulcaApiKey"] == ULCA_KEY
            assert body == {
                "pipelineTasks": [{"taskType": "asr"}],
                "pipelineRequestConfig": {"pipelineId": ASR_PIPELINE_ID},
            }
            return httpx.Response(
                200,
                json={
                    "pipelineResponseConfig": [
                        {
                            "taskType": "tts",
                            "config": [
                                {
                                    "language": {"sourceLanguage": "hi"},
                                    "serviceId": "tts-hi-should-be-ignored",
                                }
                            ],
                        },
                        {
                            "taskType": "asr",
                            "config": [
                                {
                                    "language": {"sourceLanguage": "hi"},
                                    "serviceId": "asr-hi-service",
                                },
                                {
                                    "language": {"sourceLanguage": "en"},
                                    "serviceId": "asr-en-service",
                                },
                            ],
                        },
                    ],
                    "pipelineInferenceAPIEndPoint": {
                        "callbackUrl": ASR_COMPUTE_URL,
                        "inferenceApiKey": {
                            "name": "X-Inference-Key",
                            "value": "asr-inference-secret",
                        },
                    },
                },
            )
        assert str(request.url) == ASR_COMPUTE_URL
        assert request.headers["X-Inference-Key"] == "asr-inference-secret"
        return httpx.Response(
            200,
            json={
                "pipelineResponse": [
                    {"taskType": "tts", "audio": [{"audioContent": "ignored"}]},
                    {
                        "taskType": "asr",
                        "output": [{"source": "  बच्चे का हाथ जल गया है  "}],
                    },
                ]
            },
        )

    adapter = BhashiniSTT(
        _settings(), transport=httpx.MockTransport(handler), sleep=_no_sleep
    )

    first = asyncio.run(
        adapter.transcribe(
            language="hi", audio=audio, audio_format="wav", sampling_rate=16000
        )
    )
    assert first.text == "बच्चे का हाथ जल गया है"
    assert first.language == "hi"
    assert first.provider == "bhashini"

    config_calls = [c for c in calls if c["url"] == BHASHINI_PIPELINE_CONFIG_URL]
    compute_calls = [c for c in calls if c["url"] == ASR_COMPUTE_URL]
    assert len(config_calls) == 1
    assert len(compute_calls) == 1
    compute_body = compute_calls[0]["body"]
    assert compute_body["pipelineTasks"] == [
        {
            "taskType": "asr",
            "config": {
                "language": {"sourceLanguage": "hi"},
                "serviceId": "asr-hi-service",
                "audioFormat": "wav",
                "samplingRate": 16000,
            },
        }
    ]
    assert compute_body["inputData"] == {
        "input": [{"source": None}],
        "audio": [{"audioContent": _b64(audio)}],
    }

    # The same language reuses the cached pipeline config, not the network call.
    asyncio.run(
        adapter.transcribe(
            language="hi", audio=audio + b"2", audio_format="mp3", sampling_rate=8000
        )
    )
    assert len([c for c in calls if c["url"] == BHASHINI_PIPELINE_CONFIG_URL]) == 1
    second_body = [c for c in calls if c["url"] == ASR_COMPUTE_URL][-1]["body"]
    assert second_body["pipelineTasks"][0]["config"]["serviceId"] == "asr-hi-service"
    assert second_body["pipelineTasks"][0]["config"]["audioFormat"] == "mp3"
    assert second_body["pipelineTasks"][0]["config"]["samplingRate"] == 8000

    # A different language selects its own serviceId and fetches its config once.
    english = asyncio.run(
        adapter.transcribe(language="en", audio=audio, audio_format="flac", sampling_rate=22050)
    )
    assert english.language == "en"
    assert len([c for c in calls if c["url"] == BHASHINI_PIPELINE_CONFIG_URL]) == 2
    third_body = [c for c in calls if c["url"] == ASR_COMPUTE_URL][-1]["body"]
    assert third_body["pipelineTasks"][0]["config"] == {
        "language": {"sourceLanguage": "en"},
        "serviceId": "asr-en-service",
        "audioFormat": "flac",
        "samplingRate": 22050,
    }


def test_bhashini_asr_input_validation_never_calls_network():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise AssertionError("network must not be called for invalid input")

    adapter = BhashiniSTT(
        _settings(), transport=httpx.MockTransport(handler), sleep=_no_sleep
    )

    with pytest.raises(SpeechUnavailableError) as missing_audio:
        asyncio.run(adapter.transcribe(language="hi", mock_text="typed text"))
    assert missing_audio.value.code == "bhashini_audio_required"

    with pytest.raises(SpeechInputError):
        asyncio.run(adapter.transcribe(language="hi", audio=b""))
    with pytest.raises(SpeechInputError):
        asyncio.run(adapter.transcribe(language="hi", audio=b"abc", audio_format="ogg"))
    with pytest.raises(SpeechInputError):
        asyncio.run(
            adapter.transcribe(language="hi", audio=b"abc", sampling_rate=7999)
        )
    assert calls == []


# ---------------------------------------------------------------------------
# Bhashini TTS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gender", "expected_service_id"),
    [("female", "tts-hi-female"), ("male", "tts-hi-male")],
)
def test_bhashini_tts_selects_voice_and_returns_audio_payload(gender, expected_service_id):
    audio = b"RIFF-synthesized-bhashini-audio"
    audio_b64 = _b64(audio)
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append({"url": str(request.url), "body": body})
        if str(request.url) == BHASHINI_PIPELINE_CONFIG_URL:
            assert request.headers["userID"] == USER_ID
            assert request.headers["ulcaApiKey"] == ULCA_KEY
            assert body == {
                "pipelineTasks": [{"taskType": "tts"}],
                "pipelineRequestConfig": {"pipelineId": TTS_PIPELINE_ID},
            }
            return httpx.Response(
                200,
                json={
                    "pipelineResponseConfig": [
                        {
                            "taskType": "tts",
                            "config": [
                                {
                                    "language": {"sourceLanguage": "hi"},
                                    "serviceId": "tts-hi-male",
                                    "supportedVoices": ["male"],
                                },
                                {
                                    "language": {"sourceLanguage": "hi"},
                                    "serviceId": "tts-hi-female",
                                    "supportedVoices": ["female", "male"],
                                },
                                {
                                    "language": {"sourceLanguage": "en"},
                                    "serviceId": "tts-en-female",
                                    "supportedVoices": ["female"],
                                },
                            ],
                        }
                    ],
                    "pipelineInferenceAPIEndPoint": {
                        "callbackUrl": TTS_COMPUTE_URL,
                        "inferenceApiKey": {
                            "name": "Authorization",
                            "value": "tts-inference-secret",
                        },
                    },
                },
            )
        assert str(request.url) == TTS_COMPUTE_URL
        assert request.headers["Authorization"] == "tts-inference-secret"
        return httpx.Response(
            200,
            json={
                "pipelineResponse": [
                    {
                        "taskType": "tts",
                        "config": {"audioFormat": "wav", "samplingRate": 22050},
                        "audio": [{"audioContent": audio_b64}],
                    }
                ]
            },
        )

    adapter = BhashiniTTS(
        _settings(bhashini_tts_gender=gender),
        transport=httpx.MockTransport(handler),
        sleep=_no_sleep,
    )
    speech = asyncio.run(
        adapter.synthesize(text="  हाथ को ठंडे पानी से धोएं  ", language="hi", lang_tag="hi-IN")
    )

    assert speech.text == "हाथ को ठंडे पानी से धोएं"
    assert speech.language == "hi"
    assert speech.lang_tag == "hi-IN"
    assert speech.mode == "audio"
    assert speech.audio_base64 == audio_b64
    assert speech.audio_mime == "audio/wav"
    assert speech.provider == "bhashini"
    assert speech.cached is False

    compute_body = [c for c in calls if c["url"] == TTS_COMPUTE_URL][0]["body"]
    assert compute_body["pipelineTasks"] == [
        {
            "taskType": "tts",
            "config": {
                "language": {"sourceLanguage": "hi"},
                "serviceId": expected_service_id,
                "gender": gender,
            },
        }
    ]
    assert compute_body["inputData"] == {
        "input": [{"source": "हाथ को ठंडे पानी से धोएं"}],
        "audio": [{"audioContent": None}],
    }


def test_bhashini_tts_refreshes_config_once_after_compute_auth_failure(caplog):
    audio_b64 = _b64(b"RIFF-fresh-audio")
    config_calls = 0
    inference_keys_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal config_calls
        if str(request.url) == BHASHINI_PIPELINE_CONFIG_URL:
            config_calls += 1
            key = "stale-inference-key" if config_calls == 1 else "fresh-inference-key"
            return httpx.Response(
                200,
                json={
                    "pipelineResponseConfig": [
                        {
                            "taskType": "tts",
                            "config": [
                                {
                                    "language": {"sourceLanguage": "hi"},
                                    "serviceId": "tts-hi",
                                    "supportedVoices": ["female"],
                                }
                            ],
                        }
                    ],
                    "pipelineInferenceAPIEndPoint": {
                        "callbackUrl": TTS_COMPUTE_URL,
                        "inferenceApiKey": {"name": "X-Key", "value": key},
                    },
                },
            )
        assert str(request.url) == TTS_COMPUTE_URL
        key = request.headers["X-Key"]
        inference_keys_seen.append(key)
        if key != "fresh-inference-key":
            return httpx.Response(401, json={"error": "expired"})
        return httpx.Response(
            200,
            json={
                "pipelineResponse": [
                    {
                        "taskType": "tts",
                        "config": {"audioFormat": "wav"},
                        "audio": [{"audioContent": audio_b64}],
                    }
                ]
            },
        )

    caplog.set_level(logging.DEBUG, logger="app.adapters.speech")
    adapter = BhashiniTTS(
        _settings(), transport=httpx.MockTransport(handler), sleep=_no_sleep
    )
    speech = asyncio.run(adapter.synthesize(text="नमस्ते", language="hi", lang_tag="hi-IN"))

    assert speech.audio_base64 == audio_b64
    assert speech.provider == "bhashini"
    assert config_calls == 2
    assert inference_keys_seen == ["stale-inference-key", "fresh-inference-key"]

    # The refreshed endpoint is cached: the next turn does not re-fetch config.
    again = asyncio.run(adapter.synthesize(text="फिर से", language="hi", lang_tag="hi-IN"))
    assert again.audio_base64 == audio_b64
    assert config_calls == 2
    assert inference_keys_seen[-1] == "fresh-inference-key"

    # Secrets, tokens, and text are never written to the logger.
    for secret in (
        USER_ID,
        ULCA_KEY,
        "stale-inference-key",
        "fresh-inference-key",
        "नमस्ते",
        audio_b64,
    ):
        assert secret not in caplog.text


def test_bhashini_fallback_to_mock_when_auth_keeps_failing():
    calls = {"config": 0, "compute": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == BHASHINI_PIPELINE_CONFIG_URL:
            calls["config"] += 1
            return httpx.Response(
                200,
                json={
                    "pipelineResponseConfig": [
                        {
                            "taskType": "tts",
                            "config": [
                                {"language": {"sourceLanguage": "hi"}, "serviceId": "tts-hi"}
                            ],
                        }
                    ],
                    "pipelineInferenceAPIEndPoint": {
                        "callbackUrl": TTS_COMPUTE_URL,
                        "inferenceApiKey": {"name": "X-Key", "value": "always-rejected"},
                    },
                },
            )
        calls["compute"] += 1
        return httpx.Response(401, json={"error": "unauthorized"})

    adapter = build_tts(
        "bhashini",
        _settings(),
        transport=httpx.MockTransport(handler),
        sleep=_no_sleep,
    )
    speech = asyncio.run(adapter.synthesize(text="hello", language="hi", lang_tag="hi-IN"))

    assert adapter.name == "fallback(bhashini->mock-browser-speechSynthesis)"
    assert speech.provider == "mock-browser-speechSynthesis"
    assert speech.mode == "browser_speech"
    assert speech.audio_base64 is None
    assert calls == {"config": 2, "compute": 2}


# ---------------------------------------------------------------------------
# Fallback + configuration + error mapping
# ---------------------------------------------------------------------------


def test_bhashini_unconfigured_falls_back_to_mock_without_network():
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise AssertionError("unconfigured Bhashini must not touch the network")

    settings = _settings(
        bhashini_user_id="",
        bhashini_ulca_api_key="",
        bhashini_asr_pipeline_id="",
        bhashini_tts_pipeline_id="",
    )
    transport = httpx.MockTransport(handler)

    stt = build_stt("bhashini", settings, transport=transport, sleep=_no_sleep)
    tts = build_tts("bhashini", settings, transport=transport, sleep=_no_sleep)
    assert stt.name == "fallback(bhashini->mock-typed)"
    assert tts.name == "fallback(bhashini->mock-browser-speechSynthesis)"

    # Typed text keeps working through the mock fallback.
    transcript = asyncio.run(stt.transcribe(language="hi", mock_text="  मदद चाहिए  "))
    assert transcript.text == "मदद चाहिए"
    assert transcript.provider == "mock-typed"

    # Audio cannot be faked by the mock: it reports a typed-text-only error.
    with pytest.raises(SpeechUnavailableError) as audio_error:
        asyncio.run(stt.transcribe(language="hi", audio=b"RIFF-audio"))
    assert audio_error.value.code == "mock_requires_typed_text"

    speech = asyncio.run(tts.synthesize(text="नमस्ते", language="hi", lang_tag="hi-IN"))
    assert speech.provider == "mock-browser-speechSynthesis"
    assert speech.mode == "browser_speech"

    direct = BhashiniSTT(settings, transport=transport, sleep=_no_sleep)
    with pytest.raises(SpeechUnavailableError) as not_configured:
        asyncio.run(direct.transcribe(language="hi", audio=b"abc"))
    assert not_configured.value.code == "bhashini_not_configured"
    assert "BHASHINI_USER_ID" in str(not_configured.value)
    assert "BHASHINI_ULCA_API_KEY" in str(not_configured.value)
    assert "BHASHINI_ASR_PIPELINE_ID" in str(not_configured.value)

    direct_tts = BhashiniTTS(
        _settings(bhashini_tts_pipeline_id=""),
        transport=transport,
        sleep=_no_sleep,
    )
    with pytest.raises(SpeechUnavailableError) as tts_missing:
        asyncio.run(direct_tts.synthesize(text="hello", language="hi", lang_tag="hi-IN"))
    assert tts_missing.value.code == "bhashini_not_configured"
    assert "BHASHINI_TTS_PIPELINE_ID" in str(tts_missing.value)
    assert calls == []


def test_bhashini_unsupported_language_falls_back_to_mock():
    config_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal config_calls
        assert str(request.url) == BHASHINI_PIPELINE_CONFIG_URL
        config_calls += 1
        return httpx.Response(
            200,
            json={
                "pipelineResponseConfig": [
                    {
                        "taskType": "asr",
                        "config": [
                            {"language": {"sourceLanguage": "hi"}, "serviceId": "asr-hi"}
                        ],
                    },
                    {
                        "taskType": "tts",
                        "config": [
                            {
                                "language": {"sourceLanguage": "hi"},
                                "serviceId": "tts-hi",
                                "supportedVoices": ["female"],
                            }
                        ],
                    },
                ],
                "pipelineInferenceAPIEndPoint": {
                    "callbackURL": ASR_COMPUTE_URL,
                    "inferenceApiKey": {"name": "X-Key", "value": "inference-secret"},
                },
            },
        )

    transport = httpx.MockTransport(handler)
    stt = build_stt("bhashini", _settings(), transport=transport, sleep=_no_sleep)
    tts = build_tts("bhashini", _settings(), transport=transport, sleep=_no_sleep)

    with pytest.raises(SpeechUnavailableError) as unsupported:
        asyncio.run(
            BhashiniSTT(_settings(), transport=transport, sleep=_no_sleep).transcribe(
                language="ta", audio=b"abc"
            )
        )
    assert unsupported.value.code == "bhashini_language_not_supported"

    # In the fallback chain, an unsupported language means mock behaviour.
    typed = asyncio.run(stt.transcribe(language="ta", mock_text="help"))
    assert typed.provider == "mock-typed"

    speech = asyncio.run(tts.synthesize(text="help", language="ta", lang_tag="ta-IN"))
    assert speech.provider == "mock-browser-speechSynthesis"
    assert speech.mode == "browser_speech"
    assert config_calls == 2


def _config_ok(task_type: str = "asr") -> dict:
    service = "asr-hi" if task_type == "asr" else "tts-hi"
    compute_url = ASR_COMPUTE_URL if task_type == "asr" else TTS_COMPUTE_URL
    return {
        "pipelineResponseConfig": [
            {
                "taskType": task_type,
                "config": [
                    {
                        "language": {"sourceLanguage": "hi"},
                        "serviceId": service,
                        "supportedVoices": ["female"],
                    }
                ],
            }
        ],
        "pipelineInferenceAPIEndPoint": {
            "callbackUrl": compute_url,
            "inferenceApiKey": {"name": "X-Key", "value": "inference-secret"},
        },
    }


@pytest.mark.parametrize(
    ("status", "expected_code", "expected_config_attempts"),
    [
        (503, "bhashini_server_error", 2),
        (429, "bhashini_rate_limited", 2),
        (400, "bhashini_rejected", 1),
    ],
)
def test_bhashini_config_http_errors_are_classified(status, expected_code, expected_config_attempts):
    config_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal config_calls
        config_calls += 1
        return httpx.Response(status, json={"error": "failure"})

    adapter = BhashiniSTT(
        _settings(), transport=httpx.MockTransport(handler), sleep=_no_sleep
    )
    with pytest.raises(SpeechUnavailableError) as excinfo:
        asyncio.run(adapter.transcribe(language="hi", audio=b"abc"))
    assert excinfo.value.code == expected_code
    assert config_calls == expected_config_attempts


def test_bhashini_retries_transient_failure_then_succeeds():
    sleeps: list[float] = []
    config_calls = 0
    audio_b64 = _b64(b"RIFF-retry-audio")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal config_calls
        if str(request.url) == BHASHINI_PIPELINE_CONFIG_URL:
            config_calls += 1
            if config_calls == 1:
                return httpx.Response(503, json={"error": "busy"})
            return httpx.Response(200, json=_config_ok("tts"))
        return httpx.Response(
            200,
            json={
                "pipelineResponse": [
                    {
                        "taskType": "tts",
                        "config": {"audioFormat": "wav"},
                        "audio": [{"audioContent": audio_b64}],
                    }
                ]
            },
        )

    async def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    adapter = BhashiniTTS(
        _settings(), transport=httpx.MockTransport(handler), sleep=record_sleep
    )
    speech = asyncio.run(adapter.synthesize(text="hello", language="hi", lang_tag="hi-IN"))

    assert speech.audio_base64 == audio_b64
    assert config_calls == 2
    assert sleeps == [0.25]


def test_bhashini_network_error_and_bad_responses_are_unavailable():
    transport_requests: list[httpx.Request] = []

    def network_error(request: httpx.Request) -> httpx.Response:
        transport_requests.append(request)
        raise httpx.ConnectError("connection refused", request=request)

    adapter = BhashiniSTT(
        _settings(), transport=httpx.MockTransport(network_error), sleep=_no_sleep
    )
    with pytest.raises(SpeechUnavailableError) as unreachable:
        asyncio.run(adapter.transcribe(language="hi", audio=b"abc"))
    assert unreachable.value.code == "bhashini_unreachable"
    assert len(transport_requests) == 2
    assert str(transport_requests[0].url) == BHASHINI_PIPELINE_CONFIG_URL

    def bad_shape(request: httpx.Request) -> httpx.Response:
        if str(request.url) == BHASHINI_PIPELINE_CONFIG_URL:
            return httpx.Response(200, json=_config_ok("asr"))
        return httpx.Response(
            200, json={"pipelineResponse": [{"taskType": "asr", "output": []}]}
        )

    empty = BhashiniSTT(
        _settings(), transport=httpx.MockTransport(bad_shape), sleep=_no_sleep
    )
    with pytest.raises(SpeechInputError):
        asyncio.run(empty.transcribe(language="hi", audio=b"abc"))

    def malformed_audio(request: httpx.Request) -> httpx.Response:
        if str(request.url) == BHASHINI_PIPELINE_CONFIG_URL:
            return httpx.Response(200, json=_config_ok("tts"))
        return httpx.Response(
            200,
            json={
                "pipelineResponse": [
                    {
                        "taskType": "tts",
                        "config": {"audioFormat": "wav"},
                        "audio": [{"audioContent": "!!!not-base64!!!"}],
                    }
                ]
            },
        )

    bad_tts = BhashiniTTS(
        _settings(), transport=httpx.MockTransport(malformed_audio), sleep=_no_sleep
    )
    with pytest.raises(SpeechUnavailableError) as bad_audio:
        asyncio.run(bad_tts.synthesize(text="hello", language="hi", lang_tag="hi-IN"))
    assert bad_audio.value.code == "bhashini_bad_response"


def test_bhashini_falls_back_on_rejected_or_invalid_config_for_typed_text():
    def rejected_config(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": "forbidden"})

    stt = build_stt(
        "bhashini",
        _settings(),
        transport=httpx.MockTransport(rejected_config),
        sleep=_no_sleep,
    )
    transcript = asyncio.run(stt.transcribe(language="hi", mock_text="typed still works"))
    assert transcript.provider == "mock-typed"
    assert transcript.text == "typed still works"

    tts = build_tts(
        "bhashini",
        _settings(),
        transport=httpx.MockTransport(rejected_config),
        sleep=_no_sleep,
    )
    speech = asyncio.run(tts.synthesize(text="typed reply", language="hi", lang_tag="hi-IN"))
    assert speech.provider == "mock-browser-speechSynthesis"


def test_tts_uses_octet_stream_for_unknown_audio_format():
    audio_b64 = _b64(b"RIFF-audio-with-unknown-format")

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == BHASHINI_PIPELINE_CONFIG_URL:
            return httpx.Response(200, json=_config_ok("tts"))
        return httpx.Response(
            200,
            json={
                "pipelineResponse": [
                    {
                        "taskType": "tts",
                        "config": {"audioFormat": "pcm-unknown"},
                        "audio": [{"audioContent": audio_b64}],
                    }
                ]
            },
        )

    adapter = BhashiniTTS(
        _settings(), transport=httpx.MockTransport(handler), sleep=_no_sleep
    )
    speech = asyncio.run(adapter.synthesize(text="hello", language="hi", lang_tag="hi-IN"))
    assert speech.mode == "audio"
    assert speech.audio_mime == "application/octet-stream"


# ---------------------------------------------------------------------------
# API: audio endpoint + Bhashini end-to-end through the call service
# ---------------------------------------------------------------------------


def _start(client) -> dict:
    response = client.post("/api/calls")
    assert response.status_code == 201, response.text
    return response.json()


def _key(client, call_id: str, key: str) -> dict:
    response = client.post(f"/api/calls/{call_id}/key", json={"key": key})
    assert response.status_code == 200, response.text
    return response.json()


def test_audio_endpoint_validation_and_mock_fallback(client):
    call_id = _start(client)["call_id"]
    sample_wav = {"audio_base64": _b64(b"RIFF-fake-wav"), "audio_format": "wav"}

    before_language = client.post(f"/api/calls/{call_id}/audio", json=sample_wav)
    assert before_language.status_code == 409

    _key(client, call_id, "2")

    # Bad bodies are rejected by validation before touching a provider.
    assert (
        client.post(f"/api/calls/{call_id}/audio", json={"audio_base64": "not base64!!"}).status_code
        == 422
    )
    assert client.post(f"/api/calls/{call_id}/audio", json={"audio_base64": ""}).status_code == 422
    assert (
        client.post(
            f"/api/calls/{call_id}/audio",
            json={"audio_base64": _b64(b"abc"), "audio_format": "ogg"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/calls/{call_id}/audio",
            json={"audio_base64": _b64(b"abc"), "sampling_rate": 7999},
        ).status_code
        == 422
    )

    # With mock STT the audio turn gets a safe localized retry prompt, never a fake transcript.
    response = client.post(
        f"/api/calls/{call_id}/audio",
        json={"audio_base64": "data:audio/wav;base64," + _b64(b"RIFF-fake-wav")},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["state"] == "listening"
    assert data["transcript"] is None
    assert data["stt_provider"] is None
    assert data["speech"]["mode"] == "browser_speech"
    assert data["speech"]["provider"] == "mock-browser-speechSynthesis"
    assert "could not hear that clearly" in data["speech"]["text"]
    assert "say your problem again" in data["speech"]["text"]

    call = client.get(f"/api/calls/{call_id}").json()
    assert call["state"] == "listening"
    dashboard = client.get("/api/dashboard").json()
    assert dashboard["active_calls"][0]["call_id"] == call_id
    assert dashboard["active_calls"][0]["transcript"] is None


def test_bhashini_audio_call_end_to_end_through_api(make_client, tmp_path, monkeypatch):
    asr_audio = b"RIFF-recorded-caller-audio"
    reply_audio = b"RIFF-bhashini-voice-reply"
    reply_audio_b64 = _b64(reply_audio)
    recorded: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        url = str(request.url)
        recorded.append({"url": url, "headers": request.headers, "body": body})
        if url == BHASHINI_PIPELINE_CONFIG_URL:
            assert request.headers["userID"] == USER_ID
            assert request.headers["ulcaApiKey"] == ULCA_KEY
            task_type = body["pipelineTasks"][0]["taskType"]
            if task_type == "asr":
                assert body["pipelineRequestConfig"]["pipelineId"] == ASR_PIPELINE_ID
                return httpx.Response(200, json=_config_ok("asr"))
            assert body["pipelineRequestConfig"]["pipelineId"] == TTS_PIPELINE_ID
            return httpx.Response(
                200,
                json={
                    "pipelineResponseConfig": [
                        {
                            "taskType": "tts",
                            "config": [
                                {
                                    "language": {"sourceLanguage": language},
                                    "serviceId": f"tts-{language}",
                                    "supportedVoices": ["female", "male"],
                                }
                                for language in ("hi", "en")
                            ],
                        }
                    ],
                    "pipelineInferenceAPIEndPoint": {
                        "callbackUrl": TTS_COMPUTE_URL,
                        "inferenceApiKey": {"name": "X-Key", "value": "inference-secret"},
                    },
                },
            )

        if url == ASR_COMPUTE_URL:
            assert request.headers["X-Key"] == "inference-secret"
            assert body["inputData"]["audio"][0]["audioContent"] == _b64(asr_audio)
            assert body["pipelineTasks"][0]["config"]["serviceId"] == "asr-hi"
            return httpx.Response(
                200,
                json={
                    "pipelineResponse": [
                        {"taskType": "asr", "output": [{"source": "बच्चे का हाथ जल गया है"}]}
                    ]
                },
            )

        assert url == TTS_COMPUTE_URL
        assert request.headers["X-Key"] == "inference-secret"
        tts_task = body["pipelineTasks"][0]
        assert tts_task["taskType"] == "tts"
        spoken_language = tts_task["config"]["language"]["sourceLanguage"]
        assert spoken_language in ("hi", "en")
        assert tts_task["config"]["serviceId"] == f"tts-{spoken_language}"
        assert tts_task["config"]["gender"] == "female"
        assert body["inputData"]["input"][0]["source"]
        return httpx.Response(
            200,
            json={
                "pipelineResponse": [
                    {
                        "taskType": "tts",
                        "config": {"audioFormat": "wav"},
                        "audio": [{"audioContent": reply_audio_b64}],
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        main_module,
        "build_stt",
        lambda provider, settings: build_stt(
            provider, settings, transport=transport, sleep=_no_sleep
        ),
    )
    monkeypatch.setattr(
        main_module,
        "build_tts",
        lambda provider, settings: build_tts(
            provider, settings, transport=transport, sleep=_no_sleep
        ),
    )

    settings = _settings(
        database_path=tmp_path / "bhashini-flow.db",
        bhashini_tts_gender="female",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["providers"]["stt"]["active"] == "fallback(bhashini->mock-typed)"
        assert (
            health["providers"]["tts"]["active"]
            == "fallback(bhashini->mock-browser-speechSynthesis)"
        )

        first = _start(client)
        call_id = first["call_id"]
        # Greeting uses Bhashini TTS -> audio speech payload.
        assert first["speech"]["mode"] == "audio"
        assert first["speech"]["provider"] == "bhashini"
        assert first["speech"]["audio_base64"] == reply_audio_b64
        assert first["speech"]["audio_mime"] == "audio/wav"
        assert first["speech"]["lang_tag"] == "en-IN"
        assert first["speech"]["cached"] is False

        selected = _key(client, call_id, "1")
        assert selected["state"] == "listening"
        assert selected["language"] == "hi"
        assert selected["speech"]["mode"] == "audio"
        assert selected["speech"]["audio_base64"] == reply_audio_b64
        assert selected["speech"]["provider"] == "bhashini"

        answered_resp = client.post(
            f"/api/calls/{call_id}/audio",
            json={
                "audio_base64": _b64(asr_audio),
                "audio_format": "wav",
                "sampling_rate": 16000,
            },
        )
        assert answered_resp.status_code == 200, answered_resp.text
        answered = answered_resp.json()
        assert answered["state"] == "answered"
        assert answered["language"] == "hi"
        assert answered["transcript"] == "बच्चे का हाथ जल गया है"
        assert answered["stt_provider"] == "bhashini"
        assert answered["speech"]["mode"] == "audio"
        assert answered["speech"]["audio_base64"] == reply_audio_b64
        assert answered["speech"]["audio_mime"] == "audio/wav"
        assert answered["speech"]["provider"] == "bhashini"
        assert answered["response"] == answered["speech"]["text"]
        assert answered["guidance_mode"] == "llm_fallback"
        assert answered["emergency"] is False
        assert "मैं अभी सुरक्षित उत्तर नहीं दे सकता" in answered["speech"]["text"]
        assert "108" in answered["speech"]["text"] and "112" in answered["speech"]["text"]

        # Pressing 2 replays the latest reply through Bhashini TTS with a fresh speech id.
        repeated = _key(client, call_id, "2")
        assert repeated["speech"]["mode"] == "audio"
        assert repeated["speech"]["id"] != answered["speech"]["id"]
        assert repeated["speech"]["text"] == answered["speech"]["text"]
        assert repeated["speech"]["audio_base64"] == reply_audio_b64

        # The caller audio and reply audio were forwarded to Bhashini, never logged.
        # Greeting (en) + language selected (hi) + answer (hi) + repeat (hi) = 4 TTS calls.
        assert len([r for r in recorded if r["url"] == ASR_COMPUTE_URL]) == 1
        assert len([r for r in recorded if r["url"] == TTS_COMPUTE_URL]) == 4
        tts_spoken_languages = [
            r["body"]["pipelineTasks"][0]["config"]["language"]["sourceLanguage"]
            for r in recorded
            if r["url"] == TTS_COMPUTE_URL
        ]
        assert tts_spoken_languages == ["en", "hi", "hi", "hi"]

        conn = __import__("sqlite3").connect(tmp_path / "bhashini-flow.db")
        try:
            for table in ("calls", "call_turns", "call_events"):
                columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
                assert not any("audio" in column.lower() for column in columns)
            stored_turns = conn.execute(
                "SELECT transcript, response FROM call_turns ORDER BY id"
            ).fetchall()
            assert stored_turns[0] == ("बच्चे का हाथ जल गया है", answered["speech"]["text"])
        finally:
            conn.close()
