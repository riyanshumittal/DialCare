"""Pydantic request/response models for the Phase 1 API."""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .constants import ALLOWED_KEYS

MAX_TRANSCRIPT_CHARS = 500
MAX_AUDIO_BASE64_CHARS = 14_000_000
AudioFormat = Literal["wav", "flac", "mp3"]


class KeyRequest(BaseModel):
    key: str

    @field_validator("key")
    @classmethod
    def validate_key(cls, value: str) -> str:
        if value not in ALLOWED_KEYS:
            raise ValueError("key must be one of 0-9, *, #")
        return value


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TRANSCRIPT_CHARS)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be blank")
        return cleaned


class AudioSpeechRequest(BaseModel):
    """Caller audio for the Bhashini ASR path (base64, never stored)."""

    audio_base64: str = Field(min_length=4, max_length=MAX_AUDIO_BASE64_CHARS)
    audio_format: AudioFormat = "wav"
    sampling_rate: int = Field(default=16000, ge=8000, le=48000)

    @field_validator("audio_base64")
    @classmethod
    def validate_audio_base64(cls, value: str) -> str:
        raw = value.strip()
        if raw.startswith("data:") and "," in raw:
            raw = raw.split(",", 1)[1]
        raw = re.sub(r"\s+", "", raw)
        if not raw:
            raise ValueError("audio_base64 must not be blank")
        try:
            decoded = base64.b64decode(raw, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("audio_base64 must be valid base64") from exc
        if not decoded:
            raise ValueError("audio must not be empty")
        return raw

    def decoded_audio(self) -> bytes:
        return base64.b64decode(self.audio_base64, validate=True)


class LanguageChoiceOut(BaseModel):
    digit: str
    code: str
    name: str
    native_name: str
    speech_lang: str


class ProviderInfo(BaseModel):
    configured: str
    active: str


class SpeechOut(BaseModel):
    id: str
    text: str
    language: str
    lang_tag: str
    mode: Literal["browser_speech", "audio", "text_only"]
    audio_base64: str | None = None
    audio_mime: str | None = None
    provider: str
    cached: bool = False


class CallSnapshot(BaseModel):
    call_id: str
    state: Literal["language_selection", "listening", "answered", "ended"]
    language: str | None = None
    language_name: str | None = None
    language_native_name: str | None = None
    transcript: str | None = None
    stt_provider: str | None = None
    condition: str | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    response: str | None = None
    speech: SpeechOut | None = None
    current_step: int = 0
    step_count: int = 0
    emergency: bool = False
    guidance_mode: str
    started_at: str
    updated_at: str
    ended_at: str | None = None


class HealthOut(BaseModel):
    status: Literal["ok"] = "ok"
    service: str
    phase: str
    providers: dict[str, ProviderInfo]
    languages: list[LanguageChoiceOut]
    third_language: LanguageChoiceOut
    emergency_numbers: list[str]


class RecentCallOut(BaseModel):
    call_id: str
    started_at: str
    updated_at: str
    ended_at: str | None = None
    state: str
    language: str | None = None
    language_name: str | None = None
    language_native_name: str | None = None
    transcript: str | None = None
    condition: str | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    response: str | None = None
    emergency: bool = False
    guidance_mode: str
    red_flag: str | None = None
    retrieval_score: float | None = None
    grounding_removed: int = 0
    grounding_note: str | None = None
    fallback_reason: str | None = None
    speech_provider: str | None = None


class DashboardCallsOut(BaseModel):
    server_time: str
    providers: dict[str, ProviderInfo]
    calls: list[RecentCallOut]


class DashboardStats(BaseModel):
    active_calls: int
    total_calls: int
    emergency_flags: int
    completed_calls: int


class DashboardOut(BaseModel):
    phase: str
    server_time: str
    providers: dict[str, ProviderInfo]
    stats: DashboardStats
    active_calls: list[CallSnapshot]
    recent_calls: list[RecentCallOut]
