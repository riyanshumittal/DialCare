"""Call session state machine and orchestration for FirstAid Voice.

The service owns in-memory sessions, talks to the speech adapters and the
guidance pipeline, and writes every meaningful state change to SQLite. It
never logs raw text to the Python logger: transcripts can contain personal
details and belong only in the local, documented SQLite log fields.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .adapters.speech import (
    STTAdapter,
    SpeechInputError,
    SpeechUnavailableError,
    SynthesizedSpeech,
    TTSAdapter,
)
from .config import Settings
from .constants import (
    ALLOWED_KEYS,
    EMERGENCY_NUMBERS,
    GUIDANCE_MODE_NONE,
    GUIDANCE_MODE_SERVICE_FALLBACK,
    GUIDANCE_MODE_STT_RETRY,
    CallState,
)
from .db import CallLogStore
from .errors import CallNotFoundError, CallStateError, InvalidKeyError
from .i18n import LanguageCatalog, LanguagePack
from .pipeline import GuidancePipeline
from .schemas import (
    CallSnapshot,
    DashboardCallsOut,
    DashboardOut,
    DashboardStats,
    HealthOut,
    LanguageChoiceOut,
    ProviderInfo,
    RecentCallOut,
    SpeechOut,
)

logger = logging.getLogger(__name__)

MAX_REMEMBERED_ENDED_SESSIONS = 100


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class CallSession:
    id: str
    state: str
    started_at: str
    updated_at: str
    ended_at: str | None = None
    language: str | None = None
    transcript: str | None = None
    stt_provider: str | None = None
    condition: str | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    answer_steps: list[str] = field(default_factory=list)
    current_step: int = 0
    response: str | None = None
    emergency: bool = False
    guidance_mode: str = GUIDANCE_MODE_NONE
    red_flag: str | None = None
    retrieval_score: float | None = None
    grounding_removed: int = 0
    grounding_note: str | None = None
    fallback_reason: str | None = None
    tts_provider: str | None = None
    last_speech: SynthesizedSpeech | None = None
    turn_seq: int = 0
    revision: int = 0


@dataclass(frozen=True)
class _KeyPlan:
    text: str
    speech_language: str
    event_type: str
    event_data: dict[str, Any] = field(default_factory=dict)


class CallService:
    def __init__(
        self,
        *,
        settings: Settings,
        catalog: LanguageCatalog,
        store: CallLogStore,
        stt: STTAdapter,
        tts: TTSAdapter,
        pipeline: GuidancePipeline,
    ) -> None:
        self._settings = settings
        self._catalog = catalog
        self._store = store
        self._stt = stt
        self._tts = tts
        self._pipeline = pipeline
        self._sessions: dict[str, CallSession] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Read APIs
    # ------------------------------------------------------------------

    def health(self) -> HealthOut:
        choices = [LanguageChoiceOut(**item) for item in self._catalog.choice_list()]
        third = next(choice for choice in choices if choice.digit == "3")
        return HealthOut(
            service=self._settings.service_name,
            phase=self._settings.phase,
            providers=self._providers(),
            languages=choices,
            third_language=third,
            emergency_numbers=list(EMERGENCY_NUMBERS),
        )

    def get_call(self, call_id: str) -> CallSnapshot:
        with self._lock:
            return self._snapshot(self._require_session(call_id))

    def dashboard(self) -> DashboardOut:
        with self._lock:
            active = sorted(
                (s for s in self._sessions.values() if s.state != CallState.ENDED),
                key=lambda s: s.updated_at,
                reverse=True,
            )
            active_calls = [self._snapshot(session) for session in active]

        db_stats = self._store.stats()
        recent_calls = self._recent_calls(self._settings.dashboard_recent_limit)

        return DashboardOut(
            phase=self._settings.phase,
            server_time=utc_now(),
            providers=self._providers(),
            stats=DashboardStats(
                active_calls=len(active_calls),
                total_calls=db_stats["total_calls"],
                emergency_flags=db_stats["emergency_flags"],
                completed_calls=db_stats["completed_calls"],
            ),
            active_calls=active_calls,
            recent_calls=recent_calls,
        )

    def dashboard_calls(self, limit: int = 20) -> DashboardCallsOut:
        """Read-only history of the most recent calls, newest first."""
        return DashboardCallsOut(
            server_time=utc_now(),
            providers=self._providers(),
            calls=self._recent_calls(limit),
        )

    def _recent_calls(self, limit: int) -> list[RecentCallOut]:
        rows = self._store.recent_calls(limit=limit)
        calls: list[RecentCallOut] = []
        for row in rows:
            pack = self._catalog.get_pack(row["language"]) if row["language"] else None
            calls.append(
                RecentCallOut(
                    call_id=row["id"],
                    started_at=row["started_at"],
                    updated_at=row["updated_at"],
                    ended_at=row["ended_at"],
                    state=row["state"],
                    language=row["language"],
                    language_name=pack.name if pack else None,
                    language_native_name=pack.native_name if pack else None,
                    transcript=row["transcript"],
                    condition=row["condition"],
                    sources=row["sources"],
                    response=row["response"],
                    emergency=row["emergency"],
                    guidance_mode=row["guidance_mode"],
                    red_flag=row.get("red_flag"),
                    retrieval_score=row.get("retrieval_score"),
                    grounding_removed=row.get("grounding_removed") or 0,
                    grounding_note=row.get("grounding_note"),
                    fallback_reason=row.get("fallback_reason"),
                    speech_provider=row.get("tts_provider"),
                )
            )
        return calls

    # ------------------------------------------------------------------
    # Call lifecycle
    # ------------------------------------------------------------------

    async def start_call(self) -> CallSnapshot:
        now = utc_now()
        session = CallSession(
            id=uuid.uuid4().hex,
            state=CallState.LANGUAGE_SELECTION,
            started_at=now,
            updated_at=now,
        )
        greeting = self._catalog.greeting()
        speech = await self._synthesize(greeting, self._catalog.get_pack("en"))
        self._attach_speech(session, speech)

        with self._lock:
            self._prune_ended_sessions()
            self._sessions[session.id] = session
            self._persist(session, event_type="call_started", event_data={})
            return self._snapshot(session)

    async def handle_key(self, call_id: str, key: str) -> CallSnapshot:
        if key not in ALLOWED_KEYS:
            raise InvalidKeyError("key must be one of 0-9, *, #")

        with self._lock:
            session = self._require_session(call_id)
            if session.state == CallState.ENDED:
                # Hanging up twice is harmless: return the existing snapshot.
                return self._snapshot(session)
            session.revision += 1
            revision = session.revision
            plan = self._begin_key(session, key)

        pack = self._catalog.get_pack(plan.speech_language)
        speech = await self._synthesize(plan.text, pack)

        with self._lock:
            if session.revision != revision:
                # Another action superseded this one while TTS was in flight.
                return self._snapshot(session)
            self._attach_speech(session, speech)
            session.updated_at = utc_now()
            self._persist(session, event_type=plan.event_type, event_data=plan.event_data)
            return self._snapshot(session)

    async def handle_speech(self, call_id: str, text: str) -> CallSnapshot:
        return await self._handle_caller_input(call_id, text=text)

    async def handle_audio(
        self,
        call_id: str,
        audio: bytes,
        *,
        audio_format: str = "wav",
        sampling_rate: int = 16000,
    ) -> CallSnapshot:
        return await self._handle_caller_input(
            call_id,
            audio=audio,
            audio_format=audio_format,
            sampling_rate=sampling_rate,
        )

    async def _handle_caller_input(
        self,
        call_id: str,
        *,
        text: str | None = None,
        audio: bytes | None = None,
        audio_format: str = "wav",
        sampling_rate: int = 16000,
    ) -> CallSnapshot:
        if text is None and audio is None:
            raise SpeechInputError("No caller speech was provided.")

        with self._lock:
            session = self._require_session(call_id)
            if session.state == CallState.ENDED:
                raise CallStateError("This call has ended. Start a new call.")
            if session.state == CallState.LANGUAGE_SELECTION or not session.language:
                raise CallStateError("Choose a language first using keypad 1, 2, or 3.")
            language = session.language
            session.revision += 1
            revision = session.revision

        pack = self._catalog.get_pack(language)
        input_mode = "audio" if audio is not None else "text"

        # One retry for a transient recognition failure, then a safe prompt.
        transcript_result = None
        for attempt in range(2):
            try:
                candidate = await self._stt.transcribe(
                    language=language,
                    mock_text=text,
                    audio=audio,
                    audio_format=audio_format,
                    sampling_rate=sampling_rate,
                )
                if not candidate.text.strip():
                    raise SpeechInputError("Speech recognition returned an empty transcript.")
                transcript_result = candidate
                break
            except SpeechInputError:
                break
            except SpeechUnavailableError as exc:
                logger.warning(
                    "STT attempt %d failed for call %s (%s)", attempt + 1, call_id, exc.code
                )
            except Exception:  # defensive: adapters should wrap provider failures
                logger.exception("Unexpected STT failure for call %s", call_id)
                break

        if transcript_result is None:
            logger.warning("STT unavailable for call %s; using safe retry prompt.", call_id)
            return await self._safe_fallback(
                session=session,
                revision=revision,
                language=language,
                phrase_key="not_understood_retry",
                event_type="speech_not_understood",
                guidance_mode=GUIDANCE_MODE_STT_RETRY,
            )

        transcript = transcript_result.text.strip()

        try:
            result = await self._pipeline.answer(transcript=transcript, language=language)
            steps = [str(step).strip() for step in result.answer_steps if str(step).strip()]
            if not steps:
                raise RuntimeError("Guidance pipeline returned no answer steps.")
        except Exception:
            logger.exception("Guidance pipeline failed for call %s", call_id)
            return await self._safe_fallback(
                session=session,
                revision=revision,
                language=language,
                phrase_key="service_fallback",
                event_type="pipeline_error",
                guidance_mode=GUIDANCE_MODE_SERVICE_FALLBACK,
            )

        speech = await self._synthesize(steps[0], pack)

        with self._lock:
            if session.revision != revision:
                return self._snapshot(session)
            session.state = CallState.ANSWERED
            session.transcript = transcript
            session.stt_provider = transcript_result.provider
            session.condition = result.condition
            session.sources = [dict(source) for source in result.sources]
            session.answer_steps = steps
            session.current_step = 0
            # Sticky for the current problem: once a red flag has raised 108/112
            # escalation, keep the call flagged until key 3 or restart clears it.
            session.emergency = session.emergency or bool(result.emergency)
            session.guidance_mode = result.guidance_mode
            session.red_flag = session.red_flag or getattr(result, "red_flag", None)
            session.retrieval_score = getattr(result, "retrieval_score", None)
            session.grounding_removed = int(getattr(result, "grounding_removed", 0) or 0)
            session.grounding_note = getattr(result, "grounding_note", None)
            session.fallback_reason = getattr(result, "fallback_reason", None)
            self._attach_speech(session, speech)
            session.updated_at = utc_now()
            self._persist(
                session,
                event_type="answer_generated",
                event_data={
                    "language": language,
                    "condition": result.condition,
                    "source_count": len(result.sources),
                    "guidance_mode": result.guidance_mode,
                    "stt_provider": transcript_result.provider,
                    "stt_mode": input_mode,
                },
            )
            self._store.add_turn(
                call_id=session.id,
                created_at=session.updated_at,
                language=language,
                transcript=transcript,
                condition=result.condition,
                sources=session.sources,
                response=steps[0],
                emergency=session.emergency,
                guidance_mode=result.guidance_mode,
                red_flag=session.red_flag,
                retrieval_score=session.retrieval_score,
                grounding_removed=session.grounding_removed,
                grounding_note=session.grounding_note,
                fallback_reason=session.fallback_reason,
                tts_provider=session.tts_provider,
            )
            return self._snapshot(session)

    # ------------------------------------------------------------------
    # Key handling and state transitions (call with self._lock held)
    # ------------------------------------------------------------------

    def _begin_key(self, session: CallSession, key: str) -> _KeyPlan:
        if session.state == CallState.LANGUAGE_SELECTION:
            if key == "#":
                return self._plan_end(session, key)
            if key == "*":
                return _KeyPlan(
                    text=self._catalog.greeting(),
                    speech_language="en",
                    event_type="greeting_replayed",
                    event_data={"key": key},
                )
            pack = self._catalog.by_digit(key)
            if pack is not None:
                session.language = pack.code
                session.state = CallState.LISTENING
                self._clear_answer(session)
                return _KeyPlan(
                    text=pack.phrase("listening"),
                    speech_language=pack.code,
                    event_type="language_selected",
                    event_data={"key": key, "language": pack.code},
                )
            return _KeyPlan(
                text=self._catalog.language_prompt(),
                speech_language="en",
                event_type="language_selection_retry",
                event_data={"key": key},
            )

        # From here on a language has been selected: speak only that language.
        pack = self._catalog.get_pack(session.language)  # type: ignore[arg-type]

        if key == "#":
            return self._plan_end(session, key)
        if key == "*":
            self._reset_session(session)
            return _KeyPlan(
                text=self._catalog.greeting(),
                speech_language="en",
                event_type="call_restarted",
                event_data={"key": key},
            )
        if key == "0":
            return _KeyPlan(
                text=pack.phrase("emergency_numbers"),
                speech_language=pack.code,
                event_type="key_emergency_numbers",
                event_data={"key": key},
            )
        if key == "2":
            if session.last_speech is not None:
                return _KeyPlan(
                    text=session.last_speech.text,
                    speech_language=session.last_speech.language,
                    event_type="key_repeat",
                    event_data={"key": key},
                )
            return _KeyPlan(
                text=pack.phrase("listening"),
                speech_language=pack.code,
                event_type="key_repeat",
                event_data={"key": key},
            )
        if key == "1":
            if session.state == CallState.ANSWERED and session.answer_steps:
                if session.current_step + 1 < len(session.answer_steps):
                    session.current_step += 1
                    return _KeyPlan(
                        text=session.answer_steps[session.current_step],
                        speech_language=pack.code,
                        event_type="key_next_step",
                        event_data={"key": key, "step": session.current_step},
                    )
                return _KeyPlan(
                    text=pack.phrase("next_step_none"),
                    speech_language=pack.code,
                    event_type="key_next_step_none",
                    event_data={"key": key},
                )
            return _KeyPlan(
                text=pack.phrase("please_describe_first"),
                speech_language=pack.code,
                event_type="key_next_step_before_answer",
                event_data={"key": key},
            )
        if key == "3":
            session.state = CallState.LISTENING
            self._clear_answer(session)
            return _KeyPlan(
                text=pack.phrase("new_problem"),
                speech_language=pack.code,
                event_type="key_new_problem",
                event_data={"key": key},
            )
        return _KeyPlan(
            text=pack.phrase("unused_key"),
            speech_language=pack.code,
            event_type="key_unused",
            event_data={"key": key},
        )

    def _plan_end(self, session: CallSession, key: str) -> _KeyPlan:
        now = utc_now()
        session.state = CallState.ENDED
        session.ended_at = now
        language = session.language or "en"
        pack = self._catalog.get_pack(language)
        return _KeyPlan(
            text=pack.phrase("goodbye"),
            speech_language=pack.code,
            event_type="call_ended",
            event_data={"key": key},
        )

    def _clear_answer(self, session: CallSession) -> None:
        session.transcript = None
        session.stt_provider = None
        session.condition = None
        session.sources = []
        session.answer_steps = []
        session.current_step = 0
        session.emergency = False
        session.guidance_mode = GUIDANCE_MODE_NONE
        session.red_flag = None
        session.retrieval_score = None
        session.grounding_removed = 0
        session.grounding_note = None
        session.fallback_reason = None
        session.tts_provider = None

    def _reset_session(self, session: CallSession) -> None:
        self._clear_answer(session)
        session.state = CallState.LANGUAGE_SELECTION
        session.language = None
        session.ended_at = None
        session.response = None
        session.last_speech = None

    async def _safe_fallback(
        self,
        *,
        session: CallSession,
        revision: int,
        language: str,
        phrase_key: str,
        event_type: str,
        guidance_mode: str,
    ) -> CallSnapshot:
        pack = self._catalog.get_pack(language)
        speech = await self._synthesize(pack.phrase(phrase_key), pack)
        with self._lock:
            if session.revision != revision:
                return self._snapshot(session)
            session.state = CallState.LISTENING
            self._clear_answer(session)
            session.guidance_mode = guidance_mode
            session.fallback_reason = guidance_mode
            self._attach_speech(session, speech)
            session.updated_at = utc_now()
            self._persist(session, event_type=event_type, event_data={"language": language})
            self._store.add_turn(
                call_id=session.id,
                created_at=session.updated_at,
                language=language,
                transcript=None,
                condition=None,
                sources=[],
                response=speech.text,
                emergency=False,
                guidance_mode=guidance_mode,
                fallback_reason=guidance_mode,
                tts_provider=speech.provider,
            )
            return self._snapshot(session)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _synthesize(self, text: str, pack: LanguagePack) -> SynthesizedSpeech:
        return await self._tts.synthesize(
            text=text, language=pack.code, lang_tag=pack.speech_lang
        )

    @staticmethod
    def _attach_speech(session: CallSession, speech: SynthesizedSpeech) -> None:
        session.turn_seq += 1
        session.last_speech = speech
        session.response = speech.text
        session.tts_provider = speech.provider

    def _require_session(self, call_id: str) -> CallSession:
        session = self._sessions.get(call_id)
        if session is None:
            raise CallNotFoundError("Call not found. Start a new call.")
        return session

    def _prune_ended_sessions(self) -> None:
        ended = [s for s in self._sessions.values() if s.state == CallState.ENDED]
        if len(ended) <= MAX_REMEMBERED_ENDED_SESSIONS:
            return
        ended.sort(key=lambda s: s.updated_at)
        for session in ended[: len(ended) - MAX_REMEMBERED_ENDED_SESSIONS]:
            self._sessions.pop(session.id, None)

    def _snapshot(self, session: CallSession) -> CallSnapshot:
        pack = self._catalog.get_pack(session.language) if session.language else None
        speech_out: SpeechOut | None = None
        if session.last_speech is not None:
            speech = session.last_speech
            speech_out = SpeechOut(
                id=f"{session.id}:{session.turn_seq}",
                text=speech.text,
                language=speech.language,
                lang_tag=speech.lang_tag,
                mode=speech.mode,  # type: ignore[arg-type]
                audio_base64=speech.audio_base64,
                audio_mime=speech.audio_mime,
                provider=speech.provider,
                cached=speech.cached,
            )
        return CallSnapshot(
            call_id=session.id,
            state=session.state,  # type: ignore[arg-type]
            language=session.language,
            language_name=pack.name if pack else None,
            language_native_name=pack.native_name if pack else None,
            transcript=session.transcript,
            stt_provider=session.stt_provider,
            condition=session.condition,
            sources=list(session.sources),
            response=session.response,
            speech=speech_out,
            current_step=session.current_step,
            step_count=len(session.answer_steps),
            emergency=session.emergency,
            guidance_mode=session.guidance_mode,
            started_at=session.started_at,
            updated_at=session.updated_at,
            ended_at=session.ended_at,
        )

    def _providers(self) -> dict[str, ProviderInfo]:
        names = self._pipeline.provider_names or {}
        return {
            "stt": ProviderInfo(configured=self._settings.stt_provider, active=self._stt.name),
            "tts": ProviderInfo(configured=self._settings.tts_provider, active=self._tts.name),
            "llm": ProviderInfo(
                configured=self._settings.llm_provider,
                active=names.get("llm", "disabled"),
            ),
            "retrieval": ProviderInfo(
                configured="chroma",
                active=names.get("retrieval", "chroma"),
            ),
        }

    def _persist(
        self,
        session: CallSession,
        *,
        event_type: str | None = None,
        event_data: dict[str, Any] | None = None,
    ) -> None:
        self._store.upsert_call(
            {
                "id": session.id,
                "started_at": session.started_at,
                "updated_at": session.updated_at,
                "ended_at": session.ended_at,
                "state": session.state,
                "language": session.language,
                "transcript": session.transcript,
                "condition": session.condition,
                "response": session.response,
                "sources": session.sources,
                "emergency": session.emergency,
                "guidance_mode": session.guidance_mode,
                "red_flag": session.red_flag,
                "retrieval_score": session.retrieval_score,
                "grounding_removed": session.grounding_removed,
                "grounding_note": session.grounding_note,
                "fallback_reason": session.fallback_reason,
                "tts_provider": session.tts_provider,
            }
        )
        if event_type:
            self._store.add_event(
                session.id,
                event_type,
                session.updated_at,
                event_data or {},
            )
