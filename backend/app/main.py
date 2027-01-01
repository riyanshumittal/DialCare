"""FastAPI entry point for FirstAid Voice.

Run locally from backend/:
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .adapters.speech import build_stt, build_tts
from .config import Settings
from .db import CallLogStore
from .errors import CallNotFoundError, CallStateError, InvalidKeyError
from .i18n import LanguageCatalog
from .llm import build_llm
from .pipeline import GroundedGuidancePipeline
from .retrieval import build_retriever
from .schemas import (
    AudioSpeechRequest,
    CallSnapshot,
    DashboardCallsOut,
    DashboardOut,
    HealthOut,
    KeyRequest,
    SpeechRequest,
)
from .service import CallService, utc_now

logger = logging.getLogger("firstaid_voice")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    # Fail fast on a bad language configuration or unsupported provider name.
    catalog = LanguageCatalog.load(settings.languages_dir, settings.third_language)
    store = CallLogStore(settings.database_path)
    stale = store.close_open_calls(utc_now())
    if stale:
        logger.info("Closed %d call(s) left open by a previous server run.", stale)

    stt = build_stt(settings.stt_provider, settings)
    tts = build_tts(settings.tts_provider, settings)
    llm = build_llm(settings.llm_provider, settings)
    retriever = build_retriever(settings)
    pipeline = GroundedGuidancePipeline(
        catalog=catalog,
        retriever=retriever,
        llm=llm,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
    )
    service = CallService(
        settings=settings,
        catalog=catalog,
        store=store,
        stt=stt,
        tts=tts,
        pipeline=pipeline,
    )

    app = FastAPI(
        title="FirstAid Voice API",
        version="0.3.0",
        description=(
            "Voice-first first aid assistant for low-internet areas in India. "
            "Call sessions, keypad flow, language packs, Bhashini ASR/TTS adapters "
            "with mock fallback, deterministic red-flag escalation to 108/112, "
            "official-source retrieval, grounded LLM answers with a grounding check, "
            "safe localized fallbacks, and SQLite call logs. "
            "This service provides first aid guidance only and is not a doctor."
        ),
    )
    app.state.settings = settings
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(CallNotFoundError)
    async def handle_not_found(_: Request, exc: CallNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(CallStateError)
    async def handle_state_error(_: Request, exc: CallStateError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(InvalidKeyError)
    async def handle_invalid_key(_: Request, exc: InvalidKeyError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/", tags=["meta"])
    async def root() -> dict[str, str]:
        return {
            "service": "FirstAid Voice API",
            "phase": settings.phase,
            "docs": "/docs",
            "health": "/api/health",
        }

    @app.get("/api/health", response_model=HealthOut, tags=["meta"])
    async def health() -> HealthOut:
        return service.health()

    @app.post("/api/calls", response_model=CallSnapshot, status_code=201, tags=["calls"])
    async def start_call() -> CallSnapshot:
        return await service.start_call()

    @app.get("/api/calls/{call_id}", response_model=CallSnapshot, tags=["calls"])
    async def get_call(call_id: str) -> CallSnapshot:
        return service.get_call(call_id)

    @app.post("/api/calls/{call_id}/key", response_model=CallSnapshot, tags=["calls"])
    async def press_key(call_id: str, body: KeyRequest) -> CallSnapshot:
        return await service.handle_key(call_id, body.key)

    @app.post("/api/calls/{call_id}/speech", response_model=CallSnapshot, tags=["calls"])
    async def submit_speech(call_id: str, body: SpeechRequest) -> CallSnapshot:
        return await service.handle_speech(call_id, body.text)

    @app.post("/api/calls/{call_id}/audio", response_model=CallSnapshot, tags=["calls"])
    async def submit_audio(call_id: str, body: AudioSpeechRequest) -> CallSnapshot:
        return await service.handle_audio(
            call_id,
            body.decoded_audio(),
            audio_format=body.audio_format,
            sampling_rate=body.sampling_rate,
        )

    @app.get("/api/dashboard", response_model=DashboardOut, tags=["dashboard"])
    async def dashboard() -> DashboardOut:
        return service.dashboard()

    @app.get(
        "/api/dashboard/calls", response_model=DashboardCallsOut, tags=["dashboard"]
    )
    async def dashboard_calls(
        limit: int = Query(default=20, ge=1, le=100),
    ) -> DashboardCallsOut:
        return service.dashboard_calls(limit=limit)

    return app


app = create_app()
