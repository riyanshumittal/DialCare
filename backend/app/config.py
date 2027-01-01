"""Environment-driven settings for FirstAid Voice."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .constants import PHASE

BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent
DEFAULT_CHROMA_PATH = REPO_ROOT / "data" / "chroma"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

# Load backend/.env if present. Real environment variables win over the file.
load_dotenv(BACKEND_DIR / ".env", override=False)

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


def _csv_env(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _path_env(name: str, default: Path) -> Path:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = BACKEND_DIR / path
    return path


def _lower_env(name: str, default: str) -> str:
    return (os.getenv(name) or default).strip().lower() or default


def _float_env(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc


def _int_env(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc


@dataclass(frozen=True)
class Settings:
    service_name: str = "FirstAid Voice"
    phase: str = PHASE
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    database_path: Path = BACKEND_DIR / "data" / "firstaid.db"
    languages_dir: Path = BACKEND_DIR / "app" / "content" / "languages"
    third_language: str = "mr"
    stt_provider: str = "mock"
    tts_provider: str = "mock"
    bhashini_user_id: str = ""
    bhashini_ulca_api_key: str = ""
    bhashini_asr_pipeline_id: str = ""
    bhashini_tts_pipeline_id: str = ""
    bhashini_tts_gender: str = "female"
    bhashini_timeout_seconds: float = 20.0
    bhashini_max_attempts: int = 2
    bhashini_config_ttl_seconds: float = 900.0
    llm_provider: str = "none"
    llm_model: str = ""
    llm_base_url: str = DEFAULT_OLLAMA_BASE_URL
    llm_api_key: str = ""
    llm_timeout_seconds: float = 30.0
    llm_max_attempts: int = 2
    retrieval_chroma_path: Path = DEFAULT_CHROMA_PATH
    retrieval_collection: str = "firstaid_sources"
    retrieval_top_k: int = 4
    retrieval_min_score: float = 0.47
    embedding_model: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    dashboard_recent_limit: int = 20

    def __post_init__(self) -> None:
        if self.bhashini_tts_gender not in ("male", "female"):
            raise ValueError("BHASHINI_TTS_GENDER must be 'male' or 'female'.")
        if self.bhashini_timeout_seconds <= 0:
            raise ValueError("BHASHINI_TIMEOUT_SECONDS must be greater than 0.")
        if self.bhashini_max_attempts < 1:
            raise ValueError("BHASHINI_MAX_ATTEMPTS must be at least 1.")
        if self.bhashini_config_ttl_seconds < 0:
            raise ValueError("BHASHINI_CONFIG_TTL_SECONDS must be 0 or greater.")
        if self.llm_provider not in ("none", "ollama", "gemini"):
            raise ValueError(
                "LLM_PROVIDER must be one of 'none', 'ollama', or 'gemini'."
            )
        if self.llm_provider in ("ollama", "gemini") and not self.llm_model.strip():
            raise ValueError(
                "LLM_MODEL is required when LLM_PROVIDER is 'ollama' or 'gemini'."
            )
        if not self.llm_base_url.strip():
            raise ValueError("LLM_BASE_URL must not be blank.")
        if self.llm_timeout_seconds <= 0:
            raise ValueError("LLM_TIMEOUT_SECONDS must be greater than 0.")
        if self.llm_max_attempts < 1:
            raise ValueError("LLM_MAX_ATTEMPTS must be at least 1.")
        if len(self.retrieval_collection.strip()) < 3:
            raise ValueError("RETRIEVAL_COLLECTION must be at least 3 characters.")
        if not 1 <= self.retrieval_top_k <= 20:
            raise ValueError("RETRIEVAL_TOP_K must be between 1 and 20.")
        if not -1.0 <= self.retrieval_min_score <= 1.0:
            raise ValueError("RETRIEVAL_MIN_SCORE must be between -1 and 1.")

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            cors_origins=_csv_env("CORS_ORIGINS", DEFAULT_CORS_ORIGINS),
            database_path=_path_env("DATABASE_PATH", BACKEND_DIR / "data" / "firstaid.db"),
            third_language=_lower_env("THIRD_LANGUAGE", "mr"),
            stt_provider=_lower_env("STT_PROVIDER", "mock"),
            tts_provider=_lower_env("TTS_PROVIDER", "mock"),
            bhashini_user_id=(os.getenv("BHASHINI_USER_ID") or "").strip(),
            bhashini_ulca_api_key=(os.getenv("BHASHINI_ULCA_API_KEY") or "").strip(),
            bhashini_asr_pipeline_id=(os.getenv("BHASHINI_ASR_PIPELINE_ID") or "").strip(),
            bhashini_tts_pipeline_id=(os.getenv("BHASHINI_TTS_PIPELINE_ID") or "").strip(),
            bhashini_tts_gender=_lower_env("BHASHINI_TTS_GENDER", "female"),
            bhashini_timeout_seconds=_float_env("BHASHINI_TIMEOUT_SECONDS", 20.0),
            bhashini_max_attempts=_int_env("BHASHINI_MAX_ATTEMPTS", 2),
            bhashini_config_ttl_seconds=_float_env("BHASHINI_CONFIG_TTL_SECONDS", 900.0),
            llm_provider=_lower_env("LLM_PROVIDER", "none"),
            llm_model=(os.getenv("LLM_MODEL") or "").strip(),
            llm_base_url=(os.getenv("LLM_BASE_URL") or "").strip() or DEFAULT_OLLAMA_BASE_URL,
            llm_api_key=(os.getenv("LLM_API_KEY") or "").strip(),
            llm_timeout_seconds=_float_env("LLM_TIMEOUT_SECONDS", 30.0),
            llm_max_attempts=_int_env("LLM_MAX_ATTEMPTS", 2),
            retrieval_chroma_path=_path_env("RETRIEVAL_CHROMA_PATH", DEFAULT_CHROMA_PATH),
            retrieval_collection=(os.getenv("RETRIEVAL_COLLECTION") or "").strip()
            or "firstaid_sources",
            retrieval_top_k=_int_env("RETRIEVAL_TOP_K", 4),
            retrieval_min_score=_float_env("RETRIEVAL_MIN_SCORE", 0.47),
            embedding_model=(os.getenv("EMBEDDING_MODEL") or "").strip()
            or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
