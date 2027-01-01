"""SQLite call log.

Only the fields required for the dashboard and safety review are stored:
language, transcript, condition, sources, response and call metadata. No audio
is ever written here, and no account, phone number or location fields exist.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    ended_at TEXT,
    state TEXT NOT NULL,
    language TEXT,
    transcript TEXT,
    condition TEXT,
    response TEXT,
    sources_json TEXT NOT NULL DEFAULT '[]',
    emergency INTEGER NOT NULL DEFAULT 0,
    guidance_mode TEXT NOT NULL DEFAULT 'no_guidance_yet',
    red_flag TEXT,
    retrieval_score REAL,
    grounding_removed INTEGER NOT NULL DEFAULT 0,
    grounding_note TEXT,
    fallback_reason TEXT,
    tts_provider TEXT
);

CREATE TABLE IF NOT EXISTS call_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    language TEXT,
    transcript TEXT,
    condition TEXT,
    sources_json TEXT NOT NULL DEFAULT '[]',
    response TEXT,
    emergency INTEGER NOT NULL DEFAULT 0,
    guidance_mode TEXT,
    red_flag TEXT,
    retrieval_score REAL,
    grounding_removed INTEGER NOT NULL DEFAULT 0,
    grounding_note TEXT,
    fallback_reason TEXT,
    tts_provider TEXT
);

CREATE TABLE IF NOT EXISTS call_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    event_type TEXT NOT NULL,
    data_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_calls_updated_at ON calls(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_call_turns_call_id ON call_turns(call_id, id);
CREATE INDEX IF NOT EXISTS idx_call_events_call_id ON call_events(call_id, id);
"""


class CallLogStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.executescript(SCHEMA)
                    self._migrate(conn)
            finally:
                conn.close()

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Add Phase 4a dashboard columns to existing databases (additive only)."""
        additions = {
            "calls": (
                ("red_flag", "TEXT"),
                ("retrieval_score", "REAL"),
                ("grounding_removed", "INTEGER NOT NULL DEFAULT 0"),
                ("grounding_note", "TEXT"),
                ("fallback_reason", "TEXT"),
                ("tts_provider", "TEXT"),
            ),
            "call_turns": (
                ("red_flag", "TEXT"),
                ("retrieval_score", "REAL"),
                ("grounding_removed", "INTEGER NOT NULL DEFAULT 0"),
                ("grounding_note", "TEXT"),
                ("fallback_reason", "TEXT"),
                ("tts_provider", "TEXT"),
            ),
        }
        for table, columns in additions.items():
            existing = {
                row["name"] for row in conn.execute(f"PRAGMA table_info({table})")
            }
            for name, ddl in columns:
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")

    def close_open_calls(self, ended_at: str) -> int:
        """Mark calls left open by a previous server process as ended."""
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    cursor = conn.execute(
                        """
                        UPDATE calls
                        SET state = 'ended',
                            ended_at = COALESCE(ended_at, ?),
                            updated_at = ?
                        WHERE state != 'ended' OR ended_at IS NULL
                        """,
                        (ended_at, ended_at),
                    )
                    return cursor.rowcount
            finally:
                conn.close()

    def upsert_call(self, call: dict[str, Any]) -> None:
        params = {
            "id": call["id"],
            "started_at": call["started_at"],
            "updated_at": call["updated_at"],
            "ended_at": call["ended_at"],
            "state": call["state"],
            "language": call["language"],
            "transcript": call["transcript"],
            "condition": call["condition"],
            "response": call["response"],
            "sources_json": json.dumps(call["sources"], ensure_ascii=False),
            "emergency": 1 if call["emergency"] else 0,
            "guidance_mode": call["guidance_mode"],
            "red_flag": call.get("red_flag"),
            "retrieval_score": call.get("retrieval_score"),
            "grounding_removed": int(call.get("grounding_removed") or 0),
            "grounding_note": call.get("grounding_note"),
            "fallback_reason": call.get("fallback_reason"),
            "tts_provider": call.get("tts_provider"),
        }
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO calls (
                            id, started_at, updated_at, ended_at, state, language,
                            transcript, condition, response, sources_json, emergency,
                            guidance_mode, red_flag, retrieval_score, grounding_removed,
                            grounding_note, fallback_reason, tts_provider
                        ) VALUES (
                            :id, :started_at, :updated_at, :ended_at, :state, :language,
                            :transcript, :condition, :response, :sources_json, :emergency,
                            :guidance_mode, :red_flag, :retrieval_score, :grounding_removed,
                            :grounding_note, :fallback_reason, :tts_provider
                        )
                        ON CONFLICT(id) DO UPDATE SET
                            updated_at = excluded.updated_at,
                            ended_at = excluded.ended_at,
                            state = excluded.state,
                            language = excluded.language,
                            transcript = excluded.transcript,
                            condition = excluded.condition,
                            response = excluded.response,
                            sources_json = excluded.sources_json,
                            emergency = excluded.emergency,
                            guidance_mode = excluded.guidance_mode,
                            red_flag = excluded.red_flag,
                            retrieval_score = excluded.retrieval_score,
                            grounding_removed = excluded.grounding_removed,
                            grounding_note = excluded.grounding_note,
                            fallback_reason = excluded.fallback_reason,
                            tts_provider = excluded.tts_provider
                        """,
                        params,
                    )
            finally:
                conn.close()

    def add_turn(
        self,
        *,
        call_id: str,
        created_at: str,
        language: str | None,
        transcript: str | None,
        condition: str | None,
        sources: list[dict[str, Any]],
        response: str | None,
        emergency: bool,
        guidance_mode: str | None,
        red_flag: str | None = None,
        retrieval_score: float | None = None,
        grounding_removed: int = 0,
        grounding_note: str | None = None,
        fallback_reason: str | None = None,
        tts_provider: str | None = None,
    ) -> None:
        """Record one caller turn: language, transcript, condition, sources, response."""
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO call_turns (
                            call_id, created_at, language, transcript, condition,
                            sources_json, response, emergency, guidance_mode, red_flag,
                            retrieval_score, grounding_removed, grounding_note,
                            fallback_reason, tts_provider
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            call_id,
                            created_at,
                            language,
                            transcript,
                            condition,
                            json.dumps(sources, ensure_ascii=False),
                            response,
                            1 if emergency else 0,
                            guidance_mode,
                            red_flag,
                            retrieval_score,
                            int(grounding_removed or 0),
                            grounding_note,
                            fallback_reason,
                            tts_provider,
                        ),
                    )
            finally:
                conn.close()

    def add_event(
        self,
        call_id: str,
        event_type: str,
        created_at: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO call_events (call_id, created_at, event_type, data_json)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            call_id,
                            created_at,
                            event_type,
                            json.dumps(data or {}, ensure_ascii=False),
                        ),
                    )
            finally:
                conn.close()

    def recent_calls(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, started_at, updated_at, ended_at, state, language,
                           transcript, condition, response, sources_json, emergency,
                           guidance_mode, red_flag, retrieval_score, grounding_removed,
                           grounding_note, fallback_reason, tts_provider
                    FROM calls
                    ORDER BY updated_at DESC, started_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            finally:
                conn.close()

        calls: list[dict[str, Any]] = []
        for row in rows:
            try:
                sources = json.loads(row["sources_json"] or "[]")
            except json.JSONDecodeError:
                sources = []
            if not isinstance(sources, list):
                sources = []
            calls.append(
                {
                    "id": row["id"],
                    "started_at": row["started_at"],
                    "updated_at": row["updated_at"],
                    "ended_at": row["ended_at"],
                    "state": row["state"],
                    "language": row["language"],
                    "transcript": row["transcript"],
                    "condition": row["condition"],
                    "response": row["response"],
                    "sources": sources,
                    "emergency": bool(row["emergency"]),
                    "guidance_mode": row["guidance_mode"],
                    "red_flag": row["red_flag"],
                    "retrieval_score": row["retrieval_score"],
                    "grounding_removed": int(row["grounding_removed"] or 0),
                    "grounding_note": row["grounding_note"],
                    "fallback_reason": row["fallback_reason"],
                    "tts_provider": row["tts_provider"],
                }
            )
        return calls

    def stats(self) -> dict[str, int]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_calls,
                        COALESCE(SUM(emergency), 0) AS emergency_flags,
                        COALESCE(SUM(CASE WHEN state = 'ended' THEN 1 ELSE 0 END), 0) AS completed_calls
                    FROM calls
                    """
                ).fetchone()
            finally:
                conn.close()
        return {
            "total_calls": int(row["total_calls"] or 0),
            "emergency_flags": int(row["emergency_flags"] or 0),
            "completed_calls": int(row["completed_calls"] or 0),
        }
