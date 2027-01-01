from __future__ import annotations

import json
import sqlite3

import pytest

from app.config import Settings
from app.main import create_app


def _start(client) -> dict:
    response = client.post("/api/calls")
    assert response.status_code == 201, response.text
    return response.json()


def _key(client, call_id: str, key: str) -> dict:
    response = client.post(f"/api/calls/{call_id}/key", json={"key": key})
    assert response.status_code == 200, response.text
    return response.json()


def _say(client, call_id: str, text: str) -> dict:
    response = client.post(f"/api/calls/{call_id}/speech", json={"text": text})
    assert response.status_code == 200, response.text
    return response.json()


def test_health_reports_phase_providers_languages_and_cors(client):
    response = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"

    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "FirstAid Voice"
    assert data["phase"] == "phase-4"
    assert data["providers"]["stt"] == {"configured": "mock", "active": "mock-typed"}
    assert data["providers"]["tts"] == {
        "configured": "mock",
        "active": "mock-browser-speechSynthesis",
    }
    assert data["providers"]["llm"] == {"configured": "none", "active": "disabled"}
    assert data["providers"]["retrieval"] == {
        "configured": "chroma",
        "active": "chroma:firstaid_sources",
    }
    assert [item["code"] for item in data["languages"]] == ["hi", "en", "mr"]
    assert [item["digit"] for item in data["languages"]] == ["1", "2", "3"]
    assert data["third_language"]["code"] == "mr"
    assert data["third_language"]["name"] == "Marathi"
    assert data["emergency_numbers"] == ["108", "112"]


def test_cors_preflight_and_disallowed_origin(client):
    preflight = client.options(
        "/api/calls/any-call/key",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "POST" in preflight.headers["access-control-allow-methods"]

    disallowed = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in disallowed.headers


def test_full_call_flow_fallback_red_flag_and_sqlite_logs(make_client, tmp_path):
    db_path = tmp_path / "flow.sqlite3"
    client = make_client(database_path=db_path)

    # 1. Call starts in English language selection with disclaimer + emergency numbers.
    first = _start(client)
    call_id = first["call_id"]
    assert first["state"] == "language_selection"
    assert first["language"] is None
    assert first["guidance_mode"] == "no_guidance_yet"
    assert first["speech"]["mode"] == "browser_speech"
    assert first["speech"]["language"] == "en"
    assert first["speech"]["lang_tag"] == "en-IN"
    assert first["speech"]["provider"] == "mock-browser-speechSynthesis"
    greeting = first["speech"]["text"]
    assert "not a doctor" in greeting
    assert "first aid guidance only" in greeting
    assert "108" in greeting and "112" in greeting
    assert "For Hindi, press 1." in greeting
    assert "For English, press 2." in greeting
    assert "For Marathi, press 3." in greeting

    # 2. Keypad 2 -> English listening prompt.
    selected = _key(client, call_id, "2")
    assert selected["state"] == "listening"
    assert selected["language"] == "en"
    assert selected["language_name"] == "English"
    assert selected["speech"]["lang_tag"] == "en-IN"
    assert "Language selected: English" in selected["speech"]["text"]
    assert selected["speech"]["id"] != first["speech"]["id"]

    # 3. A non-red-flag problem with the LLM disabled -> safe localized fallback.
    answered = _say(client, call_id, "  My father has a nosebleed.  ")
    assert answered["state"] == "answered"
    assert answered["transcript"] == "My father has a nosebleed."
    assert answered["stt_provider"] == "mock-typed"
    assert answered["condition"] is None
    assert answered["sources"] == []
    assert answered["emergency"] is False
    assert answered["guidance_mode"] == "llm_fallback"
    assert answered["step_count"] == 1 and answered["current_step"] == 0
    english_reply = answered["speech"]["text"]
    assert answered["response"] == english_reply
    assert "I cannot answer safely right now." in english_reply
    assert "108 or 112" in english_reply
    assert answered["speech"]["mode"] == "browser_speech"

    # 4. Key 2 repeats the latest reply; transcript and answer stay intact.
    repeated = _key(client, call_id, "2")
    assert repeated["state"] == "answered"
    assert repeated["speech"]["text"] == english_reply
    assert repeated["speech"]["id"] != answered["speech"]["id"]
    assert repeated["transcript"] == "My father has a nosebleed."

    # 5. Key 1 -> no further steps in the single-step fallback answer.
    next_step = _key(client, call_id, "1")
    assert next_step["speech"]["text"].startswith("There are no more steps for this answer.")
    assert next_step["current_step"] == 0
    assert next_step["step_count"] == 1

    # 6. Key 0 -> emergency numbers; key 9 -> unused-key message.
    emergency = _key(client, call_id, "0")
    assert "Ambulance: 108" in emergency["speech"]["text"]
    assert "112" in emergency["speech"]["text"]
    assert emergency["transcript"] == "My father has a nosebleed."

    unused = _key(client, call_id, "9")
    assert unused["speech"]["text"].startswith("That key is not used during a call.")

    # 7. Key 3 -> new problem, previous transcript/answer/emergency cleared.
    new_problem = _key(client, call_id, "3")
    assert new_problem["state"] == "listening"
    assert new_problem["transcript"] is None
    assert new_problem["condition"] is None
    assert new_problem["sources"] == []
    assert new_problem["emergency"] is False
    assert new_problem["guidance_mode"] == "no_guidance_yet"
    assert new_problem["speech"]["text"].startswith("Please tell me the new problem.")

    # 8. Key * -> restart to language selection with the greeting again.
    restarted = _key(client, call_id, "*")
    assert restarted["state"] == "language_selection"
    assert restarted["language"] is None
    assert restarted["transcript"] is None
    assert restarted["response"] == greeting
    assert restarted["ended_at"] is None

    # 9. Key 1 -> Hindi; a red-flag transcript escalates to 108/112 in Hindi only.
    hindi_selected = _key(client, call_id, "1")
    assert hindi_selected["state"] == "listening"
    assert hindi_selected["language"] == "hi"
    assert hindi_selected["language_name"] == "Hindi"
    assert hindi_selected["language_native_name"] == "हिन्दी"
    assert hindi_selected["speech"]["lang_tag"] == "hi-IN"
    assert "भाषा चुन ली गई है" in hindi_selected["speech"]["text"]

    hindi_transcript = "मेरे पिता बेहोश हैं और साँस नहीं ले रहे हैं"
    hindi_answered = _say(client, call_id, hindi_transcript)
    assert hindi_answered["state"] == "answered"
    assert hindi_answered["transcript"] == hindi_transcript
    assert hindi_answered["language"] == "hi"
    assert hindi_answered["speech"]["lang_tag"] == "hi-IN"
    assert hindi_answered["guidance_mode"] == "red_flag_escalation"
    assert hindi_answered["emergency"] is True
    assert hindi_answered["condition"] is None
    assert hindi_answered["sources"] == []
    assert hindi_answered["step_count"] == 1
    hindi_reply = hindi_answered["speech"]["text"]
    assert hindi_answered["response"] == hindi_reply
    assert "आपात स्थिति" in hindi_reply
    assert "108" in hindi_reply and "112" in hindi_reply
    assert "डेमो" not in hindi_reply
    assert "demo" not in hindi_reply.lower()

    # 10. Live dashboard sees the active call before hang-up.
    live = client.get("/api/dashboard").json()
    assert live["stats"]["active_calls"] == 1
    assert live["stats"]["emergency_flags"] == 1
    assert live["active_calls"][0]["call_id"] == call_id
    assert live["active_calls"][0]["transcript"] == hindi_transcript
    assert live["active_calls"][0]["language"] == "hi"
    assert live["active_calls"][0]["response"] == hindi_reply
    assert live["active_calls"][0]["sources"] == []
    assert live["active_calls"][0]["emergency"] is True
    assert live["active_calls"][0]["guidance_mode"] == "red_flag_escalation"

    # 11. Key # -> ended with a Hindi goodbye; hang-up is idempotent.
    ended = _key(client, call_id, "#")
    assert ended["state"] == "ended"
    assert ended["ended_at"] is not None
    assert ended["speech"]["language"] == "hi"
    assert ended["speech"]["lang_tag"] == "hi-IN"
    assert "धन्यवाद" in ended["speech"]["text"]
    assert "108" in ended["speech"]["text"]

    ended_again = _key(client, call_id, "#")
    assert ended_again["state"] == "ended"
    assert ended_again["speech"]["id"] == ended["speech"]["id"]
    assert ended_again["ended_at"] == ended["ended_at"]

    # 12. After hang-up: no more speech accepted; dashboard shows no active calls.
    late_speech = client.post(
        f"/api/calls/{call_id}/speech", json={"text": "one more thing"}
    )
    assert late_speech.status_code == 409
    assert "ended" in late_speech.json()["detail"].lower()

    finished = client.get("/api/dashboard").json()
    assert finished["stats"]["active_calls"] == 0
    assert finished["stats"]["total_calls"] == 1
    assert finished["stats"]["completed_calls"] == 1
    assert finished["stats"]["emergency_flags"] == 1
    assert finished["active_calls"] == []
    assert len(finished["recent_calls"]) == 1
    recent = finished["recent_calls"][0]
    assert recent["call_id"] == call_id
    assert recent["state"] == "ended"
    assert recent["language"] == "hi"
    assert recent["language_name"] == "Hindi"
    assert recent["transcript"] == hindi_transcript
    assert recent["condition"] is None
    assert recent["sources"] == []
    assert recent["response"] == ended["speech"]["text"]
    assert recent["emergency"] is True
    assert recent["guidance_mode"] == "red_flag_escalation"

    # 13. SQLite holds language, transcript, condition, sources + events, and no audio.
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        call_row = conn.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()
        assert call_row["language"] == "hi"
        assert call_row["transcript"] == hindi_transcript
        assert call_row["condition"] is None
        assert json.loads(call_row["sources_json"]) == []
        assert call_row["response"] == ended["speech"]["text"]
        assert call_row["emergency"] == 1
        assert call_row["state"] == "ended"
        assert call_row["guidance_mode"] == "red_flag_escalation"

        turns = conn.execute(
            "SELECT * FROM call_turns WHERE call_id = ? ORDER BY id", (call_id,)
        ).fetchall()
        assert len(turns) == 2
        assert turns[0]["language"] == "en"
        assert turns[0]["transcript"] == "My father has a nosebleed."
        assert turns[0]["condition"] is None
        assert json.loads(turns[0]["sources_json"]) == []
        assert turns[0]["response"] == english_reply
        assert turns[0]["emergency"] == 0
        assert turns[0]["guidance_mode"] == "llm_fallback"
        assert turns[1]["language"] == "hi"
        assert turns[1]["transcript"] == hindi_transcript
        assert turns[1]["response"] == hindi_reply
        assert turns[1]["emergency"] == 1
        assert turns[1]["guidance_mode"] == "red_flag_escalation"

        event_types = [
            row["event_type"]
            for row in conn.execute(
                "SELECT event_type FROM call_events WHERE call_id = ? ORDER BY id", (call_id,)
            )
        ]
        for expected in (
            "call_started",
            "language_selected",
            "answer_generated",
            "key_repeat",
            "key_next_step_none",
            "key_emergency_numbers",
            "key_unused",
            "key_new_problem",
            "call_restarted",
            "language_selected",
            "answer_generated",
            "call_ended",
        ):
            assert expected in event_types

        # Privacy guard: none of the log tables has an audio/blob column.
        for table in ("calls", "call_turns", "call_events"):
            columns = [row["name"] for row in conn.execute(f"PRAGMA table_info({table})")]
            assert columns, f"{table} should exist"
            assert not any("audio" in column.lower() for column in columns)
    finally:
        conn.close()


def test_language_selection_edge_keys_and_end_before_language(client):
    first = _start(client)
    call_id = first["call_id"]

    replayed = _key(client, call_id, "*")
    assert replayed["state"] == "language_selection"
    assert replayed["language"] is None
    assert replayed["speech"]["text"] == first["speech"]["text"]
    assert replayed["speech"]["id"] != first["speech"]["id"]

    invalid = _key(client, call_id, "7")
    assert invalid["state"] == "language_selection"
    assert invalid["language"] is None
    assert invalid["speech"]["text"].startswith("Please choose a language.")
    assert invalid["speech"]["lang_tag"] == "en-IN"

    ended = _key(client, call_id, "#")
    assert ended["state"] == "ended"
    assert ended["language"] is None
    assert ended["speech"]["language"] == "en"
    assert "Goodbye" in ended["speech"]["text"]
    assert "108 or 112" in ended["speech"]["text"]


def test_next_step_before_any_answer(client):
    call_id = _start(client)["call_id"]
    _key(client, call_id, "2")
    response = _key(client, call_id, "1")
    assert response["state"] == "listening"
    assert response["speech"]["text"].startswith("Please tell me the problem first.")
    assert response["transcript"] is None


@pytest.mark.parametrize(
    ("third_code", "language_name", "native_name", "lang_tag", "phrase_fragment"),
    [
        ("mr", "Marathi", "मराठी", "mr-IN", "भाषा निवडली आहे"),
        ("bn", "Bengali", "বাংলা", "bn-IN", "ভাষা নির্বাচন করা হয়েছে"),
    ],
)
def test_third_language_is_configurable(
    make_client, third_code, language_name, native_name, lang_tag, phrase_fragment
):
    client = make_client(third_language=third_code)
    health = client.get("/api/health").json()
    assert health["third_language"]["code"] == third_code
    assert health["third_language"]["name"] == language_name
    assert health["third_language"]["native_name"] == native_name
    assert health["languages"][2]["code"] == third_code

    first = _start(client)
    call_id = first["call_id"]
    assert f"For {language_name}, press 3." in first["speech"]["text"]

    selected = _key(client, call_id, "3")
    assert selected["language"] == third_code
    assert selected["language_name"] == language_name
    assert selected["language_native_name"] == native_name
    assert selected["speech"]["lang_tag"] == lang_tag
    assert phrase_fragment in selected["speech"]["text"]
    assert "Language selected" not in selected["speech"]["text"]


def test_bhashini_setting_falls_back_to_mock(make_client):
    client = make_client(stt_provider="bhashini", tts_provider="bhashini")
    health = client.get("/api/health").json()
    assert health["providers"]["stt"] == {
        "configured": "bhashini",
        "active": "fallback(bhashini->mock-typed)",
    }
    assert health["providers"]["tts"] == {
        "configured": "bhashini",
        "active": "fallback(bhashini->mock-browser-speechSynthesis)",
    }

    call_id = _start(client)["call_id"]
    selected = _key(client, call_id, "2")
    assert selected["speech"]["provider"] == "mock-browser-speechSynthesis"

    answered = _say(client, call_id, "My father has a nosebleed")
    assert answered["state"] == "answered"
    assert answered["stt_provider"] == "mock-typed"
    assert answered["speech"]["provider"] == "mock-browser-speechSynthesis"
    assert answered["transcript"] == "My father has a nosebleed"
    assert answered["guidance_mode"] == "llm_fallback"
    assert "108 or 112" in answered["speech"]["text"]


def test_request_validation_and_unknown_calls(client):
    call_id = _start(client)["call_id"]

    # Speech before a language is chosen is a state conflict.
    no_language = client.post(f"/api/calls/{call_id}/speech", json={"text": "help"})
    assert no_language.status_code == 409
    assert "language" in no_language.json()["detail"].lower()

    # Blank, too-long, and malformed bodies are rejected by Pydantic.
    assert client.post(f"/api/calls/{call_id}/speech", json={"text": "   "}).status_code == 422
    assert (
        client.post(f"/api/calls/{call_id}/speech", json={"text": "x" * 501}).status_code == 422
    )
    assert client.post(f"/api/calls/{call_id}/speech", json={}).status_code == 422
    assert client.post(f"/api/calls/{call_id}/key", json={"key": "A"}).status_code == 422
    assert client.post(f"/api/calls/{call_id}/key", json={"key": "12"}).status_code == 422
    assert client.post(f"/api/calls/{call_id}/key", json={}).status_code == 422

    # Unknown calls map to 404 on every call-scoped endpoint.
    assert client.get("/api/calls/does-not-exist").status_code == 404
    assert (
        client.post("/api/calls/does-not-exist/key", json={"key": "1"}).status_code == 404
    )
    assert (
        client.post("/api/calls/does-not-exist/speech", json={"text": "hello"}).status_code
        == 404
    )

    # Exactly 500 characters is accepted once a language is selected.
    _key(client, call_id, "2")
    longest = client.post(f"/api/calls/{call_id}/speech", json={"text": "x" * 500})
    assert longest.status_code == 200
    assert len(longest.json()["transcript"]) == 500


def test_invalid_configuration_fails_fast(tmp_path):
    with pytest.raises(ValueError, match="THIRD_LANGUAGE"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", third_language="xx")
        )
    with pytest.raises(ValueError, match="THIRD_LANGUAGE"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", third_language="hi")
        )
    with pytest.raises(ValueError, match="STT_PROVIDER"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", stt_provider="unknown")
        )
    with pytest.raises(ValueError, match="TTS_PROVIDER"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", tts_provider="unknown")
        )
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", llm_provider="unknown")
        )
    with pytest.raises(ValueError, match="LLM_MODEL"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", llm_provider="ollama")
        )
    with pytest.raises(ValueError, match="LLM_MODEL"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", llm_provider="gemini")
        )
    with pytest.raises(ValueError, match="LLM_TIMEOUT_SECONDS"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", llm_timeout_seconds=0)
        )
    with pytest.raises(ValueError, match="LLM_MAX_ATTEMPTS"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", llm_max_attempts=0)
        )
    with pytest.raises(ValueError, match="RETRIEVAL_COLLECTION"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", retrieval_collection="ab")
        )
    with pytest.raises(ValueError, match="RETRIEVAL_TOP_K"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", retrieval_top_k=0)
        )
    with pytest.raises(ValueError, match="RETRIEVAL_MIN_SCORE"):
        create_app(
            Settings(database_path=tmp_path / "bad.db", retrieval_min_score=1.5)
        )


def test_settings_from_env_reads_llm_and_retrieval_options(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "Ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("LLM_API_KEY", "test-key-not-logged")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("RETRIEVAL_CHROMA_PATH", str(tmp_path / "index"))
    monkeypatch.setenv("RETRIEVAL_COLLECTION", "custom_sources")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "6")
    monkeypatch.setenv("RETRIEVAL_MIN_SCORE", "0.18")

    settings = Settings.from_env()
    assert settings.phase == "phase-4"
    assert settings.llm_provider == "ollama"
    assert settings.llm_model == "qwen2.5:3b"
    assert settings.llm_base_url == "http://127.0.0.1:11434"
    assert settings.llm_api_key == "test-key-not-logged"
    assert settings.llm_timeout_seconds == 12.5
    assert settings.llm_max_attempts == 3
    assert settings.retrieval_chroma_path == tmp_path / "index"
    assert settings.retrieval_collection == "custom_sources"
    assert settings.retrieval_top_k == 6
    assert settings.retrieval_min_score == 0.18

    # Blank optional values fall back to the safe defaults.
    monkeypatch.setenv("RETRIEVAL_CHROMA_PATH", "")
    monkeypatch.setenv("RETRIEVAL_MIN_SCORE", "")
    monkeypatch.setenv("LLM_PROVIDER", "")
    defaults = Settings.from_env()
    assert defaults.llm_provider == "none"
    assert defaults.retrieval_min_score == 0.47
    assert defaults.retrieval_chroma_path.name == "chroma"
    assert defaults.retrieval_chroma_path.parent.name == "data"

    monkeypatch.setenv("RETRIEVAL_TOP_K", "many")
    with pytest.raises(ValueError, match="RETRIEVAL_TOP_K"):
        Settings.from_env()
    monkeypatch.setenv("RETRIEVAL_TOP_K", "4")
    monkeypatch.setenv("LLM_PROVIDER", "mystery")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        Settings.from_env()


def test_gemini_without_key_starts_safely_as_unconfigured(make_client):
    client = make_client(llm_provider="gemini", llm_model="gemini-2.5-flash")
    health = client.get("/api/health").json()
    assert health["providers"]["llm"] == {
        "configured": "gemini",
        "active": "gemini:gemini-2.5-flash(unconfigured)",
    }
    call_id = _start(client)["call_id"]
    _key(client, call_id, "2")
    answered = _say(client, call_id, "My father has a nosebleed")
    assert answered["guidance_mode"] == "llm_fallback"
    assert "108 or 112" in answered["speech"]["text"]


def test_open_calls_from_previous_run_are_closed_on_startup(make_client, tmp_path):
    db_path = tmp_path / "restart.sqlite3"
    first_client = make_client(database_path=db_path)
    call_id = _start(first_client)["call_id"]
    _key(first_client, call_id, "2")
    _say(first_client, call_id, "I have a minor cut on my finger")

    # A new app instance simulates a server restart: in-memory sessions are gone,
    # so the SQLite row left in 'answered' must be closed on startup.
    second_client = make_client(database_path=db_path)
    dashboard = second_client.get("/api/dashboard").json()
    assert dashboard["stats"]["active_calls"] == 0
    assert dashboard["stats"]["total_calls"] == 1
    assert dashboard["stats"]["completed_calls"] == 1
    assert dashboard["recent_calls"][0]["call_id"] == call_id
    assert dashboard["recent_calls"][0]["state"] == "ended"
    assert dashboard["recent_calls"][0]["ended_at"] is not None
    assert second_client.get(f"/api/calls/{call_id}").status_code == 404
