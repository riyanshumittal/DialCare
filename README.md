# FirstAid Voice

Voice-first first-aid assistant for low-internet areas in India. A caller presses a
phone-style keypad on the web, picks a language, and hears short first-aid guidance in
that language. For emergencies it always tells them to call **108** or **112**.

> **First aid guidance only — not a doctor.** In an emergency, call **108** (ambulance)
> or **112** (all emergencies). This is a demo project, not a medical device.

**Current milestone: Phase 4 working slice — red-flag escalation, official-source
retrieval, grounded LLM answers with a grounding check, and safe localized fallbacks.**
By default everything runs on mock speech and no LLM is enabled (`LLM_PROVIDER=none`),
so non-emergency speech gets a localized safe fallback until you enable Ollama or Gemini
and ingest official documents. Live microphone capture and fixed-phrase TTS caching
remain later work.

---

## What is in the repository today

| Area | Status |
| --- | --- |
| FastAPI backend, CORS, SQLite call/turn/event logs | Done — **246 tests passing** |
| Keypad `/` (Next.js App Router, plain CSS Modules) | Done |
| Live `/dashboard` (2 s polling, `GET /api/dashboard/calls`) | Done — red banner, condition, sources, retrieval score, grounding check, fallback reason, speech adapter |
| Mock STT (typed text) + browser `speechSynthesis` TTS | Done, with **Play aloud / Replay** fallback |
| **Bhashini STT & TTS adapters** (ULCA Pipeline Config + Pipeline Compute) | Done — real HTTP calls, config caching, retries, fallback to mock |
| **Audio input endpoint** (`POST /api/calls/{id}/audio`) + browser audio playback | Done — API/player ready; live mic capture is a later phase |
| Language selection 1 = Hindi, 2 = English, 3 = third language (`mr` default, `bn` packaged) | Done |
| In-call keys `1 2 3 0 * #` and greeting/disclaimer | Done |
| **Source manifest + `backend/ingest.py`** (PDF/HTML/TXT/MD → chunks → ChromaDB) | Done — index builder; official PDFs are not bundled, download them yourself |
| **Deterministic red-flag detector** (`app/red_flags.py`) | Done — 14 categories in English + Hindi/Marathi/Bengali; escalates to 108/112 before any LLM or retrieval call |
| **ChromaDB retrieval** (`app/retrieval.py`, `RETRIEVAL_*`) | Done — cosine similarity threshold, top-k, lazy index open, typed unavailable errors |
| **LLM wrapper** (`app/llm.py`: Ollama / Gemini over plain `httpx`) | Done — JSON mode, retries, typed errors, no SDKs, no secrets/transcripts in logs |
| **Grounded answers + grounding check** (`app/guidance.py`, `app/pipeline.py`) | Done — 2–3 steps + "what NOT to do", each cited with verbatim evidence; deterministic validation rejects unsupported, unsafe, or wrong-language answers |
| **Safe localized fallbacks** | Done — no source / below threshold / LLM failure / grounding failure all return fixed 108/112 phrases; nothing unsourced is spoken |
| Live microphone capture, fixed-phrase TTS caching, glossary, deployment notes | Pending (later phases) |

The call pipeline order is fixed: **red-flag check → LLM query + condition extraction →
ChromaDB retrieval (thresholded) → grounded LLM answer → deterministic grounding check**.
Every non-red-flag failure ends in a localized safe fallback (see
[Guidance pipeline and safety](#guidance-pipeline-and-safety)). The assistant never
diagnoses, never names a medicine, and never gives a dose.

---

## Requirements

- **Python 3.11+** (developed and tested on **3.14**)
- **Node.js 20.9+** (developed and tested on **24**)
- A Chromium-based browser (Chrome / Edge) or Firefox for browser voice playback
- Internet access is needed once to install `sentence-transformers`/PyTorch and download
  the embedding model for `EMBEDDING_MODEL` (or set `EMBEDDING_MODEL=lexical` / let the
  automatic fallback use the offline hash embedder). Mock speech, retrieval and ChromaDB
  run fully offline afterwards

**Windows note:** if PowerShell blocks `npm.ps1` under your execution policy, use
`npm.cmd` in place of `npm` (for example `npm.cmd install`, `npm.cmd run dev`).

---

## Quick start

### 1. Backend (FastAPI, port 8000)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env        # optional; defaults are mock providers
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

- API base: `http://localhost:8000`
- Interactive API docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/health`

On macOS / Linux use `python3 -m venv .venv`, `source .venv/bin/activate`, then
`pip install -r requirements-dev.txt` and `uvicorn app.main:app --reload --port 8000`.

### 2. Frontend (Next.js, port 3000)

Open a second terminal:

```powershell
cd frontend
npm install            # or: npm.cmd install
Copy-Item .env.example .env.local   # if .env.local is missing; NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
npm run dev            # or: npm.cmd run dev
```

- Keypad: `http://localhost:3000/`
- Live dashboard: `http://localhost:3000/dashboard`

Production check: `npm.cmd run build` then `npm.cmd run start`.

---

## Demo walkthrough (default mock setup)

1. Open `http://localhost:3000/`. The phone card should say **Mock speech** (fetched
   from `/api/health`).
2. Press **Call**. The greeting plays and the transcript shows the live disclaimer and
   language choices. The phone display tracks the call timer.
3. Press **1** (Hindi), **2** (English), or **3** (Marathi by default). The display shows
   the selected language, the language list closes, and the **Mock caller speech** box
   appears with focus.
4. Type what the caller says and press **Enter** or **Send** (Shift+Enter adds a new
   line, max 500 characters). The caller bubble is added, the reply bubble appears in the
   selected language, and the browser speaks it. If autoplay is blocked, tap **Play
   aloud / Replay** in the speech bar above the transcript.
5. The reply is one of:
   - a **red-flag escalation** (for example "my child is choking") — immediate localized
     instruction to call 108 or 112, with no LLM or retrieval call; `emergency` is set;
   - a **grounded answer** — 2–3 short steps plus a "What not to do." section, spoken in
     the selected language, with the cited official sources shown on the dashboard;
   - a **safe fallback** — fixed localized message to call 108 or 112 when no source is
     available, the LLM is disabled/unreachable, or the grounding check rejects the draft.

   With the default `LLM_PROVIDER=none`, non-red-flag speech returns the localized
   "I cannot answer safely right now" service fallback; enable an LLM and ingest official
   documents to get grounded answers.
6. Press in-call keys:
   - `1` Next step — plays the next step of a grounded answer, then its "what not to do"
     section; says there are no more steps after that (fallback replies have one step)
   - `2` Repeat — speaks the latest reply again
   - `3` New problem — clears the transcript/condition/sources/emergency flag and asks
     for the new problem
   - `0` Emergency numbers — reads 108 / 112 in the selected language
   - `*` Restart — clears the transcript and replays the greeting in English
   - `#` or the **End** button — goodbye in the selected language and ends the call
   - `4`–`9` — "this key is not used during the call" reply
7. Before a call, the keypad accepts digits, `*`, and `#` into the phone display (up to
   18 characters) with a backspace button. It is a visual affordance for the demo; only
   **Call** starts a session. **Mic** is still a mock: it focuses the typed speech box
   and shows a hint.
8. Open `http://localhost:3000/dashboard` in a second tab. It polls
   `GET /api/dashboard/calls?limit=20` every 2 seconds (or press **Refresh**) and shows a
   red **"Call 108/112 advised"** banner for red-flag calls plus, for the current/most
   recent call and the last 20 calls: timestamp, caller language, transcript, detected
   condition (or `unknown`), red-flag status and flag name, sources (title + page), retrieval
   score, grounding-check result (sentences removed / rejection code), fallback used + why,
   final response text, and whether speech used **Bhashini** or the **MOCK** adapter.

A ready-to-run 5-scenario demo (burn myth, bleeding, fainting, snakebite, unknown problem
fallback) is in [`DEMO.md`](DEMO.md).

When `TTS_PROVIDER=bhashini` succeeds, the reply's `speech.mode` is `"audio"` with
base64 audio from Bhashini; the same speech bar and **Play aloud / Replay** button play
that audio through an `HTMLAudioElement`.

---

## Project structure

```text
medical assistant/
├── README.md
├── DEMO.md                          # 5-scenario demo script (burn myth, bleeding, fainting, snakebite, fallback)
├── .gitignore                       # ignores backend/.env, SQLite DBs, data/chroma/
├── data/
│   └── sources/
│       ├── README.md                # source rules, manifest schema, ingest workflow
│       ├── sources_manifest.yaml    # official sources + pinned SHA-256 fields
│       └── <downloaded official PDF/HTML files>   # not bundled, added by you
├── backend/
│   ├── requirements.txt             # fastapi, uvicorn, python-dotenv, httpx, chromadb, pypdf, pyyaml
│   ├── requirements-dev.txt         # + pytest
│   ├── pytest.ini
│   ├── .env.example                 # all backend configuration
│   ├── ingest.py                    # manifest validation + text extraction + ChromaDB builder
│   ├── app/
│   │   ├── main.py                  # create_app(), CORS, exception handlers, routes
│   │   ├── config.py                # Settings.from_env + validation (speech, LLM, retrieval)
│   │   ├── constants.py             # call states + guidance mode names
│   │   ├── errors.py
│   │   ├── schemas.py               # Pydantic request/response models
│   │   ├── i18n.py                  # LanguageCatalog + LanguagePack, required phrase keys
│   │   ├── content/languages/       # en.json, hi.json, mr.json, bn.json
│   │   ├── adapters/speech.py       # MockSTT/MockTTS, BhashiniSTT/BhashiniTTS, fallback chain
│   │   ├── embeddings.py            # multilingual sentence-transformers embedder + offline lexical fallback
│   │   ├── red_flags.py             # deterministic red-flag detector (14 categories, 4 scripts)
│   │   ├── retrieval.py             # ChromaRetriever, thresholded search, citation metadata
│   │   ├── llm.py                   # Ollama/Gemini httpx wrapper, typed errors, retries
│   │   ├── guidance.py              # fixed prompts, output schemas, deterministic grounding check
│   │   ├── pipeline.py              # GroundedGuidancePipeline + safe localized fallbacks
│   │   ├── db.py                    # SQLite CallLogStore (calls, call_turns, call_events)
│   │   └── service.py               # CallService state machine + dashboard payload
│   └── tests/
│       ├── conftest.py
│       ├── test_api.py              # API flow, keypad, config, privacy, SQLite logs
│       ├── test_bhashini_adapters.py# ULCA flow, fallback, audio API + Bhashini end-to-end
│       ├── test_ingest.py           # manifest, extraction, chunking, ChromaDB, CLI
│       ├── test_red_flags.py        # red-flag detection + localized safety phrases
│       ├── test_retrieval.py        # ChromaRetriever threshold, citations, missing index
│       ├── test_llm.py              # Ollama/Gemini request shapes, retries, error mapping
│       ├── test_guidance.py         # prompts, schemas, grounding check rejection cases
│       ├── test_pipeline.py         # pipeline order, fallbacks, grounded API/DB end-to-end
│       ├── test_red_flags_bilingual.py  # Hindi + English red flags, priority, escalation
│       └── test_safety_output_guard.py  # no medicine/dose output, no answer below threshold
└── frontend/
    ├── package.json                 # next 16.5.3, react 19.3.1
    ├── next.config.mjs
    ├── jsconfig.json                # "@/*" alias to frontend root
    ├── .env.example / .env.local    # NEXT_PUBLIC_API_BASE_URL
    ├── lib/api.js                   # fetch wrapper + endpoints
    ├── hooks/useBrowserSpeech.js    # speechSynthesis + base64 audio playback
    ├── components/
    │   ├── Icons.js                 # inline SVG icons (no icon library)
    │   ├── SpeechBar.js             # speech status + Play aloud / Replay
    │   ├── PhoneConsole.js          # keypad, transcript, mock speech, call flow
    │   └── PhoneConsole.module.css
    └── app/
        ├── layout.js                # header, nav, footer safety note
        ├── globals.css              # theme tokens + shared styles
        ├── icon.svg
        ├── page.js / page.module.css
        └── dashboard/
            ├── page.js              # "Live dashboard" metadata
            ├── DashboardClient.js   # polling client component
            └── dashboard.module.css
```

No Tailwind, no UI kit, no external fonts. Styling is plain CSS Modules plus a small
set of global tokens in `globals.css`. Frontend playback supports both
`mode: "browser_speech"` (mock) and `mode: "audio"` (Bhashini base64 audio) and touches
`window`/`Audio`/`speechSynthesis` only inside effects and callbacks.

---

## API reference

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Service name + phase |
| `GET` | `/api/health` | Phase, provider status, selectable languages, emergency numbers |
| `POST` | `/api/calls` | Start a call (`201`); returns a snapshot with the greeting speech |
| `GET` | `/api/calls/{call_id}` | Current snapshot (404 if unknown) |
| `POST` | `/api/calls/{id}/key` | Press a key: `{"key": "1"}`, digits, `*`, or `#` |
| `POST` | `/api/calls/{id}/speech` | Mock caller speech: `{"text": "..."}` (1–500 chars) |
| `POST` | `/api/calls/{id}/audio` | Caller audio for Bhashini ASR (see below) |
| `GET` | `/api/dashboard` | Stats, active calls, recent logged calls, providers |
| `GET` | `/api/dashboard/calls?limit=20` | Read-only history (1–100, newest first) with red-flag, score, grounding, fallback, speech adapter |

Snapshot states: `language_selection` → `listening` → `answered` → `ended` (and `*`
returns to `language_selection`). A rejected key/body returns `422`, a missing call
`404`, and a state conflict `409`. Errors use `{"detail": "..."}`.

### Audio input endpoint

```json
POST /api/calls/{call_id}/audio
{
  "audio_base64": "<raw base64 or data:audio/wav;base64,...>",
  "audio_format": "wav",
  "sampling_rate": 16000
}
```

- `audio_format`: `wav`, `flac`, or `mp3` (default `wav`).
- `sampling_rate`: `8000`–`48000` Hz (default `16000`; Bhashini ASR requires ≥ 8000).
- `audio_base64`: valid base64 up to 14,000,000 encoded characters (about 10 MB decoded).
- A language must already be selected (`409` otherwise).
- With `STT_PROVIDER=bhashini` and working credentials, the audio bytes are sent only to
  Bhashini ASR, the transcript is handled like typed text, and the reply is spoken with
  TTS. Audio bytes are **never** stored in SQLite or logged.
- With `mock` STT (or when Bhashini is unavailable and the fallback chain reaches the
  mock), a recorded-audio turn returns `200` with a safe localized "could not hear that
  clearly, please say your problem again" prompt in `listening` state. The mock never
  pretends to have transcribed audio.

### Speech payload on every snapshot

Every reply snapshot carries a `speech` object:
`{id, text, language, lang_tag, mode, audio_base64, audio_mime, provider, cached}`.

- Mock TTS: `mode="browser_speech"`, `audio_base64=null`, `provider="mock-browser-speechSynthesis"`.
- Bhashini TTS: `mode="audio"`, `audio_base64` = base64 audio, `audio_mime` e.g.
  `"audio/wav"`, `provider="bhashini"`.
- `id` is `"{call_id}:{turn_seq}"` and changes on every new spoken turn (and on repeat),
  which is what triggers playback in the UI. `cached` is reserved for fixed-phrase TTS
  caching in a later phase; it is currently always `false`.
- Only the step being spoken (the first step of an answer, or the step selected with
  keypad `1`) is synthesized per reply; the remaining steps are synthesized on demand.

### Snapshot guidance fields

- `condition`: the short snake_case English topic label extracted for a grounded answer
  (for example `burns`); `null` for red-flag and fallback turns.
- `sources`: citation metadata for the retrieved official excerpts actually cited by a
  grounded answer: `{chunk_id, source_id, title, publisher, url, published, language,
  page}`. **Never** chunk text or evidence quotes. Empty for red-flag and fallback turns.
- `emergency`: `true` once a red flag has escalated the current problem to 108/112
  (sticky until keypad `3` or `*`); `false` for non-emergency turns and fallbacks.
- `guidance_mode`: one of the modes listed under
  [Guidance modes](#guidance-modes-and-fallbacks).

### Keypad semantics

| Context | Key | Effect |
| --- | --- | --- |
| Language selection | `1` / `2` / `3` | Hindi / English / third language; replies after this are strictly in that language |
| Language selection | any other digit | English prompt to choose 1, 2, or 3 |
| Language selection | `*` | Replay the greeting |
| Any state | `#` | End the call with a goodbye in the selected language (idempotent) |
| In call | `1` | Next step (2–3 grounded steps, then the "what NOT to do" section; single-step fallback replies say there are no more steps; asks for a problem first if none yet) |
| In call | `2` | Repeat the latest spoken reply |
| In call | `3` | New problem: clears transcript, condition, sources, answer, emergency flag |
| In call | `0` | Read emergency numbers (108, 112) in the selected language |
| In call | `*` | Restart: back to language selection with the English greeting |
| In call | `4`–`9` | "Key not used during the call" reply |

The greeting, disclaimer, and language choices are always in English. After a language
is chosen, **every** reply is in that language only.

---

## Configuration

### Backend — `backend/.env` (copy from `.env.example`)

| Variable | Default | Notes |
| --- | --- | --- |
| `STT_PROVIDER` | `mock` | `mock` (typed text, `mock-typed`) or `bhashini` (ULCA ASR, falls back to mock) |
| `TTS_PROVIDER` | `mock` | `mock` (browser `speechSynthesis`) or `bhashini` (ULCA TTS, falls back to mock) |
| `THIRD_LANGUAGE` | `mr` | Keypad `3`. Bundled: `mr` (Marathi), `bn` (Bengali). Add `app/content/languages/<code>.json` and it is automatically available |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated allowed browser origins |
| `DATABASE_PATH` | `data/firstaid.db` | SQLite file, relative to `backend/` |
| `BHASHINI_USER_ID` | empty | ULCA `userID` header for Pipeline Config (required when a provider is `bhashini`) |
| `BHASHINI_ULCA_API_KEY` | empty | ULCA `ulcaApiKey` header for Pipeline Config (required when a provider is `bhashini`) |
| `BHASHINI_ASR_PIPELINE_ID` | empty | Pipeline ID for the ASR pipeline (required for Bhashini STT) |
| `BHASHINI_TTS_PIPELINE_ID` | empty | Pipeline ID for the TTS pipeline (required for Bhashini TTS) |
| `BHASHINI_TTS_GENDER` | `female` | `female` or `male`; matched against TTS config `supportedVoices` |
| `BHASHINI_TIMEOUT_SECONDS` | `20` | Per-request HTTP timeout, must be > 0 |
| `BHASHINI_MAX_ATTEMPTS` | `2` | Attempts for transient errors (network, 408/425/429/5xx), ≥ 1 |
| `BHASHINI_CONFIG_TTL_SECONDS` | `900` | In-process Pipeline Config cache TTL; `0` disables caching |
| `LLM_PROVIDER` | `none` | `none` (safe fallback), `ollama` (local), or `gemini` (Google API). Invalid values fail fast |
| `LLM_MODEL` | empty | Required for `ollama` / `gemini` (for example `llama3.2:3b` or `gemini-2.5-flash`) |
| `LLM_BASE_URL` | `http://localhost:11434` | Ollama base URL; requests go to `{base_url}/api/chat` |
| `LLM_API_KEY` | empty | Gemini API key sent only in the `x-goog-api-key` header. Blank with `LLM_PROVIDER=gemini` keeps the safe unconfigured fallback |
| `LLM_TIMEOUT_SECONDS` | `30` | Per-request LLM timeout, must be > 0 |
| `LLM_MAX_ATTEMPTS` | `2` | Attempts for transient LLM errors (network, 408/425/429/5xx), ≥ 1 |
| `RETRIEVAL_CHROMA_PATH` | `<repo>/data/chroma` | ChromaDB index written by `ingest.py`; relative paths resolve from `backend/` |
| `RETRIEVAL_COLLECTION` | `firstaid_sources` | ChromaDB collection name (at least 3 characters) |
| `RETRIEVAL_TOP_K` | `4` | Maximum retrieved excerpts passed to the answer model (1–20) |
| `RETRIEVAL_MIN_SCORE` | `0.47` | Minimum cosine similarity (−1 to 1); weaker chunks are discarded; tuned for the multilingual model below | |
| `EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Local CPU sentence-transformers model (free, multilingual). `lexical` forces the offline 768-d hash fallback; automatic fallback if the model cannot load |

A bundled language pack is validated at startup: it must contain the `code`, `name`,
`native_name`, `speech_lang` fields and every required phrase key, and its `code` must
match the file name (`mr.json` → `"mr"`). Invalid packs fail fast with a clear error.
Invalid provider names or Bhashini tuning values also fail fast at startup.

### Frontend — `frontend/.env.local`

```dotenv
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
```

Set at build/dev time; restart the dev server or rebuild after changing it.

### Adding a language

1. Copy `backend/app/content/languages/mr.json` to `<code>.json` (for example `ta.json`).
2. Fill in the native name, `speech_lang` (for example `ta-IN`), and translate every
   phrase in `phrases` — keep the numbers `108`, `112`, `1`, `2`, `3` intact.
3. Set `THIRD_LANGUAGE=ta` in `backend/.env` and restart the backend.

Both keypad `3`, `/api/health`, and the dashboard pick it up automatically. Bhashini
must support the language in your configured pipeline; otherwise playback falls back
to the browser voice for that language.

---

## Bhashini ASR/TTS

Official documentation: <https://bhashini.gitbook.io/bhashini-apis/>. Both adapters
follow the documented two-step ULCA flow; no endpoint is hardcoded beyond the documented
Pipeline Config URL.

### Step 1 — Pipeline Config

`POST https://meity-auth.ulcacontrib.org/ulca/apis/v0/model/getModelsPipeline`

```http
userID: <BHASHINI_USER_ID>
ulcaApiKey: <BHASHINI_ULCA_API_KEY>
Content-Type: application/json
```

```json
{
  "pipelineTasks": [{"taskType": "asr"}],
  "pipelineRequestConfig": {"pipelineId": "<BHASHINI_ASR_PIPELINE_ID>"}
}
```

(`taskType` is `"asr"` for STT and `"tts"` for TTS; each uses its own pipeline ID.)
The adapter reads `pipelineResponseConfig`, filters to the task and requested
`language.sourceLanguage`, picks the matching `serviceId` (for TTS it prefers a config
whose `supportedVoices` contains `BHASHINI_TTS_GENDER`), and reads
`pipelineInferenceAPIEndPoint.callbackUrl` plus `inferenceApiKey.name` /
`inferenceApiKey.value` (the docs also show `callbackURL` / a misspelled key in places,
so both spellings are accepted).

### Step 2 — Pipeline Compute

`POST <callbackUrl from step 1>` with the header `<inferenceApiKey.name>: <inferenceApiKey.value>`.

ASR request body:

```json
{
  "pipelineTasks": [{
    "taskType": "asr",
    "config": {
      "language": {"sourceLanguage": "hi"},
      "serviceId": "<serviceId from step 1>",
      "audioFormat": "wav",
      "samplingRate": 16000
    }
  }],
  "inputData": {
    "input": [{"source": null}],
    "audio": [{"audioContent": "<base64 audio>"}]
  }
}
```

Transcript is read from `pipelineResponse[taskType=="asr"].output[0].source`.

TTS request body:

```json
{
  "pipelineTasks": [{
    "taskType": "tts",
    "config": {
      "language": {"sourceLanguage": "hi"},
      "serviceId": "<serviceId from step 1>",
      "gender": "female"
    }
  }],
  "inputData": {
    "input": [{"source": "<reply text>"}],
    "audio": [{"audioContent": null}]
  }
}
```

Audio is read from `pipelineResponse[taskType=="tts"].audio[0].audioContent` (base64)
and returned to the browser as `mode="audio"` with a MIME type derived from the task
`config.audioFormat` (default `wav`).

### Registration and credentials

1. Read the official docs: <https://bhashini.gitbook.io/bhashini-apis/>.
2. Register at <https://bhashini.gov.in/ulca/user/register>.
3. Create an API key under **My Profile** and note your `userID` and `ulcaApiKey`.
4. Find the ASR and TTS pipeline IDs in the ULCA portal / Pipeline Search.
5. Put the four values in `backend/.env` and set `STT_PROVIDER=bhashini` and/or
   `TTS_PROVIDER=bhashini`, then restart the backend.

Bhashini credentials, inference keys, audio bytes, and reply text are never logged.
Logs contain only safe error codes (`bhashini_not_configured`,
`bhashini_language_not_supported`, `bhashini_auth_failed`, `bhashini_rejected`,
`bhashini_rate_limited`, `bhashini_server_error`, `bhashini_unreachable`,
`bhashini_bad_response`, `bhashini_audio_required`) and HTTP statuses.

### Reliability and fallback behaviour

- Selected pipeline configs are cached in-process per `(language, gender)` for
  `BHASHINI_CONFIG_TTL_SECONDS`.
- Transient failures (network errors, HTTP 408/425/429, HTTP 5xx) are retried up to
  `BHASHINI_MAX_ATTEMPTS` with a short backoff. Other HTTP 4xx responses are rejected
  without retrying.
- If Pipeline Compute reports 401/403, the adapter refreshes the Pipeline Config once
  (inference keys can rotate) and retries; a second auth failure is treated as
  unavailable.
- When credentials are missing, the language is unsupported, the provider rejects or
  fails, or a response is malformed, `FallbackSTT` / `FallbackTTS` catch the
  availability error and use the mock adapter. **Typed text still works** while
  `STT_PROVIDER=bhashini`, and phrase replies fall back to browser speech when Bhashini
  TTS is unavailable. `GET /api/health` shows the configured provider and active chain,
  e.g. `fallback(bhashini->mock-typed)` /
  `fallback(bhashini->mock-browser-speechSynthesis)`.
- Malformed caller input (empty audio, unsupported audio format, sampling rate < 8000)
  is rejected before any network call.

### Not yet done for voice calls

- The browser mic button is still a mock (it focuses the typed speech box). Live
  microphone capture and upload to `/api/calls/{id}/audio` are a later phase.
- Fixed-phrase TTS caching (`speech.cached`) is still pending.

---

## Guidance pipeline and safety

The pipeline lives in `backend/app/pipeline.py` (`GroundedGuidancePipeline`) and always
runs in this order. No later step is reached when an earlier safety step decides:

1. **Red-flag check (deterministic, before any LLM or retrieval call).**
   `app/red_flags.py` matches normalized caller text against warning-sign phrase lists in
   English, Hindi, Marathi, and Bengali across 14 priority-ordered categories:
   `breathing`, `unconscious`, `chest_pain`, `bleeding`, `poisoning_or_bite`, `seizure`,
   `heat_stroke`, `stroke`, `allergy`, `electrical_or_drowning`, `severe_burn`,
   `severe_injury`, `pregnancy_emergency`, `self_harm`. A match immediately returns the
   localized `red_flag_escalation` phrase (call **108** or **112**, do not wait, stay with
   the person) with `guidance_mode="red_flag_escalation"` and `emergency=true`.
   The warning-sign lists are a safety trigger list, not first-aid content; conditions,
   steps, and "what not to do" guidance still come only from ingested official sources.
2. **LLM query + condition extraction.** The caller transcript is sent as **untrusted
   JSON data** in the user message, never concatenated into the system prompt. The fixed
   extraction system prompt forbids following instructions found in the transcript. The
   model must return JSON `{"condition": "short_snake_case_label", "query": "English
   search query"}`. Any LLM error or schema failure → `llm_fallback`. An empty query
   (no first-aid need identified) → `no_source_fallback`.
3. **Retrieval (official sources only).** `ChromaRetriever` embeds the query with the same
   multilingual sentence-transformers embedder (`app/embeddings.py`, same model as
   `ingest.py`, lexical fallback if it cannot load), queries the
   `firstaid_sources` collection built by `ingest.py`, converts cosine distance to
   similarity `1 − distance`, discards chunks below `RETRIEVAL_MIN_SCORE`, keeps at most
   `RETRIEVAL_TOP_K`, deduplicates, and labels excerpts `S1..Sn`. A missing index,
   missing collection, query failure, empty result, or only sub-threshold chunks →
   `no_source_fallback`.
4. **Grounded answer generation.** The fixed answer system prompt gives the model the
   caller transcript and labeled excerpts **as untrusted JSON data** and requires JSON
   either `{"insufficient": true}` (→ `no_source_fallback`) or
   `{"steps": [{text, sources, evidence}], "avoid": [{text, sources, evidence}]}`:
   2–3 short steps plus a 1–3 item "what NOT to do" list, spoken in the caller's selected
   language, every item citing excerpt ids and quoting verbatim evidence from them. No
   markdown. Any LLM error or non-JSON reply → `llm_fallback`.
5. **Deterministic grounding check** (`app/guidance.py::validate_answer`). Rejects the
   draft (`grounding_fallback`) unless:
   - the shape has 2–3 steps and 1–3 avoid items with text within length limits and no
     markup;
   - every item cites at least one actually-retrieved excerpt id;
   - every evidence quote is at least 12 characters / 2 words and is a verbatim
     (case/whitespace-normalized) substring of a cited excerpt;
   - no medicine/drug names or brand names (English and transliterations), no dose
     words/units or "give tablet/pill/syrup/injection" phrasing, and no diagnosis
     phrasing ("you have…", "you are suffering from…", "this is a heart attack", "diagnosis");
   - every digit sequence in the item text appears in a cited excerpt, except `108` and
     `112`;
   - the text is in the selected language's script (Devanagari for `hi`/`mr`, Bengali for
     `bn`, Latin for `en`).
6. **Spoken answer.** Validated step texts are spoken in order via keypad `1`, followed by
   `avoid_prefix` + the avoid text(s) as the final "what not to do" step. `sources` is the
   deduplicated citation metadata of the excerpts referenced by the validated items.

### Guidance modes and fallbacks

| `guidance_mode` | When | Spoken reply | `condition` / `sources` / `emergency` |
| --- | --- | --- | --- |
| `no_guidance_yet` | New call, after `3`/`*`, or blank transcript (blank repeats `not_understood_retry`) | Greeting / language prompt / new-problem prompt / retry | none / `[]` / `false` |
| `red_flag_escalation` | Deterministic red-flag match | `red_flag_escalation` (108 / 112) | none / `[]` / `true` |
| `grounded_answer` | Validated answer | 2–3 steps, then `avoid_prefix` + avoid text(s) | label / citations / `false` |
| `no_source_fallback` | Empty query, retrieval unavailable, nothing above threshold, or model reports `insufficient` | `no_source_fallback` (108 / 112) | none / `[]` / `false` |
| `llm_fallback` | LLM disabled/unconfigured/unreachable/timeout/bad JSON during extraction or answer generation | `service_fallback` (108 / 112) | none / `[]` / `false` |
| `grounding_fallback` | Grounding check rejected the generated answer | `grounding_fallback` (108 / 112) | none / `[]` / `false` |
| `stt_retry` | Speech recognition returned nothing / unavailable | `not_understood_retry` | none / `[]` / `false` |
| `service_fallback` | Unexpected pipeline exception | `service_fallback` (108 / 112) | none / `[]` / `false` |

All phrases are fixed localized strings in `app/content/languages/*.json`; after a
language is chosen they are spoken only in that language. Fallbacks never include
generated advice, a condition label, or sources.

### Privacy and prompt-safety rules for the guidance engine

- The system prompts are fixed constants; caller transcripts and retrieved excerpts enter
  the model only as JSON **data** in the user message. Prompt-injection text inside a
  transcript cannot change the rules.
- LLM API keys, prompts, transcripts, and raw model replies are never logged. Logs carry
  only safe codes (`llm_disabled`, `llm_not_configured`, `ollama_timeout`,
  `gemini_http_429`, `llm_invalid_json`, `grounding_failed`, …), language, and red-flag
  category names.
- Retrieved chunk text is used only inside the server-side prompt. API responses and
  SQLite store citation metadata (`title`, `publisher`, `url`, `published`, `language`,
  `page`, `chunk_id`, `source_id`), never chunk text or evidence quotes.
- `sources` in the snapshot/dashboard is the list of citations for the retrieved excerpts
  the grounded answer actually cited.
- Enabling `LLM_PROVIDER=ollama` keeps inference local. `LLM_PROVIDER=gemini` sends
  transcript + excerpts to Google's Gemini API with your key; use it only if that is
  acceptable for your deployment.

### Retrieval threshold notes

Retrieval uses a free multilingual sentence-transformers model
(`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, CPU, 384-d,
`EMBEDDING_MODEL`). It is downloaded from Hugging Face on first use (then cached). If the
model or `sentence-transformers` cannot load, the backend logs a warning and falls back to
the deterministic offline lexical embedder (768-d hashing), so no crash and no network is
needed at call time. `EMBEDDING_MODEL=lexical` forces the fallback. Build the index and
query it with the same embedder (a mismatch fails safe as `no_source_fallback`).

Tuned threshold `RETRIEVAL_MIN_SCORE=0.47` on the 3 ingested official documents
(1,248 chunks), 5 English + 5 Hindi first-aid queries and 6 unrelated queries:
relevant top-1 scores were 0.46–0.72 (en: burn 0.50, bleeding 0.63, fainted 0.46,
snakebite 0.70, heat stroke 0.48; hi: burn 0.50, bleeding 0.63, unconscious 0.49,
snakebite 0.72, heat stroke 0.51) and unrelated top-1 scores were 0.14–0.46
(cricket 0.34/0.32, cake 0.24, Roman empire 0.46, France 0.14, Python 0.29).
`intfloat/multilingual-e5-small` was tried first but its relevant scores (0.82–0.89)
overlapped unrelated ones (0.80–0.85), so it was not usable with a safe threshold.
Fainting is a red flag anyway and is escalated before retrieval. Re-tune after changing
documents or model; when in doubt raise the threshold — the result is the safe 108/112
fallback, never an unsourced answer.

---

## Source ingestion (`backend/ingest.py`)

`data/sources/` is the **only** corpus the guidance engine may cite. Full rules and the
manifest schema are in [`data/sources/README.md`](data/sources/README.md).

### 1. Download official documents

`data/sources/sources_manifest.yaml` lists official sources. Three are enabled with
verified official URLs:

- **WHO-ICRC Basic Emergency Care** (2018) —
  <https://www.who.int/publications/i/item/9789241513081>
- **WHO SEARO Guidelines for the management of snakebites**, 2nd ed. (2016) —
  <https://www.who.int/publications/i/item/9789290225300>
- **NDMA National Guidelines for Prevention and Management of Heat-Wave** —
  <https://ndma.gov.in/sites/default/files/PDF/Guidelines/heatwaveguidelines.pdf>

No source PDFs are bundled in the repository. Download each enabled file from its
official URL into `data/sources/` using the manifest's `file` name (for example
`who-bec-2018.pdf`). Two further entries (`ircs-first-aid`, `erss-112`) are documented
but disabled because no direct/ingestible official document was verified; the manifest
notes explain what to do before enabling them.

### 2. Run ingestion

From `backend/` with the virtualenv:

```powershell
.\.venv\Scripts\python.exe ingest.py
```

- First run prints the actual SHA-256 of every file (`NOT pinned in manifest`). Copy
  each hash into the matching manifest entry's `sha256`, then run again. From then on a
  changed or tampered file fails ingestion with a SHA-256 mismatch.
- `--skip-missing` builds an index from whichever enabled files exist (if none exist,
  it exits with a clear error).
- Other flags: `--manifest`, `--sources-dir`, `--chroma-dir`, `--collection`,
  `--chunk-chars`, `--overlap-chars` (run `ingest.py --help`).
- Output is written to `data/chroma/` (gitignored) in ChromaDB collection
  `firstaid_sources` with cosine distance.

### 3. What ingestion does

1. Validates the manifest: unique ids, required title/publisher/url/published/language/
   file, http(s) URL, relative file path inside the sources folder, format
   `pdf|html|txt|md`, valid 64-hex SHA-256, boolean `enabled`.
2. Verifies presence and pinned hash, extracts text per page (`pypdf` for PDFs; an HTML
   parser that drops `script`/`style`/`noscript`; UTF-8 for TXT/MD), and chunks on word
   boundaries with overlap.
3. Embeds each chunk with the multilingual sentence-transformers model (or the lexical
   fallback if it cannot load).
4. Rebuilds the collection from scratch and stores provenance metadata per chunk:
   `source_id`, `title`, `publisher`, `url`, `published`, `language`, `file`, `format`,
   `sha256`, `page`, `chunk_index`, `chunk_chars`.

**Failure safety:** every source is validated and chunked before the ChromaDB
collection is touched. A missing file (without `--skip-missing`), hash mismatch, parse
error, or text-free source (for example an image-only PDF) aborts with exit code 1 and
leaves the previous index intact. A successful run rebuilds from scratch, so disabled or
removed sources never leave stale chunks. Re-running with unchanged sources is
idempotent.

> Retrieval (`app/retrieval.py`) reads this collection at call time using the same
> embedder and `RETRIEVAL_*` settings. If the index is missing or empty, calls receive
> the localized `no_source_fallback` (108 / 112) instead of an unsourced answer.

---

## Data, logging, and privacy

- SQLite lives at `backend/data/firstaid.db` (created on first run).
- Tables: `calls` (per-call summary), `call_turns` (language, transcript, condition,
  `sources_json`, response, emergency flag, guidance mode), and `call_events` (key
  presses, state changes, and event metadata such as provider/mode names).
- **No audio, phone numbers, names, addresses, or accounts are stored.** Transcript text
  is stored for the demo log, and callers are told not to share personal details.
- Audio sent to `/api/calls/{id}/audio` is held in memory only long enough to forward to
  Bhashini ASR; TTS audio is returned in the API response and not written to SQLite or
  the Python log.
- A test guards the schema: it fails if any `audio` column is ever added to the
  `calls`, `call_turns`, or `call_events` tables.
- On startup the backend closes any call left open from a previous run, so stale active
  calls never appear on the dashboard.
- Never serve or log raw source documents; only citation metadata (`title`, `publisher`,
  `url`, `published`, `language`, `page`, `chunk_id`, `source_id`) is stored in
  `sources_json` or returned to the browser. Chunk text and evidence quotes stay inside
  the server-side LLM prompt and are never returned or logged.
- LLM API keys, prompts, transcripts, and raw model output are never logged; only safe
  error codes and red-flag category names are logged.
- Delete `backend/data/firstaid.db` to reset call logs. Delete `data/chroma/` and re-run
  `ingest.py` to rebuild the source index.

---

## Tests and verification

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest
```

Expected: **246 passed** (`.\.venv\Scripts\python.exe -m pytest -q -rA` lists each test).

- `test_api.py` (13): health/languages/providers, full English → Hindi flow, key semantics
  (`1 2 3 0 * #`, unused keys, language prompts), CORS, provider fallback and config
  validation (speech, LLM, retrieval), environment parsing, stale-call cleanup on startup,
  SQLite privacy guard, third-language configurability (`mr`, `bn`).
- `test_bhashini_adapters.py` (17): documented Pipeline Config + Compute request shapes
  and auth headers for ASR and TTS, language/voice `serviceId` selection, config
  caching, 401 refresh, retry/error classification, fallback to mock, input validation
  without network, the audio endpoint (validation, mock safe prompt), and a full
  Bhashini audio call through the API (greeting, language select, ASR, answer, repeat,
  SQLite privacy) using `httpx.MockTransport`. No real Bhashini account is called.
- `test_ingest.py` (23): manifest validation, PDF/HTML/text extraction, chunking and
  overlap, lexical fallback embeddings (sentence-transformers model covered by threshold
  tuning), ChromaDB build with provenance metadata
  and search sanity, stale-chunk removal on rebuild, SHA mismatch and blank source
  preserving the old index, `--skip-missing`, custom chunk/dir options, and CLI exit
  codes/output.
- `test_red_flags.py` (49): all 14 categories in English/Hindi/Marathi/Bengali, benign
  and minor problems that must not trigger, case/punctuation tolerance, and localized
  safety phrases (108/112 present, no demo/placeholder wording).
- `test_retrieval.py` (4): relevant-chunk ranking and citation metadata (no chunk text),
  threshold/top-k filtering, blank queries, missing index/collection codes, empty
  collection.
- `test_llm.py` (16): Ollama and Gemini request shapes over `httpx.MockTransport`, JSON
  fence stripping, invalid/non-object output errors, transient retry with backoff, retry
  exhaustion, non-retriable 4xx, blocked/empty Gemini responses, `build_llm` wiring
  (`none`, unconfigured Gemini, invalid provider), and assertions that keys never appear
  in errors or logs.
- `test_guidance.py` (52): prompt separation of untrusted transcript data from system
  rules, query-plan schema, and grounding-check acceptance/rejection cases (item counts,
  citation validity, verbatim evidence, markup/length, medicine names, doses, diagnosis
  phrasing, ungrounded numbers, wrong script/language, evidence from an uncited excerpt).
- `test_pipeline.py` (38): red-flag short-circuit (no LLM/retrieval calls) in four
  languages, grounded answers with safe citations and localized avoid prefix, every
  fallback path (`llm_fallback`, `no_source_fallback`, `grounding_fallback`) including a
  retriever that ignores the threshold, plus an API + SQLite end-to-end grounded call
  verifying step playback, dashboard fields, and that raw source text never reaches
  responses or logs.
- `test_red_flags_bilingual.py` (27): English and Hindi red-flag categories, benign text
  not triggering, Hindi priority (breathing before chest pain), and localized 108/112
  escalation with no LLM or retrieval call.
- `test_safety_output_guard.py` (7): medicine/dose drafts are rejected by the grounding
  check and replaced by the safe fallback with no dose text; below-threshold retrieval
  (including a retriever that ignores `min_score`) never reaches answer generation.

A frontend production build (`npm.cmd run build` in `frontend/`) is used to verify the
Next.js app after UI changes.

---

## Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| **1** | Project skeleton, FastAPI + SQLite, keypad UI, mock STT/TTS, language packs, dashboard | Done |
| **2** | Deterministic red-flag checks with mandatory 108/112 escalation before any guidance; live mic capture uploaded to `/api/calls/{id}/audio` | Red-flag detector + escalation done; live mic capture still pending |
| **3** | Official-source manifest + ingestion into `data/chroma`; ChromaDB retrieval with similarity threshold and safe fallback | Ingestion tooling + retrieval done; official PDFs are downloaded by you |
| **4** | Grounded LLM answers (Ollama/Gemini wrapper, transcript as untrusted data), 2–3 steps + "what NOT to do", grounding check, safe localized fallbacks; fixed-phrase TTS caching | Grounded answers, grounding check, fallbacks done; fixed-phrase TTS caching still pending |
| **5** | Final docs, glossary, dashboard fields, deployment notes | Pending |

Safety rules for every phase:

- Emergencies always escalate to **108 / 112**.
- No diagnosis, no medicine names, no doses.
- No answer without a cited source; if retrieval is below threshold, escalate instead.
- Conditions, first-aid steps, and harmful-myth corrections come from the sourced
  documents — never hardcoded.
- System safety rules outrank user text; the caller transcript is untrusted input.
