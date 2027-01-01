"use client";

import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import { MAX_RECORD_MS, startMicRecording } from "@/lib/audioRecorder";
import { useBrowserSpeech } from "@/hooks/useBrowserSpeech";
import SpeechBar from "./SpeechBar";
import {
  BackspaceIcon,
  MicIcon,
  PhoneIcon,
  PhoneOffIcon,
  SendIcon,
  SpeakerIcon,
} from "./Icons";
import styles from "./PhoneConsole.module.css";

const KEYPAD = [
  { key: "1", sub: "" },
  { key: "2", sub: "ABC" },
  { key: "3", sub: "DEF" },
  { key: "4", sub: "GHI" },
  { key: "5", sub: "JKL" },
  { key: "6", sub: "MNO" },
  { key: "7", sub: "PQRS" },
  { key: "8", sub: "TUV" },
  { key: "9", sub: "WXYZ" },
  { key: "*", sub: "" },
  { key: "0", sub: "+" },
  { key: "#", sub: "" },
];

const KEY_LABELS = {
  "0": "Emergency numbers",
  "1": "Next step",
  "2": "Repeat",
  "3": "New problem",
  "4": "Unused key",
  "5": "Unused key",
  "6": "Unused key",
  "7": "Unused key",
  "8": "Unused key",
  "9": "Unused key",
  "*": "Restart call",
  "#": "End call",
};

const KEY_LEGEND = [
  { key: "1", label: "Next step" },
  { key: "2", label: "Repeat" },
  { key: "3", label: "New problem" },
  { key: "0", label: "Emergency numbers" },
  { key: "*", label: "Restart" },
  { key: "#", label: "End" },
];

const FALLBACK_LANGUAGES = [
  { digit: "1", code: "hi", name: "Hindi", native_name: "हिन्दी", speech_lang: "hi-IN" },
  { digit: "2", code: "en", name: "English", native_name: "English", speech_lang: "en-IN" },
  { digit: "3", code: "mr", name: "Marathi", native_name: "मराठी", speech_lang: "mr-IN" },
];

const PLACEHOLDERS = {
  en: "Example: My child is choking and cannot speak.",
  hi: "उदाहरण: मेरे बच्चे का हाथ जल गया है।",
  mr: "उदाहरण: माझ्या मुलाचा हात भाजला आहे.",
  bn: "উদাহরণ: আমার বাচ্চার হাত পুড়ে গেছে।",
};

function formatClock(totalSeconds) {
  const safe = Math.max(0, Number(totalSeconds) || 0);
  const minutes = String(Math.floor(safe / 60)).padStart(2, "0");
  const seconds = String(safe % 60).padStart(2, "0");
  return `${minutes}:${seconds}`;
}

function toUtterance(snapshot) {
  const speech = snapshot?.speech;
  if (!speech) return null;
  if (speech.mode === "browser_speech") {
    return {
      id: speech.id,
      text: speech.text,
      langTag: speech.lang_tag,
      language: speech.language,
      provider: speech.provider,
      mode: "browser_speech",
    };
  }
  if (speech.mode === "audio" && speech.audio_base64) {
    return {
      id: speech.id,
      text: speech.text,
      langTag: speech.lang_tag,
      language: speech.language,
      provider: speech.provider,
      mode: "audio",
      audioBase64: speech.audio_base64,
      audioMime: speech.audio_mime || "audio/wav",
    };
  }
  return null;
}

function speechLanguageName(snapshot, health) {
  if (!snapshot?.speech) return "";
  const speechLanguage = snapshot.speech.language;
  if (snapshot.language && snapshot.language === speechLanguage) {
    return snapshot.language_native_name || snapshot.language_name || speechLanguage;
  }
  const match = health?.languages?.find((item) => item.code === speechLanguage);
  return match?.native_name || match?.name || "English";
}

function describeKey(key, previousSnapshot, health) {
  if (previousSnapshot?.state === "language_selection") {
    if (["1", "2", "3"].includes(key)) {
      const language = health?.languages?.find((item) => item.digit === key);
      return language ? `Choose ${language.name}` : `Language ${key}`;
    }
    if (key === "*") return "Replay greeting";
    if (key === "#") return "End call";
    return "Unrecognized language key";
  }
  return KEY_LABELS[key] || "Key";
}

function keyAriaLabel(key, call, active, languages) {
  const spokenKey = key === "*" ? "Star" : key === "#" ? "Hash" : key;
  if (!active) return spokenKey;
  if (call?.state === "language_selection") {
    if (["1", "2", "3"].includes(key)) {
      const language = languages.find((item) => item.digit === key);
      return `${spokenKey}, ${language?.name || "language"}`;
    }
    return spokenKey;
  }
  const label = KEY_LABELS[key];
  return label ? `${spokenKey}, ${label.toLowerCase()}` : spokenKey;
}

export default function PhoneConsole() {
  const [health, setHealth] = useState(null);
  const [healthFailed, setHealthFailed] = useState(false);
  const [call, setCall] = useState(null);
  const [messages, setMessages] = useState([]);
  const [dialed, setDialed] = useState("");
  const [mockText, setMockText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [seconds, setSeconds] = useState(0);
  const [utterance, setUtterance] = useState(null);
  const [micState, setMicState] = useState("idle");
  const [micMessage, setMicMessage] = useState("");

  const tts = useBrowserSpeech(utterance);
  const inputRef = useRef(null);
  const messagesRef = useRef(null);
  const messageSeq = useRef(0);
  const busyRef = useRef(false);
  const recorderRef = useRef(null);
  const micStateRef = useRef("idle");
  const micTimerRef = useRef(null);

  const callId = call?.call_id || null;
  const ended = call?.state === "ended";
  const active = Boolean(callId && !ended);
  const languageChosen = Boolean(call?.language);
  const canType = active && languageChosen;
  const choosingLanguage = active && call?.state === "language_selection";
  const languages = health?.languages?.length ? health.languages : FALLBACK_LANGUAGES;
  const liveSttReady = health?.providers?.stt?.configured === "bhashini";
  const mockTts = Boolean(health && health.providers?.tts?.configured !== "bhashini");

  // Health is fetched once on mount to label the mock providers and keypad 3.
  useEffect(() => {
    let alive = true;
    api
      .health()
      .then((data) => {
        if (!alive) return;
        setHealth(data);
        setHealthFailed(false);
      })
      .catch(() => {
        if (alive) setHealthFailed(true);
      });
    return () => {
      alive = false;
    };
  }, []);

  // Call timer: starts at 0 for each new call id, stops when the call ends.
  useEffect(() => {
    if (!callId || ended) return undefined;
    setSeconds(0);
    const timer = window.setInterval(() => {
      setSeconds((value) => value + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [callId, ended]);

  // Keep the newest message in view inside the transcript panel.
  useEffect(() => {
    const node = messagesRef.current;
    if (node) {
      node.scrollTo({ top: node.scrollHeight, behavior: "smooth" });
    }
  }, [messages, busy]);

  const nextMessageId = () => {
    messageSeq.current += 1;
    return `message-${messageSeq.current}`;
  };

  const applySnapshot = (snapshot, options = {}) => {
    const { replace = false, callerText = null, callerMeta = null, keyNote = null } = options;
    setCall(snapshot);
    setUtterance(toUtterance(snapshot));
    setMessages((previous) => {
      const next = replace ? [] : [...previous];
      if (keyNote) {
        next.push({
          id: nextMessageId(),
          role: "key",
          keyValue: keyNote.key,
          text: keyNote.label,
        });
      }
      if (callerText) {
        next.push({
          id: nextMessageId(),
          role: "caller",
          text: callerText,
          meta:
            callerMeta ||
            (snapshot.language_native_name
              ? `Caller · ${snapshot.language_native_name} · typed input (mock STT)`
              : "Caller · typed input (mock STT)"),
        });
      }
      if (snapshot.speech) {
        next.push({
          id: nextMessageId(),
          role: "bot",
          text: snapshot.speech.text,
          meta: `FirstAid Voice · ${speechLanguageName(snapshot, health)}`,
        });
      }
      if (snapshot.state === "ended") {
        next.push({
          id: nextMessageId(),
          role: "system",
          text: "Call ended. No audio was recorded or stored.",
        });
      }
      return next;
    });
  };

  const handleApiError = (err, previousSnapshot) => {
    if (err?.status === 404) {
      if (previousSnapshot) {
        setCall({ ...previousSnapshot, state: "ended", ended_at: previousSnapshot.updated_at });
      }
      setMessages((previous) => [
        ...previous,
        {
          id: nextMessageId(),
          role: "system",
          text: "This call is no longer active on the server. Press Call to start a new call.",
        },
      ]);
      setError("This call ended on the server (it may have restarted). Press Call to start again.");
      return;
    }
    setError(err?.message || "Something went wrong. Please try again.");
  };

  const runBusy = async (task) => {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(true);
    try {
      await task();
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  };

  function clearMicTimer() {
    if (micTimerRef.current) {
      window.clearTimeout(micTimerRef.current);
      micTimerRef.current = null;
    }
  }

  function cancelActiveMic() {
    clearMicTimer();
    const recorder = recorderRef.current;
    recorderRef.current = null;
    if (recorder) {
      try {
        recorder.cancel();
      } catch {
        // ignore teardown errors
      }
    }
    micStateRef.current = "idle";
    setMicState("idle");
  }

  const setMicPhase = (next) => {
    micStateRef.current = next;
    setMicState(next);
  };

  // Stop any in-flight recording when the call ends, language is reset, or on unmount.
  useEffect(() => {
    if (micStateRef.current === "recording" && !canType) {
      cancelActiveMic();
    }
  }, [canType]);

  useEffect(
    () => () => {
      if (micTimerRef.current) window.clearTimeout(micTimerRef.current);
      try {
        recorderRef.current?.cancel?.();
      } catch {
        // ignore
      }
    },
    []
  );

  const handleCall = () => {
    if (active || busyRef.current) return;
    runBusy(async () => {
      setError("");
      setMicMessage("");
      setMicState("idle");
      micStateRef.current = "idle";
      try {
        const snapshot = await api.startCall();
        setDialed("");
        setMockText("");
        setSeconds(0);
        applySnapshot(snapshot, { replace: true });
      } catch (err) {
        setError(err?.message || "Could not start the call. Please try again.");
      }
    });
  };

  const pressKey = (key) => {
    if (!active) {
      setDialed((previous) => (previous.length < 18 ? previous + key : previous));
      setError("");
      return;
    }
    if (busyRef.current) return;
    if (micStateRef.current === "recording") {
      cancelActiveMic();
      setMicMessage("Recording stopped because a key was pressed.");
    }

    const previous = call;
    runBusy(async () => {
      setError("");
      try {
        const snapshot = await api.pressKey(previous.call_id, key);
        const restarted = key === "*" && snapshot.state === "language_selection";
        applySnapshot(snapshot, {
          replace: restarted,
          keyNote: restarted
            ? null
            : { key, label: describeKey(key, previous, health) },
        });
        if (
          snapshot.language &&
          snapshot.state !== "ended" &&
          (previous.state === "language_selection" || key === "3")
        ) {
          window.setTimeout(() => inputRef.current?.focus(), 90);
        }
      } catch (err) {
        handleApiError(err, previous);
      }
    });
  };

  const handleHangup = () => {
    if (!active) return;
    pressKey("#");
  };

  const handleBackspace = () => {
    if (active) return;
    setDialed((previous) => previous.slice(0, -1));
  };

  const handleSend = (event) => {
    if (event) event.preventDefault();
    if (!active || !call?.language || busyRef.current) return;
    if (micStateRef.current === "recording") {
      cancelActiveMic();
      setMicMessage("");
    }
    const text = mockText.trim();
    if (!text) {
      setError("Type what the caller would say, then press Send.");
      inputRef.current?.focus();
      return;
    }
    const previous = call;
    runBusy(async () => {
      setError("");
      try {
        const snapshot = await api.sendSpeech(previous.call_id, text);
        setMockText("");
        setMicMessage("");
        applySnapshot(snapshot, { callerText: text });
        window.setTimeout(() => inputRef.current?.focus(), 90);
      } catch (err) {
        handleApiError(err, previous);
      }
    });
  };

  const handleTextareaKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      if (event.nativeEvent?.isComposing) return;
      event.preventDefault();
      handleSend();
    }
  };

  async function stopAndUploadMic() {
    if (micStateRef.current !== "recording") return;
    clearMicTimer();
    const recorder = recorderRef.current;
    recorderRef.current = null;
    if (!recorder) {
      setMicPhase("idle");
      return;
    }
    setMicPhase("uploading");
    setMicMessage("Transcribing the caller's speech with Bhashini…");
    let audio;
    try {
      audio = await recorder.stop();
    } catch (err) {
      setMicPhase("idle");
      setMicMessage(
        err?.message ||
          "Could not capture audio. Please try again or type what the caller says below."
      );
      window.setTimeout(() => inputRef.current?.focus(), 90);
      return;
    }

    const previous = call;
    await runBusy(async () => {
      setError("");
      try {
        const snapshot = await api.sendAudio(previous.call_id, audio);
        setMicPhase("idle");
        const transcript = (snapshot.transcript || "").trim();
        if (transcript) {
          const languageLabel =
            snapshot.language_native_name ||
            snapshot.language_name ||
            snapshot.language ||
            "caller";
          const sttLabel =
            snapshot.stt_provider === "bhashini"
              ? "spoken · Bhashini STT"
              : "spoken · mock STT fallback";
          applySnapshot(snapshot, {
            callerText: transcript,
            callerMeta: `Caller · ${languageLabel} · ${sttLabel}`,
          });
          setMicMessage("");
        } else {
          applySnapshot(snapshot);
          setMicMessage(
            "Bhashini speech recognition is unavailable, so the mock fallback could not transcribe recorded audio. Type what the caller says below."
          );
          window.setTimeout(() => inputRef.current?.focus(), 90);
        }
      } catch (err) {
        setMicPhase("idle");
        setMicMessage("Could not send the recording. Type what the caller says below or try again.");
        handleApiError(err, previous);
        window.setTimeout(() => inputRef.current?.focus(), 90);
      }
    });
  }

  const handleMic = async () => {
    if (!canType) return;
    if (micStateRef.current === "recording") {
      await stopAndUploadMic();
      return;
    }
    if (busyRef.current || micStateRef.current !== "idle") return;
    setError("");
    if (!health || healthFailed) {
      setMicMessage(
        "Live microphone capture needs the backend and Bhashini STT. Type what the caller says in the box below."
      );
      inputRef.current?.focus();
      return;
    }
    if (!liveSttReady) {
      setMicMessage("");
      inputRef.current?.focus();
      return;
    }
    setMicMessage("");
    setMicPhase("starting");
    let recorder;
    try {
      recorder = await startMicRecording();
    } catch (err) {
      setMicPhase("idle");
      setMicMessage(
        err?.message || "Microphone is unavailable. Type what the caller says in the box below."
      );
      window.setTimeout(() => inputRef.current?.focus(), 90);
      return;
    }
    if (!canType || micStateRef.current !== "starting") {
      recorder.cancel();
      if (micStateRef.current === "starting") setMicPhase("idle");
      return;
    }
    recorderRef.current = recorder;
    setMicPhase("recording");
    setMicMessage("Recording… speak now. Tap Mic again to stop and send (auto-sends at 15 s).");
    micTimerRef.current = window.setTimeout(() => {
      micTimerRef.current = null;
      stopAndUploadMic();
    }, MAX_RECORD_MS);
  };

  const timeLabel = formatClock(seconds);
  const displayMain = dialed || "FirstAid Voice";
  let displayStatus = "Demo line · Ready to call";
  if (active) {
    displayStatus = languageChosen
      ? `In call · ${timeLabel}`
      : `In call · ${timeLabel} · Choose a language`;
  } else if (ended) {
    displayStatus = dialed ? "Press Call for a new call" : `Call ended · ${timeLabel}`;
  } else if (dialed) {
    displayStatus = "Press Call to connect";
  }

  const stateLabel = active
    ? languageChosen
      ? "Live call"
      : "Choosing language"
    : ended
      ? "Call ended"
      : "Not connected";
  const stateTone = active
    ? languageChosen
      ? styles.stateLive
      : styles.stateChoosing
    : ended
      ? styles.stateEnded
      : styles.stateIdle;
  const languageChip = call?.language_native_name
    ? call.language_native_name
    : active
      ? "Language not chosen"
      : "No language yet";

  let providerLine = "Connecting…";
  if (healthFailed) {
    providerLine = "Backend offline";
  } else if (health) {
    providerLine = mockTts ? "Mock speech fallback" : "Speech ready";
  }

  const placeholder = PLACEHOLDERS[call?.language] || PLACEHOLDERS.en;

  let footerNotice =
    "Press Call to start. Type what the caller says; replies come from official sources and play aloud.";
  if (choosingLanguage) {
    footerNotice = "Language selection is open. Press 1, 2, or 3 on the keypad.";
  } else if (ended) {
    footerNotice = "Call ended. Press Call to start a new call.";
  }

  return (
    <div className={styles.console}>
      <section className={styles.phoneCard} aria-label="FirstAid Voice dial pad">
        <div className={styles.phoneTop}>
          <span className={styles.phoneBrand}>
            <i className={styles.phoneBrandDot} aria-hidden="true" />
            FirstAid Voice
          </span>
          <span
            className={`${styles.phoneMode} ${healthFailed ? styles.phoneModeOffline : ""}`}
          >
            <i aria-hidden="true" />
            {providerLine}
          </span>
        </div>

        <div
          className={`${styles.display} ${active ? styles.displayActive : ""} ${
            ended ? styles.displayEnded : ""
          }`}
        >
          <div className={styles.displayMainWrap}>
            <span className={styles.displayMain} title={displayMain}>
              {displayMain}
            </span>
            <span className={styles.displaySub}>{displayStatus}</span>
          </div>
          {!active && dialed ? (
            <button
              type="button"
              className={styles.backspaceButton}
              onClick={handleBackspace}
              aria-label="Delete last dialed digit"
              title="Delete last digit"
            >
              <BackspaceIcon size={17} />
            </button>
          ) : null}
        </div>

        {choosingLanguage ? (
          <div className={styles.languageChoices} aria-label="Language choices">
            {languages.map((language) => (
              <span key={language.digit} className={styles.languageChoice}>
                <kbd className={styles.languageDigit}>{language.digit}</kbd>
                <span>{language.name}</span>
                {language.native_name && language.native_name !== language.name ? (
                  <span className={styles.languageNative}>{language.native_name}</span>
                ) : null}
              </span>
            ))}
          </div>
        ) : null}

        <div className={styles.keypad} role="group" aria-label="Dial pad">
          {KEYPAD.map(({ key, sub }) => (
            <button
              key={key}
              type="button"
              className={`${styles.key} ${
                key === "*" || key === "#" ? styles.keySymbol : ""
              }`}
              onClick={() => pressKey(key)}
              disabled={busy}
              aria-label={keyAriaLabel(key, call, active, languages)}
            >
              <span className={styles.keyNum}>{key}</span>
              <span className={styles.keySub} aria-hidden={!sub}>
                {sub || "\u00A0"}
              </span>
            </button>
          ))}
        </div>

        <div className={styles.actions}>
          <button
            type="button"
            className={styles.callButton}
            onClick={handleCall}
            disabled={active || busy}
            aria-label="Start call"
          >
            <PhoneIcon size={19} />
            <span>{busy && !active ? "Starting…" : "Call"}</span>
          </button>
          <button
            type="button"
            className={styles.hangButton}
            onClick={handleHangup}
            disabled={!active || busy}
            aria-label="Hang up"
          >
            <PhoneOffIcon size={18} />
            <span>End</span>
          </button>
          <button
            type="button"
            className={`${styles.micButton} ${
              micState === "recording" ? styles.micButtonRecording : ""
            }`}
            onClick={handleMic}
            disabled={!canType || busy || micState === "starting" || micState === "uploading"}
            aria-label={
              micState === "recording"
                ? "Stop recording and send caller speech"
                : "Record caller speech with microphone"
            }
            aria-pressed={micState === "recording"}
            title={
              !canType
                ? "Choose a language first"
                : micState === "recording"
                  ? "Stop and send (auto-stops after 15 seconds)"
                  : liveSttReady
                    ? "Record the caller's voice (mono WAV, 16 kHz, max 15 s)"
                    : "Bhashini STT is not configured; use the typed box below"
            }
          >
            <MicIcon size={18} />
            <span>
              {micState === "recording"
                ? "Stop"
                : micState === "starting"
                  ? "Starting…"
                  : micState === "uploading"
                    ? "Sending…"
                    : "Mic"}
            </span>
          </button>
        </div>
      </section>

      <section className={styles.conversationCard} aria-label="Call transcript">
        <div className={styles.conversationHeader}>
          <div>
            <h2 className={styles.conversationTitle}>Call transcript</h2>
            <p className={styles.conversationSub}>Spoken replies appear here and play aloud.</p>
          </div>
          <div className={styles.chips}>
            <span className={`${styles.stateChip} ${stateTone}`}>
              <i className={styles.stateDot} aria-hidden="true" />
              {stateLabel}
            </span>
            <span className={styles.langChip}>{languageChip}</span>
          </div>
        </div>

        {error ? (
          <div className={styles.errorBanner} role="alert">
            <span>{error}</span>
            <button
              type="button"
              className={styles.errorDismiss}
              onClick={() => setError("")}
              aria-label="Dismiss error"
            >
              ×
            </button>
          </div>
        ) : null}

        <SpeechBar speech={utterance} tts={tts} />

        <div className={styles.messages} ref={messagesRef}>
          {messages.length === 0 ? (
            <div className={styles.emptyState}>
              <span className={styles.emptyKicker}>Typed speech · browser voice</span>
              <h3 className={styles.emptyTitle}>Try a call in three steps</h3>
              <ol className={styles.emptySteps}>
                <li>
                  <span className={styles.emptyStepNum}>1</span>
                  <div>
                    <strong>Press Call.</strong> Hear the greeting, disclaimer, and language
                    choices.
                  </div>
                </li>
                <li>
                  <span className={styles.emptyStepNum}>2</span>
                  <div>
                    <strong>Pick a language.</strong> Use keypad 1 for Hindi, 2 for English, or 3
                    for the configured language.
                  </div>
                </li>
                <li>
                  <span className={styles.emptyStepNum}>3</span>
                  <div>
                    <strong>Type what the caller says.</strong> Mock STT passes it along and your
                    browser speaks the reply.
                  </div>
                </li>
              </ol>
              <p className={styles.emptyNote}>
                Replies come only from official sources and pass a grounding check before they
                are spoken. Red-flag emergencies get an immediate 108 / 112 escalation, and if no
                safe answer is available the call tells you to call 108 or 112.
              </p>
            </div>
          ) : (
            messages.map((message) => {
              if (message.role === "system") {
                return (
                  <p key={message.id} className={styles.systemRow}>
                    {message.text}
                  </p>
                );
              }
              if (message.role === "key") {
                return (
                  <div
                    key={message.id}
                    className={`${styles.messageRow} ${styles.messageRowKey}`}
                  >
                    <span className={`${styles.avatar} ${styles.avatarKey}`} aria-hidden="true">
                      #
                    </span>
                    <div className={`${styles.bubble} ${styles.bubbleKey}`}>
                      <kbd className={styles.keyInlineKbd}>{message.keyValue}</kbd>
                      <span>{message.text}</span>
                    </div>
                  </div>
                );
              }
              const isBot = message.role === "bot";
              return (
                <div
                  key={message.id}
                  className={`${styles.messageRow} ${
                    isBot ? "" : styles.messageRowCaller
                  }`}
                >
                  <span
                    className={`${styles.avatar} ${
                      isBot ? styles.avatarBot : styles.avatarCaller
                    }`}
                    aria-hidden="true"
                  >
                    {isBot ? <SpeakerIcon size={14} /> : "You"}
                  </span>
                  <div className={styles.bubbleColumn}>
                    <span className={styles.bubbleMeta}>{message.meta}</span>
                    <div
                      className={`${styles.bubble} ${
                        isBot ? styles.bubbleBot : styles.bubbleCaller
                      }`}
                    >
                      {message.text}
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>

        <div className={styles.composer}>
          {canType ? (
            <form className={styles.mockForm} onSubmit={handleSend}>
              <div className={styles.mockLabelRow}>
                <label className={styles.mockLabel} htmlFor="mock-speech-input">
                  Mock caller speech
                </label>
                <span className={styles.mockBadge}>Typed text → mock STT</span>
              </div>
              <div className={styles.mockInputRow}>
                <textarea
                  id="mock-speech-input"
                  ref={inputRef}
                  className={styles.mockTextarea}
                  value={mockText}
                  onChange={(event) => setMockText(event.target.value)}
                  onKeyDown={handleTextareaKeyDown}
                  placeholder={placeholder}
                  rows={2}
                  maxLength={500}
                  disabled={busy}
                  autoComplete="off"
                />
                <button
                  type="submit"
                  className={styles.sendButton}
                  disabled={busy || !mockText.trim()}
                  aria-label="Send mock caller speech"
                >
                  <SendIcon size={17} />
                  <span>{busy ? "Sending…" : "Send"}</span>
                </button>
              </div>
              <div className={styles.inputMeta}>
                <span>Enter sends · Shift+Enter for a new line</span>
                <span>{mockText.length}/500</span>
              </div>
              {health && (!liveSttReady || mockTts) ? (
                <p className={styles.micHint} role="status">
                  {!liveSttReady && mockTts
                    ? "Bhashini is not configured — using the mock speech fallback (typed input and browser voice). Live microphone capture is off."
                    : !liveSttReady
                      ? "Bhashini STT is not configured — live microphone capture is off and the mock fallback is active. Type what the caller says below."
                      : "Bhashini TTS is not configured — replies use the mock browser voice fallback."}
                </p>
              ) : null}
              {micMessage ? (
                <p
                  className={styles.micHint}
                  role={
                    micState === "recording" || micState === "uploading" ? "status" : "alert"
                  }
                >
                  {micMessage}
                </p>
              ) : null}
            </form>
          ) : (
            <div className={styles.footerNotice}>
              <span className={styles.noticeIcon} aria-hidden="true">
                i
              </span>
              <span>{footerNotice}</span>
            </div>
          )}

          <div
            className={`${styles.legend} ${
              canType ? "" : styles.legendDim
            }`}
            aria-label="In-call keypad shortcuts"
          >
            <span className={styles.legendTitle}>In-call keys</span>
            <ul className={styles.legendList}>
              {KEY_LEGEND.map((item) => (
                <li key={item.key} className={styles.legendItem}>
                  <kbd>{item.key}</kbd>
                  <span>{item.label}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </section>
    </div>
  );
}
