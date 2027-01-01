"use client";

import { SpeakerIcon } from "./Icons";
import styles from "./PhoneConsole.module.css";

export default function SpeechBar({ speech, tts }) {
  if (!speech) return null;

  const { supported, status, replay } = tts;
  const speaking = status === "speaking";

  let statusText = "Spoken reply ready.";
  if (!supported || status === "unsupported") {
    statusText = "Audio playback is unavailable here. Read the reply in the transcript.";
  } else if (speaking) {
    statusText = "Speaking aloud…";
  } else if (status === "blocked") {
    statusText = "Autoplay was blocked. Tap Play aloud to hear the reply.";
  } else if (status === "error") {
    statusText = "Playback did not start. Tap Play aloud to retry.";
  } else if (status === "done") {
    statusText = "Reply finished.";
  }

  let engineLabel = speech.provider;
  if (speech.provider === "mock-browser-speechSynthesis") {
    engineLabel = "mock · browser speech";
  } else if (speech.mode === "audio") {
    engineLabel = `${speech.provider} · audio`;
  }

  const buttonLabel = speaking ? "Restart" : status === "done" ? "Replay" : "Play aloud";
  const canPlay = supported && status !== "unsupported";

  return (
    <div
      className={`${styles.speechBar} ${speaking ? styles.speechBarLive : ""}`}
      aria-live="polite"
    >
      <div className={styles.speechInfo}>
        <span className={styles.speechIcon} aria-hidden="true">
          {speaking ? (
            <span className={styles.equalizer}>
              <i />
              <i />
              <i />
              <i />
            </span>
          ) : (
            <SpeakerIcon size={17} />
          )}
        </span>
        <div className={styles.speechCopy}>
          <span className={styles.speechLabel}>{statusText}</span>
          <span className={styles.speechMeta}>
            {speech.langTag} · {engineLabel}
          </span>
        </div>
      </div>
      <button
        type="button"
        className={styles.replayButton}
        onClick={replay}
        disabled={!canPlay}
        title={canPlay ? "Speak the latest reply again" : "Audio playback is not available"}
      >
        <SpeakerIcon size={15} />
        {buttonLabel}
      </button>
    </div>
  );
}
