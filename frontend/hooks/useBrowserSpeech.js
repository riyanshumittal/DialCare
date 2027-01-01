"use client";

import { useCallback, useEffect, useRef, useState } from "react";

/**
 * Browser-only speech playback.
 *
 * Two utterance shapes are supported:
 *   - browser speech (mock TTS): { id, text, langTag, mode: "browser_speech" }
 *     spoken with window.speechSynthesis.
 *   - audio (Bhashini TTS): { id, text, langTag, mode: "audio", audioBase64,
 *     audioMime } decoded to a Blob URL and played with HTMLAudioElement.
 *
 * A new id auto-plays once; the same utterance can be replayed with replay().
 * All window/audio/speechSynthesis access happens inside effects or callbacks
 * so server rendering never touches it.
 */
function supportsBrowserSpeech() {
  return (
    typeof window !== "undefined" &&
    "speechSynthesis" in window &&
    typeof window.SpeechSynthesisUtterance !== "undefined"
  );
}

function supportsAudioPlayback() {
  return (
    typeof window !== "undefined" &&
    typeof window.Audio !== "undefined" &&
    typeof window.Blob !== "undefined" &&
    typeof window.atob === "function" &&
    typeof window.URL !== "undefined" &&
    typeof window.URL.createObjectURL === "function"
  );
}

export function useBrowserSpeech(utterance) {
  const [supported, setSupported] = useState(false);
  // idle | speaking | done | blocked | error | unsupported
  const [status, setStatus] = useState("idle");
  const [errorCode, setErrorCode] = useState(null);
  const utteranceRef = useRef(null);
  const timerRef = useRef(null);
  const audioRef = useRef(null);
  const audioUrlRef = useRef(null);

  const audioMode = utterance?.mode === "audio";

  useEffect(() => {
    setSupported(audioMode ? supportsAudioPlayback() : supportsBrowserSpeech());
  }, [audioMode]);

  useEffect(() => {
    utteranceRef.current = utterance || null;
  }, [utterance]);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const releaseAudio = useCallback(() => {
    const audio = audioRef.current;
    if (audio) {
      audio.onplaying = null;
      audio.onended = null;
      audio.onerror = null;
      try {
        audio.pause();
      } catch {
        // Ignore media teardown errors.
      }
      audioRef.current = null;
    }
    if (audioUrlRef.current) {
      try {
        window.URL.revokeObjectURL(audioUrlRef.current);
      } catch {
        // Ignore URL teardown errors.
      }
      audioUrlRef.current = null;
    }
  }, []);

  const cancelSynth = useCallback(() => {
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }, []);

  const speakAudio = useCallback(
    (data, targetId) => {
      if (!supportsAudioPlayback() || !data.audioBase64) {
        setStatus("unsupported");
        return;
      }
      const isCurrent = () =>
        Boolean(utteranceRef.current && utteranceRef.current.id === targetId);

      releaseAudio();
      clearTimer();
      cancelSynth();
      setErrorCode(null);
      setStatus("speaking");

      try {
        const binary = window.atob(data.audioBase64.replace(/\s+/g, ""));
        const bytes = new Uint8Array(binary.length);
        for (let index = 0; index < binary.length; index += 1) {
          bytes[index] = binary.charCodeAt(index);
        }
        const blob = new Blob([bytes], { type: data.audioMime || "audio/wav" });
        const url = window.URL.createObjectURL(blob);
        const audio = new window.Audio(url);
        audioRef.current = audio;
        audioUrlRef.current = url;

        const cleanup = () => {
          if (audioRef.current === audio) {
            audioRef.current = null;
          }
          if (audioUrlRef.current === url) {
            try {
              window.URL.revokeObjectURL(url);
            } catch {
              // Ignore URL teardown errors.
            }
            audioUrlRef.current = null;
          }
        };

        audio.onplaying = () => {
          if (isCurrent()) setStatus("speaking");
        };
        audio.onended = () => {
          cleanup();
          if (isCurrent()) setStatus("done");
        };
        audio.onerror = () => {
          cleanup();
          if (isCurrent()) {
            setErrorCode("audio-error");
            setStatus("error");
          }
        };

        const playback = audio.play();
        if (playback && typeof playback.catch === "function") {
          playback.catch((err) => {
            if (!isCurrent()) return;
            cleanup();
            const code = err?.name || "play-error";
            setErrorCode(code);
            setStatus(code === "NotAllowedError" ? "blocked" : "error");
          });
        }
      } catch {
        releaseAudio();
        if (isCurrent()) {
          setErrorCode("audio-error");
          setStatus("error");
        }
      }
    },
    [cancelSynth, clearTimer, releaseAudio]
  );

  const speakBrowser = useCallback(
    (data, targetId) => {
      if (!supportsBrowserSpeech()) {
        setStatus("unsupported");
        return;
      }
      const synth = window.speechSynthesis;
      const isCurrent = () =>
        Boolean(utteranceRef.current && utteranceRef.current.id === targetId);

      releaseAudio();
      clearTimer();
      synth.cancel();

      const next = new window.SpeechSynthesisUtterance(data.text);
      next.lang = data.langTag || "en-IN";
      next.rate = 0.94;
      next.pitch = 1;

      next.onstart = () => {
        if (!isCurrent()) return;
        setErrorCode(null);
        setStatus("speaking");
      };
      next.onend = () => {
        if (!isCurrent()) return;
        setStatus("done");
      };
      next.onerror = (event) => {
        if (!isCurrent()) return;
        const code = event?.error || "speech-error";
        if (code === "interrupted" || code === "canceled") return;
        setErrorCode(code);
        setStatus(code === "not-allowed" ? "blocked" : "error");
      };

      setErrorCode(null);
      setStatus("speaking");

      // Chromium can drop an utterance queued in the same tick as cancel().
      timerRef.current = window.setTimeout(() => {
        timerRef.current = null;
        if (isCurrent()) {
          synth.speak(next);
        }
      }, 70);
    },
    [clearTimer, releaseAudio]
  );

  const speak = useCallback(
    (target) => {
      if (typeof window === "undefined") return;
      const data = target || utteranceRef.current;
      if (!data || !data.id) return;
      if (data.mode === "audio") {
        speakAudio(data, data.id);
        return;
      }
      if (!data.text) return;
      speakBrowser(data, data.id);
    },
    [speakAudio, speakBrowser]
  );

  // Auto-play when a new bot turn arrives (and clean up on change/unmount).
  useEffect(() => {
    if (!utterance || !utterance.id) {
      return undefined;
    }
    utteranceRef.current = utterance;

    const available =
      utterance.mode === "audio" ? supportsAudioPlayback() : supportsBrowserSpeech();
    if (!available) {
      setStatus("unsupported");
      return undefined;
    }

    speak(utterance);
    return () => {
      clearTimer();
      releaseAudio();
      cancelSynth();
    };
  }, [utterance, speak, clearTimer, releaseAudio, cancelSynth]);

  const replay = useCallback(() => {
    speak();
  }, [speak]);

  const stop = useCallback(() => {
    clearTimer();
    releaseAudio();
    cancelSynth();
    setStatus("idle");
  }, [cancelSynth, clearTimer, releaseAudio]);

  return { supported, status, errorCode, replay, stop };
}
