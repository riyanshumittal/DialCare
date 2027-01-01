"use client";

/**
 * Live microphone capture helpers (browser only).
 *
 * Records caller speech with MediaRecorder, decodes it, mixes down to mono,
 * resamples to 16 kHz, encodes 16-bit PCM WAV, and returns base64 ready for
 * POST /api/calls/{id}/audio (Bhashini ASR expects mono WAV at >= 8 kHz;
 * we always send 16 kHz). Audio is held in memory only and never persisted.
 */

export const TARGET_SAMPLE_RATE = 16000;
export const MAX_RECORD_MS = 15000;

export class MicError extends Error {
  constructor(message, code = "mic-error") {
    super(message);
    this.name = "MicError";
    this.code = code;
  }
}

export function isMicSupported() {
  return (
    typeof window !== "undefined" &&
    typeof navigator !== "undefined" &&
    Boolean(navigator.mediaDevices?.getUserMedia) &&
    typeof window.MediaRecorder !== "undefined"
  );
}

function pickMimeType() {
  if (typeof window === "undefined" || typeof window.MediaRecorder?.isTypeSupported !== "function") {
    return "";
  }
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
    "audio/aac",
  ];
  return candidates.find((type) => window.MediaRecorder.isTypeSupported(type)) || "";
}

function encodeWavBase64(samples, sampleRate) {
  const dataLength = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataLength);
  const view = new DataView(buffer);
  const writeStr = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataLength, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataLength, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i] || 0));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }
  let binary = "";
  const bytes = new Uint8Array(buffer);
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return window.btoa(binary);
}

async function decodeBlobToBuffer(blob) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) {
    throw new MicError("This browser cannot decode recorded audio. Please type instead.", "decode");
  }
  const arrayBuffer = await blob.arrayBuffer();
  const ctx = new AudioCtx();
  try {
    return await new Promise((resolve, reject) => {
      // Callback form works on older Safari; newer browsers also return a promise.
      const maybe = ctx.decodeAudioData(arrayBuffer, resolve, reject);
      if (maybe && typeof maybe.then === "function") maybe.then(resolve, reject);
    });
  } finally {
    try {
      ctx.close?.();
    } catch {
      // ignore close errors
    }
  }
}

function mixAndResample(audioBuffer, targetRate) {
  const channels = audioBuffer.numberOfChannels;
  const length = audioBuffer.length;
  const ratio = audioBuffer.sampleRate / targetRate;
  const outLength = Math.max(1, Math.round(length / ratio));
  const mixed = new Float32Array(length);
  for (let c = 0; c < channels; c += 1) {
    const data = audioBuffer.getChannelData(c);
    for (let i = 0; i < length; i += 1) mixed[i] += data[i] / channels;
  }
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i += 1) {
    const pos = i * ratio;
    const left = Math.floor(pos);
    const right = Math.min(length - 1, left + 1);
    const frac = pos - left;
    out[i] = (mixed[left] || 0) * (1 - frac) + (mixed[right] || 0) * frac;
  }
  return out;
}

async function blobToMonoWav(blob, targetRate = TARGET_SAMPLE_RATE) {
  const decoded = await decodeBlobToBuffer(blob);
  const durationSec = decoded.duration || decoded.length / decoded.sampleRate;
  let samples;
  const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (OfflineCtx) {
    try {
      const frames = Math.max(1, Math.ceil(durationSec * targetRate));
      const offline = new OfflineCtx(1, frames, targetRate);
      const source = offline.createBufferSource();
      source.buffer = decoded;
      source.connect(offline.destination);
      source.start(0);
      const rendered = await offline.startRendering();
      samples = rendered.getChannelData(0);
    } catch {
      samples = null;
    }
  }
  if (!samples) samples = mixAndResample(decoded, targetRate);
  const audioBase64 = encodeWavBase64(samples, targetRate);
  return { audioBase64, sampleRate: targetRate, durationSec: Math.min(durationSec, MAX_RECORD_MS / 1000) };
}

/**
 * Request mic access and start recording.
 * Resolves to a controller: `stop()` returns `{audio_base64, audio_format,
 * sampling_rate, duration_sec}` or throws MicError; `cancel()` discards audio.
 */
export async function startMicRecording() {
  if (!isMicSupported()) {
    throw new MicError(
      "Live microphone capture is not supported in this browser. Please type what the caller says in the box below.",
      "unsupported"
    );
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (err) {
    const name = err?.name || "";
    if (name === "NotAllowedError" || name === "SecurityError" || name === "PermissionDeniedError") {
      throw new MicError(
        "Microphone permission was denied. Allow microphone access in your browser to use live mic, or type what the caller says in the box below.",
        "denied"
      );
    }
    if (name === "NotFoundError" || name === "DevicesNotFoundError" || name === "OverconstrainedError") {
      throw new MicError(
        "No microphone was found on this device. Please type what the caller says in the box below.",
        "missing"
      );
    }
    if (name === "NotReadableError" || name === "TrackStartError") {
      throw new MicError(
        "The microphone is busy in another app. Close it and try again, or type in the box below.",
        "busy"
      );
    }
    throw new MicError("Could not start the microphone. Please type what the caller says in the box below.", "error");
  }

  const stopTracks = () => {
    for (const track of stream.getTracks()) {
      try {
        track.stop();
      } catch {
        // ignore
      }
    }
  };

  let recorder;
  try {
    const mimeType = pickMimeType();
    recorder = mimeType ? new window.MediaRecorder(stream, { mimeType }) : new window.MediaRecorder(stream);
  } catch {
    stopTracks();
    throw new MicError("Could not start audio recording in this browser. Please type instead.", "recorder");
  }

  const chunks = [];
  recorder.ondataavailable = (event) => {
    if (event.data && event.data.size > 0) chunks.push(event.data);
  };
  let resolveStopped;
  const stopped = new Promise((resolve) => {
    resolveStopped = resolve;
  });
  recorder.onstop = () => {
    resolveStopped(new Blob(chunks, { type: recorder.mimeType || "audio/webm" }));
  };
  recorder.onerror = () => {
    resolveStopped(null);
  };

  try {
    recorder.start();
  } catch {
    stopTracks();
    throw new MicError("Could not start the microphone. Please type what the caller says below.", "start");
  }

  let closed = false;
  let startedAt = Date.now();

  const finish = async () => {
    try {
      if (recorder.state !== "inactive") recorder.stop();
    } catch {
      // ignore
    }
    const blob = await stopped;
    stopTracks();
    if (!blob || blob.size === 0) {
      throw new MicError("Nothing was recorded. Please try again or type below.", "empty");
    }
    const wav = await blobToMonoWav(blob, TARGET_SAMPLE_RATE);
    const elapsed = Math.max(0.1, (Date.now() - startedAt) / 1000);
    return {
      audio_base64: wav.audioBase64,
      audio_format: "wav",
      sampling_rate: TARGET_SAMPLE_RATE,
      duration_sec: Math.round(Math.min(elapsed, MAX_RECORD_MS / 1000) * 10) / 10,
    };
  };

  return {
    stop: async () => {
      if (closed) throw new MicError("Recording already stopped.", "closed");
      closed = true;
      return finish();
    },
    cancel: () => {
      if (closed) return;
      closed = true;
      try {
        if (recorder.state !== "inactive") recorder.stop();
      } catch {
        // ignore
      }
      stopTracks();
    },
  };
}
