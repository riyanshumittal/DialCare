"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import styles from "./dashboard.module.css";

const POLL_MS = 2000;
const HISTORY_LIMIT = 20;
const NON_FALLBACK_MODES = new Set([
  "grounded_answer",
  "red_flag_escalation",
  "no_guidance_yet",
  "",
]);

function formatTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString();
}

function formatLanguage(call) {
  if (!call.language) return "Not selected";
  const parts = [];
  if (call.language_native_name) parts.push(call.language_native_name);
  const english = [call.language_name, call.language].filter(Boolean).join(" / ");
  if (english) parts.push(`(${english})`);
  return parts.join(" ") || call.language;
}

function formatCondition(call) {
  return call.condition ? call.condition : "unknown";
}

function redFlagLabel(call) {
  if (call.emergency) {
    return call.red_flag
      ? `TRIGGERED — ${call.red_flag}`
      : "TRIGGERED — red-flag emergency";
  }
  return "Not triggered";
}

function formatScore(call) {
  if (typeof call.retrieval_score === "number" && Number.isFinite(call.retrieval_score)) {
    return call.retrieval_score.toFixed(2);
  }
  return "—";
}

function groundingLabel(call) {
  const removed = Number(call.grounding_removed) || 0;
  const note = call.grounding_note || "";
  if (note === "passed") return "Passed — 0 sentences removed";
  if (note.startsWith("rejected")) {
    const code = note.includes(":") ? note.split(":")[1] : "";
    const count = `${removed} sentence${removed === 1 ? "" : "s"} removed`;
    return `Rejected — ${count}${code ? ` (${code})` : ""}`;
  }
  if (note.startsWith("not_run")) {
    return removed > 0
      ? `Not run — ${removed} sentence${removed === 1 ? "" : "s"} removed`
      : "Not run (no draft answer)";
  }
  return removed > 0 ? `${removed} sentence${removed === 1 ? "" : "s"} removed` : "Not run";
}

function fallbackUsed(call) {
  if (call.fallback_reason) return true;
  return !NON_FALLBACK_MODES.has(call.guidance_mode || "");
}

function fallbackLabel(call) {
  if (!fallbackUsed(call)) return "No";
  const reason = call.fallback_reason || call.guidance_mode || "unspecified";
  return `Yes — ${reason}`;
}

function speechAdapter(call) {
  const provider = call.speech_provider;
  if (!provider) return { name: "—", detail: "" };
  if (/bhashini/i.test(provider)) return { name: "Bhashini", detail: provider };
  return { name: "MOCK adapter", detail: provider };
}

function sourceLabel(source) {
  const title = source.title || source.source_id || "Untitled source";
  const page =
    source.page !== null && source.page !== undefined && source.page !== ""
      ? `page/section ${source.page}`
      : "page/section n/a";
  return { title, page, key: source.chunk_id || `${title}-${page}` };
}

function SourcesList({ sources }) {
  if (!Array.isArray(sources) || sources.length === 0) {
    return <span className={styles.muted}>None</span>;
  }
  return (
    <ul className={styles.sourceList}>
      {sources.map((source) => {
        const label = sourceLabel(source);
        return (
          <li key={label.key}>
            <span className={styles.sourceTitle}>{label.title}</span>{" "}
            <span className={styles.sourcePage}>— {label.page}</span>
          </li>
        );
      })}
    </ul>
  );
}

function Field({ label, children, wide = false, tone }) {
  const classes = [styles.field];
  if (wide) classes.push(styles.fieldWide);
  if (tone) classes.push(styles[tone]);
  return (
    <div className={classes.join(" ")}>
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

export default function DashboardClient() {
  const [calls, setCalls] = useState([]);
  const [serverTime, setServerTime] = useState(null);
  const [lastUpdated, setLastUpdated] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);
  const inFlight = useRef(false);
  const mounted = useRef(true);

  const load = useCallback(async () => {
    if (inFlight.current) return;
    inFlight.current = true;
    try {
      const data = await api.dashboardCalls(HISTORY_LIMIT);
      if (!mounted.current) return;
      setCalls(Array.isArray(data?.calls) ? data.calls : []);
      setServerTime(data?.server_time || null);
      setLastUpdated(new Date());
      setError(null);
    } catch (err) {
      if (!mounted.current) return;
      setError(err?.message || "Could not load dashboard data.");
    } finally {
      inFlight.current = false;
      if (mounted.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    load();
    const timer = setInterval(load, POLL_MS);
    return () => {
      mounted.current = false;
      clearInterval(timer);
    };
  }, [load]);

  const latest = calls.length > 0 ? calls[0] : null;
  const speech = latest ? speechAdapter(latest) : null;

  return (
    <main className={styles.page}>
      <section className={styles.header}>
        <div>
          <h1 className={styles.title}>Live dashboard</h1>
          <p className={styles.subtitle}>
            Auto-refreshes every 2 seconds. No audio or personal data is stored or shown.
          </p>
        </div>
        <div className={styles.headerActions}>
          <span className={styles.liveDot} aria-hidden="true" />
          <span className={styles.liveText}>Live</span>
          <button type="button" className={styles.refreshButton} onClick={load}>
            Refresh
          </button>
        </div>
      </section>

      {error ? (
        <div className={styles.errorBox} role="alert">
          {error}
        </div>
      ) : null}

      {latest && latest.emergency ? (
        <div className={styles.redBanner} role="alert">
          <strong className={styles.redBannerTitle}>RED FLAG — Call 108/112 advised</strong>
          <span className={styles.redBannerDetail}>
            Flag: {latest.red_flag || "red-flag emergency"}
            {latest.transcript ? ` · Caller said: “${latest.transcript}”` : ""}
          </span>
        </div>
      ) : null}

      <section className={styles.card} aria-labelledby="current-call-heading">
        <div className={styles.cardHead}>
          <h2 id="current-call-heading" className={styles.cardTitle}>
            Current / most recent call
          </h2>
          <span className={styles.timestamp}>
            {latest ? formatTime(latest.updated_at) : "—"}
          </span>
        </div>

        {latest ? (
          <dl className={styles.fieldGrid}>
            <Field label="Timestamp">{formatTime(latest.updated_at)}</Field>
            <Field label="Caller language">{formatLanguage(latest)}</Field>
            <Field label="Call state">{latest.state || "—"}</Field>
            <Field label="Call ID">{latest.call_id}</Field>

            <Field label="Transcript" wide>
              {latest.transcript ? (
                latest.transcript
              ) : (
                <span className={styles.muted}>No caller speech yet</span>
              )}
            </Field>

            <Field label="Detected condition">{formatCondition(latest)}</Field>
            <Field
              label="Red-flag status"
              tone={latest.emergency ? "danger" : undefined}
            >
              {redFlagLabel(latest)}
            </Field>

            <Field label="Sources used" wide>
              <SourcesList sources={latest.sources} />
            </Field>

            <Field label="Retrieval score">{formatScore(latest)}</Field>
            <Field
              label="Grounding check"
              tone={
                latest.grounding_note && latest.grounding_note.startsWith("rejected")
                  ? "warn"
                  : undefined
              }
            >
              {groundingLabel(latest)}
            </Field>

            <Field label="Fallback used" tone={fallbackUsed(latest) ? "warn" : undefined}>
              {fallbackLabel(latest)}
            </Field>
            <Field label="Speech adapter" tone={speech.name === "Bhashini" ? "ok" : undefined}>
              <strong>{speech.name}</strong>
              {speech.detail ? (
                <span className={styles.providerDetail}> ({speech.detail})</span>
              ) : null}
            </Field>

            <Field label="Guidance mode">{latest.guidance_mode || "—"}</Field>

            <Field label="Final response text" wide>
              {latest.response ? (
                latest.response
              ) : (
                <span className={styles.muted}>No response yet</span>
              )}
            </Field>
          </dl>
        ) : (
          <p className={styles.empty}>
            {loading
              ? "Loading calls…"
              : "No calls yet. Start a call on the Keypad page to see live data here."}
          </p>
        )}
      </section>

      <section className={styles.card} aria-labelledby="history-heading">
        <div className={styles.cardHead}>
          <h2 id="history-heading" className={styles.cardTitle}>
            Call history (last {HISTORY_LIMIT}, newest first)
          </h2>
          <span className={styles.timestamp}>
            {lastUpdated ? `Updated ${lastUpdated.toLocaleTimeString()}` : "—"}
          </span>
        </div>

        {calls.length === 0 ? (
          <p className={styles.empty}>
            {loading ? "Loading calls…" : "No calls recorded yet."}
          </p>
        ) : (
          <div className={styles.tableWrap}>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Language</th>
                  <th>Transcript</th>
                  <th>Condition</th>
                  <th>Red flag</th>
                  <th>Sources</th>
                  <th>Score</th>
                  <th>Grounding</th>
                  <th>Fallback</th>
                  <th>Speech</th>
                  <th>Response</th>
                </tr>
              </thead>
              <tbody>
                {calls.map((call, index) => {
                  const adapter = speechAdapter(call);
                  return (
                    <tr
                      key={call.call_id}
                      className={[
                        call.emergency ? styles.rowEmergency : "",
                        index === 0 ? styles.rowLatest : "",
                      ]
                        .filter(Boolean)
                        .join(" ")}
                    >
                      <td>{formatTime(call.updated_at)}</td>
                      <td>{formatLanguage(call)}</td>
                      <td>{call.transcript || "—"}</td>
                      <td>{formatCondition(call)}</td>
                      <td className={call.emergency ? styles.cellDanger : undefined}>
                        {redFlagLabel(call)}
                      </td>
                      <td>
                        <SourcesList sources={call.sources} />
                      </td>
                      <td>{formatScore(call)}</td>
                      <td>{groundingLabel(call)}</td>
                      <td>{fallbackLabel(call)}</td>
                      <td>
                        {adapter.name}
                        {call.speech_provider ? (
                          <span className={styles.providerDetail}>
                            {" "}
                            ({call.speech_provider})
                          </span>
                        ) : null}
                      </td>
                      <td>{call.response || "—"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <p className={styles.footNote}>
        Server time: {serverTime ? formatTime(serverTime) : "—"} · First aid guidance only —
        not a doctor. In an emergency call 108 or 112.
      </p>
    </main>
  );
}
