const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000"
).replace(/\/+$/, "");

async function apiFetch(path, options = {}) {
  const { body, headers: customHeaders, ...rest } = options;
  const headers = { ...(customHeaders || {}) };
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...rest,
      body,
      headers,
      cache: "no-store",
    });
  } catch {
    throw new Error(
      "Cannot reach the FirstAid Voice server. Check that the FastAPI server is running on port 8000."
    );
  }

  const raw = await response.text();
  let data = null;
  if (raw) {
    try {
      data = JSON.parse(raw);
    } catch {
      data = null;
    }
  }

  if (!response.ok) {
    const detail = data?.detail;
    let message = `Request failed (${response.status}).`;
    if (typeof detail === "string") {
      message = detail;
    } else if (Array.isArray(detail) && detail[0]?.msg) {
      message = detail[0].msg;
    }
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }

  return data;
}

export const api = {
  health: () => apiFetch("/api/health"),
  startCall: () => apiFetch("/api/calls", { method: "POST", body: "{}" }),
  getCall: (callId) => apiFetch(`/api/calls/${encodeURIComponent(callId)}`),
  pressKey: (callId, key) =>
    apiFetch(`/api/calls/${encodeURIComponent(callId)}/key`, {
      method: "POST",
      body: JSON.stringify({ key }),
    }),
  sendSpeech: (callId, text) =>
    apiFetch(`/api/calls/${encodeURIComponent(callId)}/speech`, {
      method: "POST",
      body: JSON.stringify({ text }),
    }),
  sendAudio: (callId, audio) =>
    apiFetch(`/api/calls/${encodeURIComponent(callId)}/audio`, {
      method: "POST",
      body: JSON.stringify(audio),
    }),
  dashboard: () => apiFetch("/api/dashboard"),
  dashboardCalls: (limit = 20) => apiFetch(`/api/dashboard/calls?limit=${limit}`),
};
