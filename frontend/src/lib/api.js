// The only place that talks to the server. The browser sends the session cookie by itself.
const BASE = "/api/v1";

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

let onSignedOut = () => {};
export function setSignedOutHandler(handler) {
  onSignedOut = handler;
}

async function errorFrom(response) {
  let message = `Request failed (${response.status}).`;
  try {
    const { detail } = await response.json();
    if (typeof detail === "string" && detail.trim()) message = detail;
    else if (Array.isArray(detail)) message = detail.map((d) => d.msg || String(d)).join(" ");
  } catch {
    if (response.status >= 502) message = "The server is starting or not reachable. Please try again.";
  }
  return new ApiError(message, response.status);
}

async function send(path, { method = "GET", json, body, signal } = {}) {
  let response;
  try {
    response = await fetch(BASE + path, {
      method,
      signal,
      cache: "no-store",
      credentials: "same-origin",
      headers: {
        "X-Requested-With": "tarvis",
        ...(json !== undefined ? { "Content-Type": "application/json" } : {}),
      },
      body: json !== undefined ? JSON.stringify(json) : body,
    });
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    throw new ApiError("The server cannot be reached. Check your connection and try again.", 0);
  }
  if (!response.ok) {
    if (response.status === 401 && path !== "/auth/login") onSignedOut();
    throw await errorFrom(response);
  }
  return response;
}

const call = async (path, options) => (await send(path, options)).json();

export const api = {
  health: () => call("/health"),
  me: () => call("/auth/me"),
  login: (username, password) =>
    call("/auth/login", { method: "POST", json: { username, password } }),
  logout: () => call("/auth/logout", { method: "POST" }),
  changePassword: (current_password, new_password) =>
    call("/auth/password", { method: "POST", json: { current_password, new_password } }),

  users: () => call("/users"),
  createUser: (user) => call("/users", { method: "POST", json: user }),
  updateUser: (id, change) => call(`/users/${id}`, { method: "PATCH", json: change }),

  aiStatus: () => call("/ai/status"),
  documents: () => call("/documents"),
  upload: (file) => {
    const body = new FormData();
    body.append("file", file);
    return call("/documents", { method: "POST", body });
  },
  deleteDocument: (id) => call(`/documents/${id}`, { method: "DELETE" }),
  reprocess: (id) => call(`/documents/${id}/reprocess`, { method: "POST" }),
  summarize: (id, signal) => call(`/documents/${id}/summarize`, { method: "POST", signal }),
  originalUrl: (id) => `${BASE}/documents/${id}/original`,
  finishIndexing: () => call("/embeddings/backfill", { method: "POST" }),

  conversations: () => call("/conversations"),
  conversation: (id) => call(`/conversations/${id}`),
  createConversation: (document_id) =>
    call("/conversations", { method: "POST", json: { title: "New chat", document_id } }),
  deleteConversation: (id) => call(`/conversations/${id}`, { method: "DELETE" }),
};

/** Streams one answer and calls onEvent for every event the server sends. */
export async function streamAnswer(question, { signal, onEvent }) {
  const response = await send("/chat/stream", { method: "POST", json: question, signal });
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = done ? "" : lines.pop();
    for (const line of lines) {
      if (line.trim()) onEvent(JSON.parse(line));
    }
    if (done) return;
  }
}
