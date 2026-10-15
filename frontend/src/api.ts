import type { ChatResponse, CitationPreview, IdentitiesResponse, Turn } from "./types";

export class ApiError extends Error {
  constructor(
    public readonly code: string,
    public readonly status: number,
  ) {
    super(code);
  }
}

async function request<T>(path: string, init: RequestInit & { userId?: string } = {}): Promise<T> {
  const { userId, ...rest } = init;
  const headers: Record<string, string> = { Accept: "application/json" };
  if (rest.body) headers["Content-Type"] = "application/json";
  if (userId) headers["X-Demo-User"] = userId;
  let response: Response;
  try {
    response = await fetch(path, { ...rest, headers });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError("network_error", 0);
  }
  if (!response.ok) {
    let code = "error";
    try {
      code = ((await response.json()) as { error?: string }).error ?? code;
    } catch {
      /* body was not JSON; keep the generic code */
    }
    throw new ApiError(code, response.status);
  }
  return (await response.json()) as T;
}

export const getIdentities = (signal?: AbortSignal) =>
  request<IdentitiesResponse>("/api/identities", { signal });

export const sendChat = (userId: string, message: string, history: Turn[], signal?: AbortSignal) =>
  request<ChatResponse>("/api/chat", {
    method: "POST",
    body: JSON.stringify({ message, history }),
    userId,
    signal,
  });

export const getCitation = (userId: string, citationId: string, signal?: AbortSignal) =>
  request<CitationPreview>(`/api/citations/${encodeURIComponent(citationId)}`, { userId, signal });

export function describeError(e: unknown): string {
  if (e instanceof ApiError) {
    switch (e.code) {
      case "busy":
        return "The local model is busy with other requests. Please try again in a moment.";
      case "unknown_identity":
        return "That identity is not recognised by the server.";
      case "invalid_request":
        return "The request was not valid (messages are limited to 1000 characters).";
      case "network_error":
        return "Cannot reach the backend. Is it running on 127.0.0.1:8000?";
      default:
        return "Something went wrong on the server. No answer was produced.";
    }
  }
  return "Something went wrong. No answer was produced.";
}
