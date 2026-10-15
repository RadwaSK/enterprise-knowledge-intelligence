import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { HISTORY_TURNS, MAX_MESSAGES, historyFor, initialState, reducer } from "./state";
import type { AnswerResult } from "./types";

const IDENTITIES = {
  notice: "Demo identity selector - NOT authentication. test",
  identities: [
    { user_id: "u-eng-104", display_name: "Maya Chen", department: "Engineering", roles: ["engineer"] },
    { user_id: "u-hr-207", display_name: "Omar Haddad", department: "HR", roles: ["hr"] },
  ],
};

function result(over: Partial<AnswerResult> = {}): AnswerResult {
  return {
    status: "answered",
    message: "- The agreement does not specify a first-response time. [1]",
    claims: [{ statement: "x", quote: "y", citation_marker: 1 }],
    citations: [
      {
        marker: 1,
        citation_id: "APX-LEG-CON-NS-2026@1.0#0002",
        document_id: "APX-LEG-CON-NS-2026",
        version: "1.0",
        title: "NexaServe Managed Support Agreement",
        section: "3. Service levels",
        authority: "authoritative",
        effective_date: "2026-05-01",
        source_status: "Active",
      },
    ],
    review: { recommended: false, reasons: [] },
    evidence: [],
    diagnostics: null,
    ...over,
  };
}

type Handler = (url: string, init?: RequestInit) => Response | Promise<Response>;
function mockFetch(handler: Handler) {
  const fn = vi.fn((url: string, init?: RequestInit) => Promise.resolve(handler(url, init)));
  vi.stubGlobal("fetch", fn);
  return fn;
}
const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

async function pick(user: string) {
  await screen.findByRole("option", { name: /Maya Chen/ });
  fireEvent.change(screen.getByLabelText("Demo identity"), { target: { value: user } });
}
async function ask(text: string) {
  fireEvent.change(screen.getByLabelText("Question"), { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: "Ask" }));
}

beforeEach(() => vi.useRealTimers());
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("reducer", () => {
  it("drops everything when the identity changes and ignores late responses from the old identity", () => {
    let s = reducer(initialState, { type: "select_user", userId: "a" });
    s = reducer(s, { type: "send", text: "q" });
    const epoch = s.epoch;
    s = reducer(s, { type: "select_user", userId: "b" });
    expect(s.messages).toEqual([]);
    expect(s.pending).toBe(false);
    const late = reducer(s, { type: "response", epoch, result: result(), requestId: "r" });
    expect(late).toBe(s); // untouched: the stale answer never reaches the new identity's screen
    expect(reducer(s, { type: "fail", epoch, text: "x" })).toBe(s);
  });

  it("bounds the session and sends only earlier USER questions as history", () => {
    let s = reducer(initialState, { type: "select_user", userId: "a" });
    for (let i = 0; i < MAX_MESSAGES + 10; i++) s = reducer(s, { type: "send", text: `q${i}` });
    expect(s.messages.length).toBe(MAX_MESSAGES);
    const mixed = reducer(
      reducer(s, { type: "response", epoch: s.epoch, result: result(), requestId: "r" }),
      { type: "send", text: "latest" },
    );
    const h = historyFor(mixed.messages);
    expect(h.length).toBe(HISTORY_TURNS);
    expect(h.every((t) => t.role === "user")).toBe(true);
    expect(h.map((t) => t.content)).not.toContain("latest");
  });
});

describe("App", () => {
  it("shows the not-authentication notice and the supplied identities; chat is disabled until one is chosen", async () => {
    mockFetch(() => json(IDENTITIES));
    render(<App />);
    expect(await screen.findByText(/NOT authentication/)).toBeInTheDocument();
    expect(screen.getByLabelText("Question")).toBeDisabled();
    expect(screen.getByRole("option", { name: /Omar Haddad/ })).toBeInTheDocument();
  });

  it("sends the chosen identity in the header, shows a verified answer with citation, and previews an excerpt", async () => {
    const fn = mockFetch((url) => {
      if (url === "/api/identities") return json(IDENTITIES);
      if (url === "/api/chat") return json({ request_id: "req1", result: result() });
      if (url.startsWith("/api/citations/"))
        return json({
          citation_id: "APX-LEG-CON-NS-2026@1.0#0002",
          document_id: "APX-LEG-CON-NS-2026",
          version: "1.0",
          title: "NexaServe Managed Support Agreement",
          section: "3. Service levels",
          source_status: "Active",
          lifecycle_state: "active",
          effective_date: "2026-05-01",
          text: "This agreement does not specify a first-response time.",
          note: "Excerpt only",
        });
      return json({}, 404);
    });
    render(<App />);
    await pick("u-eng-104");
    await ask("What is the SLA?");
    expect(await screen.findByTestId("status")).toHaveTextContent(/Answered/);
    const chatCall = fn.mock.calls.find((c) => c[0] === "/api/chat");
    expect((chatCall?.[1]?.headers as Record<string, string>)["X-Demo-User"]).toBe("u-eng-104");
    expect(JSON.parse(chatCall?.[1]?.body as string)).toEqual({ message: "What is the SLA?", history: [] });
    fireEvent.click(screen.getByRole("button", { name: "Open citation 1" }));
    expect(await screen.findByLabelText("Citation preview")).toHaveTextContent("does not specify a first-response time");
    const previewCall = fn.mock.calls.find((c) => String(c[0]).startsWith("/api/citations/"));
    expect(previewCall?.[0]).toContain("%23"); // '#' in the citation id is percent-encoded
  });

  it("shows abstentions, conflicts and unavailable states distinctly and clearly", async () => {
    const states: [AnswerResult["status"], RegExp][] = [
      ["insufficient_evidence", /Not enough evidence/],
      ["conflict", /Sources conflict/],
      ["system_unavailable", /System unavailable/],
      ["review_required", /Review required/],
    ];
    for (const [status, label] of states) {
      mockFetch((url) =>
        url === "/api/identities"
          ? json(IDENTITIES)
          : json({
              request_id: "r",
              result: result({ status, message: "No answer.", claims: [], citations: [], review: { recommended: status === "conflict", reasons: ["x"] } }),
            }),
      );
      render(<App />);
      await pick("u-eng-104");
      await ask("anything");
      expect(await screen.findByTestId("status")).toHaveTextContent(label);
      cleanup();
    }
  });

  it("clears the conversation, evidence and preview when the identity changes, and discards a late reply", async () => {
    let release: (r: Response) => void = () => {};
    mockFetch((url) => {
      if (url === "/api/identities") return json(IDENTITIES);
      if (url === "/api/chat") return new Promise<Response>((res) => (release = res)) as unknown as Response;
      return json({}, 404);
    });
    render(<App />);
    await pick("u-eng-104");
    await ask("first question");
    expect(await screen.findByText("first question")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Demo identity"), { target: { value: "u-hr-207" } });
    expect(screen.queryByText("first question")).not.toBeInTheDocument();
    await act(async () => release(json({ request_id: "late", result: result({ message: "LEAKED-ANSWER" }) })));
    await waitFor(() => expect(screen.queryByText(/LEAKED-ANSWER/)).not.toBeInTheDocument());
    expect(screen.queryByTestId("status")).not.toBeInTheDocument();
  });

  it("maps server errors to safe, readable messages", async () => {
    mockFetch((url) => (url === "/api/identities" ? json(IDENTITIES) : json({ error: "busy" }, 429)));
    render(<App />);
    await pick("u-eng-104");
    await ask("hello");
    expect(await screen.findByRole("alert")).toHaveTextContent(/busy/);
  });
});
