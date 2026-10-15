import { useEffect, useReducer, useRef, useState, type FormEvent, type ReactNode } from "react";
import { describeError, getCitation, getIdentities, sendChat } from "./api";
import { historyFor, initialState, reducer, type ChatMessage } from "./state";
import type {
  AnswerResult,
  AnswerStatus,
  CitationPreview,
  Identity,
  IdentitiesResponse,
} from "./types";

const STATUS_LABEL: Record<AnswerStatus, string> = {
  answered: "Answered (every claim verified against a quote)",
  insufficient_evidence: "Not enough evidence in the documents you can access",
  conflict: "Sources conflict - human review recommended",
  permission_safe_refusal: "Cannot answer for this identity",
  review_required: "Review required - no unverified answer is shown",
  system_unavailable: "System unavailable",
};

function withCitationLinks(line: string, onOpen: (marker: number) => void): ReactNode[] {
  return line.split(/(\[\d+\])/g).map((part, i) => {
    const m = /^\[(\d+)\]$/.exec(part);
    return m ? (
      <button key={i} className="marker" onClick={() => onOpen(Number(m[1]))} aria-label={`Open citation ${m[1]}`}>
        {part}
      </button>
    ) : (
      <span key={i}>{part}</span>
    );
  });
}

function AnswerView({
  result,
  onPreview,
}: {
  result: AnswerResult;
  onPreview: (citationId: string) => void;
}) {
  const openMarker = (marker: number) => {
    const c = result.citations.find((x) => x.marker === marker);
    if (c) onPreview(c.citation_id);
  };
  const d = result.diagnostics;
  return (
    <div className={`answer status-${result.status}`}>
      <div className="chip" data-testid="status">
        {STATUS_LABEL[result.status]}
      </div>
      <div className="text">
        {result.message.split("\n").map((line, i) => (
          <p key={i}>{withCitationLinks(line, openMarker)}</p>
        ))}
      </div>
      {result.review.recommended && (
        <p className="review">Human review recommended ({result.review.reasons.join(", ")}). Nothing was published without verification.</p>
      )}
      {result.citations.length > 0 && (
        <ol className="citations" aria-label="Citations">
          {result.citations.map((c) => (
            <li key={c.citation_id}>
              <span className="marker-static">[{c.marker}]</span> <strong>{c.document_id}</strong> v{c.version} - {c.title}
              {c.section ? ` - ${c.section}` : ""}{" "}
              <span className={`badge ${c.authority}`}>{c.authority === "historical" ? "historical (retired)" : "current"}</span>{" "}
              <small>effective {c.effective_date}, {c.source_status}</small>{" "}
              <button className="link" onClick={() => onPreview(c.citation_id)}>
                Preview excerpt
              </button>
            </li>
          ))}
        </ol>
      )}
      {(result.evidence.length > 0 || d) && (
        <details className="inspect">
          <summary>
            Permitted evidence &amp; diagnostics ({result.evidence.length} item{result.evidence.length === 1 ? "" : "s"})
          </summary>
          {d && (
            <dl className="diag">
              <dt>evidence outcome</dt>
              <dd>
                {d.evidence_outcome} ({d.evidence_outcome_reasons.join(", ")})
              </dd>
              <dt>question type</dt>
              <dd>{d.intent_mode}</dd>
              <dt>model</dt>
              <dd>{d.model_id ?? "not used"}</dd>
              <dt>tokens in/out</dt>
              <dd>
                {d.prompt_tokens ?? "-"} / {d.completion_tokens ?? "-"}
              </dd>
              <dt>timings (ms)</dt>
              <dd>{Object.entries(d.timings_ms).map(([k, v]) => `${k}=${v}`).join(" ")}</dd>
              {d.claim_failures.length > 0 && (
                <>
                  <dt>claim checks failed</dt>
                  <dd>{d.claim_failures.join(", ")}</dd>
                </>
              )}
            </dl>
          )}
          <ul className="evidence">
            {result.evidence.map((e) => (
              <li key={e.citation.citation_id}>
                <strong>{e.citation.document_id}</strong> v{e.citation.version} - {e.authority.role}
                {e.retrieval.rank ? ` - rank ${e.retrieval.rank}` : ` - ${e.retrieval.via}`}
                {e.text && <pre>{e.text.length > 400 ? `${e.text.slice(0, 400)}...` : e.text}</pre>}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

export default function App() {
  const [state, dispatch] = useReducer(reducer, initialState);
  const [directory, setDirectory] = useState<IdentitiesResponse | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [preview, setPreview] = useState<CitationPreview | { error: string } | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const controller = useRef<AbortController | null>(null);
  const previewController = useRef<AbortController | null>(null);

  useEffect(() => {
    const c = new AbortController();
    getIdentities(c.signal)
      .then(setDirectory)
      .catch((e) => {
        if (!(e instanceof DOMException)) setLoadError(describeError(e));
      });
    return () => c.abort();
  }, []);

  useEffect(() => {
    if (!state.pending) return;
    setElapsed(0);
    const t = setInterval(() => setElapsed((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, [state.pending]);

  const switchUser = (userId: string) => {
    controller.current?.abort(); // outstanding request belongs to the previous identity
    previewController.current?.abort();
    setPreview(null);
    setDraft("");
    dispatch({ type: "select_user", userId: userId || null });
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const text = draft.trim();
    if (!text || !state.userId || state.pending) return;
    const { userId, epoch } = state;
    const history = historyFor([...state.messages, { id: -1, role: "user", text }]);
    setDraft("");
    dispatch({ type: "send", text });
    const c = new AbortController();
    controller.current = c;
    sendChat(userId, text, history, c.signal)
      .then((r) => dispatch({ type: "response", epoch, result: r.result, requestId: r.request_id }))
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        dispatch({ type: "fail", epoch, text: describeError(err) });
      });
  };

  const openPreview = (citationId: string) => {
    if (!state.userId) return;
    previewController.current?.abort();
    const c = new AbortController();
    previewController.current = c;
    const { userId } = state;
    getCitation(userId, citationId, c.signal)
      .then(setPreview)
      .catch((err) => {
        if (!(err instanceof DOMException)) setPreview({ error: "That excerpt is not available to you." });
      });
  };

  const current: Identity | undefined = directory?.identities.find((i) => i.user_id === state.userId);

  return (
    <div className="app">
      <header>
        <h1>Enterprise Knowledge Assistant</h1>
        <p className="notice" role="note">
          {directory?.notice ??
            "Demo identity selector - NOT authentication. It only shows permission-aware behaviour."}
        </p>
        <label>
          Acting as{" "}
          <select value={state.userId ?? ""} onChange={(e) => switchUser(e.target.value)} aria-label="Demo identity">
            <option value="">Choose an identity...</option>
            {directory?.identities.map((i) => (
              <option key={i.user_id} value={i.user_id}>
                {i.display_name} - {i.department} ({i.roles.join(", ")})
              </option>
            ))}
          </select>
        </label>
        {loadError && <p className="error">{loadError}</p>}
        {current && <small> Switching identity clears this conversation and every result shown.</small>}
      </header>

      <main>
        <section className="chat" aria-label="Conversation">
          {state.messages.length === 0 && (
            <p className="hint">
              {state.userId
                ? "Ask about policies, approvals, contracts or leave. Answers come only from documents this identity may read, with citations."
                : "Choose an identity to start."}
            </p>
          )}
          {state.messages.map((m: ChatMessage) =>
            m.role === "user" ? (
              <div key={m.id} className="msg user">
                {m.text}
              </div>
            ) : m.role === "error" ? (
              <div key={m.id} className="msg error" role="alert">
                {m.text}
              </div>
            ) : (
              <div key={m.id} className="msg assistant">
                <AnswerView result={m.result} onPreview={openPreview} />
                <small className="rid">request {m.requestId}</small>
              </div>
            ),
          )}
          {state.pending && (
            <div className="msg pending" role="status">
              Working on the local CPU model... {elapsed}s (a verified answer can take a minute or two)
            </div>
          )}
        </section>

        {preview && (
          <aside className="preview" aria-label="Citation preview">
            <button className="link close" onClick={() => setPreview(null)}>
              Close
            </button>
            {"error" in preview ? (
              <p>{preview.error}</p>
            ) : (
              <>
                <h3>
                  {preview.document_id} v{preview.version} - {preview.title}
                </h3>
                <p>
                  <small>
                    {preview.section ?? "excerpt"} - {preview.source_status} ({preview.lifecycle_state}), effective{" "}
                    {preview.effective_date}
                  </small>
                </p>
                <pre>{preview.text}</pre>
                <p>
                  <small>{preview.note}</small>
                </p>
              </>
            )}
          </aside>
        )}
      </main>

      <form onSubmit={submit} className="composer">
        <input
          value={draft}
          maxLength={1000}
          onChange={(e) => setDraft(e.target.value)}
          placeholder={state.userId ? "Ask a question..." : "Choose an identity first"}
          disabled={!state.userId}
          aria-label="Question"
        />
        <button type="submit" disabled={!state.userId || state.pending || !draft.trim()}>
          Ask
        </button>
      </form>
    </div>
  );
}
