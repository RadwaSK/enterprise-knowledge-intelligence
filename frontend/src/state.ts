import type { AnswerResult, Turn } from "./types";

export type ChatMessage =
  | { id: number; role: "user"; text: string }
  | { id: number; role: "assistant"; result: AnswerResult; requestId: string }
  | { id: number; role: "error"; text: string };

export interface ChatState {
  userId: string | null;
  /** Bumped on every identity switch; a response from an older epoch is discarded. */
  epoch: number;
  messages: ChatMessage[];
  pending: boolean;
  nextId: number;
}

export type Action =
  | { type: "select_user"; userId: string | null }
  | { type: "send"; text: string }
  | { type: "response"; epoch: number; result: AnswerResult; requestId: string }
  | { type: "fail"; epoch: number; text: string };

export const MAX_MESSAGES = 40; // bounded session memory, held only in this tab
export const HISTORY_TURNS = 3; // earlier user questions sent for follow-up disambiguation

export const initialState: ChatState = { userId: null, epoch: 0, messages: [], pending: false, nextId: 1 };

const cap = (messages: ChatMessage[]): ChatMessage[] => messages.slice(-MAX_MESSAGES);

export function reducer(state: ChatState, action: Action): ChatState {
  switch (action.type) {
    case "select_user":
      // Everything tied to the previous identity is dropped: messages, evidence, pending state.
      return { ...initialState, userId: action.userId, epoch: state.epoch + 1 };
    case "send":
      return {
        ...state,
        pending: true,
        nextId: state.nextId + 1,
        messages: cap([...state.messages, { id: state.nextId, role: "user", text: action.text }]),
      };
    case "response":
      if (action.epoch !== state.epoch) return state;
      return {
        ...state,
        pending: false,
        nextId: state.nextId + 1,
        messages: cap([
          ...state.messages,
          { id: state.nextId, role: "assistant", result: action.result, requestId: action.requestId },
        ]),
      };
    case "fail":
      if (action.epoch !== state.epoch) return state;
      return {
        ...state,
        pending: false,
        nextId: state.nextId + 1,
        messages: cap([...state.messages, { id: state.nextId, role: "error", text: action.text }]),
      };
  }
}

/** Earlier questions by the user only: assistant text, evidence and citations are never re-sent. */
export function historyFor(messages: ChatMessage[]): Turn[] {
  return messages
    .filter((m): m is Extract<ChatMessage, { role: "user" }> => m.role === "user")
    .slice(-HISTORY_TURNS - 1, -1)
    .map((m) => ({ role: "user" as const, content: m.text.slice(0, 1000) }));
}
