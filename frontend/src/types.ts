export type AnswerStatus =
  | "answered"
  | "insufficient_evidence"
  | "conflict"
  | "permission_safe_refusal"
  | "review_required"
  | "system_unavailable";

export interface Identity {
  user_id: string;
  display_name: string;
  department: string;
  roles: string[];
}

export interface IdentitiesResponse {
  notice: string;
  identities: Identity[];
}

export interface AnswerCitation {
  marker: number;
  citation_id: string;
  document_id: string;
  version: string;
  title: string;
  section: string | null;
  authority: string;
  effective_date: string;
  source_status: string;
}

export interface VerifiedClaim {
  statement: string;
  quote: string;
  citation_marker: number;
}

export interface EvidenceItem {
  citation: { citation_id: string; document_id: string; version: string; title: string; section: string | null };
  authority: { role: string; reasons: string[]; effective_date: string; source_status: string };
  retrieval: { via: string; rank: number | null; lexical_rank: number | null; vector_rank: number | null };
  support: { strength: string } | null;
  text?: string;
}

export interface Diagnostics {
  evidence_outcome: string;
  evidence_outcome_reasons: string[];
  intent_mode: string;
  model_id: string | null;
  evidence_sent: number;
  claim_failures: string[];
  prompt_tokens: number | null;
  completion_tokens: number | null;
  timings_ms: Record<string, number>;
  failed_component: string | null;
}

export interface AnswerResult {
  status: AnswerStatus;
  message: string;
  claims: VerifiedClaim[];
  citations: AnswerCitation[];
  review: { recommended: boolean; reasons: string[] };
  evidence: EvidenceItem[];
  diagnostics: Diagnostics | null;
}

export interface ChatResponse {
  request_id: string;
  result: AnswerResult;
}

export interface CitationPreview {
  citation_id: string;
  document_id: string;
  version: string;
  title: string;
  section: string | null;
  source_status: string;
  lifecycle_state: string;
  effective_date: string;
  text: string;
  note: string;
}

export type Turn = { role: "user" | "assistant"; content: string };
