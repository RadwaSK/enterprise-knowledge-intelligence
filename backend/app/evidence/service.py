"""Retrieval + authority selection + sufficiency as one local call (no generation).

`EvidenceFinder.find(user_id, question)` is the Phase 2 entry point: it takes a supplied user
identity and a natural-language question and returns an `EvidenceBundle` with the intent,
authorized evidence items (citations, retrieval ranks and scores, authority role), the
sufficiency outcome with its reasons, and safe diagnostics. `to_dict()` gives a JSON-safe view
that never contains storage URIs or anything the caller could not read.
"""

from dataclasses import dataclass
from datetime import date
from typing import Any

from app.access.policy import RetrievalMode
from app.evidence.authority import EvidenceSelection, select_evidence
from app.evidence.intent import Intent, classify_intent
from app.evidence.sufficiency import (
    DEFAULT_RULES,
    Sufficiency,
    SufficiencyRules,
    assess_sufficiency,
)
from app.retrieval.models import RetrievalDiagnostics, RetrievalResult
from app.retrieval.service import HybridRetriever


@dataclass(frozen=True)
class EvidenceBundle:
    question_length: int  # the question text itself is not echoed back or logged
    selection: EvidenceSelection
    intent: Intent
    diagnostics: RetrievalDiagnostics
    sufficiency: Sufficiency
    retrieval: RetrievalResult

    @property
    def outcome(self) -> str:
        return self.sufficiency.outcome

    def to_dict(self, *, include_text: bool = True) -> dict[str, Any]:
        signals = {s.chunk_key: s for s in self.sufficiency.signals}
        evidence = []
        for item in self.selection.items:
            r = item.retrieved
            c = r.chunk
            signal = signals.get(c.chunk_key)
            entry: dict[str, Any] = {
                "citation": {
                    "citation_id": c.chunk_key,
                    "document_id": c.document_id,
                    "version": c.version,
                    "title": c.title,
                    "section": c.section_label,
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    "content_sha256": c.content_sha256,
                },
                "authority": {
                    "role": item.role,
                    "reasons": list(item.reasons),
                    "lifecycle_state": c.lifecycle_state,
                    "source_status": c.source_status,
                    "effective_date": c.effective_date.isoformat(),
                },
                "retrieval": {
                    "via": r.via,
                    "parent_citation_id": r.parent_chunk_key,
                    "rank": r.rank or None,
                    "rrf_score": r.rrf_score if r.rank else None,
                    "lexical_rank": r.lexical_rank,
                    "lexical_score": r.lexical_score,
                    "vector_rank": r.vector_rank,
                    "vector_similarity": r.vector_similarity,
                },
                "support": (
                    {
                        "strength": signal.strength,
                        "weighted_coverage": round(signal.weighted_coverage, 3),
                        "matched_terms": list(signal.matched_terms),
                        "reasons": list(signal.reasons),
                    }
                    if signal
                    else None
                ),
            }
            if include_text:
                entry["text"] = c.content
            evidence.append(entry)
        d = self.diagnostics
        return {
            "outcome": self.sufficiency.outcome,
            "outcome_reasons": list(self.sufficiency.reasons),
            "unmatched_named_terms": list(self.sufficiency.unmatched_named_terms),
            "selection_status": self.selection.status,
            "intent": {
                "mode": self.intent.mode,
                "reasons": list(self.intent.reasons),
                "target_date": self.intent.target_date.isoformat()
                if self.intent.target_date
                else None,
            },
            "evidence": evidence,
            "excluded": [
                {
                    "citation_id": e.chunk_key,
                    "document_id": e.document_id,
                    "version": e.version,
                    "reason": e.reason,
                }
                for e in self.selection.excluded
            ],
            "conflicts": [
                {"document_id": c.document_id, "versions": list(c.versions), "reason": c.reason}
                for c in self.selection.conflicts
            ],
            "diagnostics": {
                "mode": d.mode,
                "lexical_terms": d.lexical_terms,
                "lexical_candidates": d.lexical_candidates,
                "vector_candidates": d.vector_candidates,
                "fused_candidates": d.fused_candidates,
                "returned": d.returned,
                "context_added": d.context_added,
                "accessible_versions": d.accessible_versions,
                "semantic": d.semantic,
                "embedding_model": d.embedding_model,
            },
        }


class EvidenceFinder:
    def __init__(self, retriever: HybridRetriever, rules: SufficiencyRules = DEFAULT_RULES) -> None:
        self._retriever = retriever
        self._rules = rules

    def find(
        self,
        user_id: object,
        query: str,
        *,
        mode: RetrievalMode | None = None,
        as_of: date | None = None,
        target_date: date | None = None,
        top_k: int | None = None,
    ) -> EvidenceBundle:
        """Ranked, cited, authority-labelled evidence plus a sufficiency outcome.

        Every call re-authorizes and re-retrieves; nothing from an earlier call is reused.
        `mode=None` lets the intent classifier choose current vs historical and extract a date;
        an explicit `mode="historical"` may carry an explicit `target_date`.
        """
        today = as_of or date.today()
        if mode is None:
            intent = classify_intent(str(query), as_of=today)
        else:
            intent = Intent(mode, ("explicit_mode",), target_date if mode == "historical" else None)
        retrieved = self._retriever.search(
            user_id,
            query,
            mode=intent.mode,
            as_of=today,
            top_k=top_k,
            date_scope=intent.target_date if intent.mode == "historical" else None,
        )
        selection = select_evidence(
            (*retrieved.results, *retrieved.context),
            mode=intent.mode,
            as_of=today,
            target_date=intent.target_date,
        )
        sufficiency = assess_sufficiency(
            selection,
            question=str(query),
            usable_terms=retrieved.usable_terms,
            term_matches=retrieved.matches(),
            term_df=retrieved.document_frequencies(),
            authorized_chunks=retrieved.authorized_chunks,
            accessible_versions=retrieved.diagnostics.accessible_versions,
            rules=self._rules,
        )
        return EvidenceBundle(
            question_length=len(str(query)),
            selection=selection,
            intent=intent,
            diagnostics=retrieved.diagnostics,
            sufficiency=sufficiency,
            retrieval=retrieved,
        )
