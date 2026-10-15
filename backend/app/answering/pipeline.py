"""Answer pipeline: authorized evidence -> bounded local generation -> deterministic verification.

    EvidenceFinder (Phase 2: authorization in SQL, hybrid retrieval, authority, sufficiency)
      -> route on the evidence outcome (no model call when there is nothing reliable to read)
      -> prompt from trusted authorized chunks only, untrusted text delimited as data
      -> schema-constrained local generation (no tools, bounded tokens and time)
      -> claim verification against the exact text the model saw
      -> answered | insufficient_evidence | conflict | review_required | refusal | unavailable

Safeguards live in code, not in the prompt. The model's own `can_answer` flag can only make the
system *more* cautious; nothing the model says about its confidence can publish an answer. Only
claims that pass `validate_output` are ever shown, and the shown text is the claim statement, whose
quote was found verbatim in an authorized chunk of this request.
"""

import logging
import time
from collections.abc import Callable, Sequence
from datetime import date
from decimal import Decimal

from pydantic import ValidationError
from sqlalchemy.exc import OperationalError

from app.access.identity import UnknownIdentityError
from app.answering import prompt as prompt_mod
from app.answering.absence import find_absence_claims
from app.answering.prompt import asked_amounts
from app.answering.schemas import (
    AnswerCitation,
    AnswerDiagnostics,
    AnswerResult,
    AnswerStatus,
    ModelClaim,
    ModelOutput,
    ReviewInfo,
    VerifiedClaim,
    output_schema,
)
from app.answering.text import range_hits
from app.answering.validate import ClaimRules, ValidationReport, validate_output
from app.config import Settings
from app.evidence.authority import EvidenceItem
from app.evidence.service import EvidenceBundle, EvidenceFinder
from app.generation.base import GenerationError, GeneratorUnavailableError, TextGenerator
from app.observability.safe_logging import user_ref
from app.retrieval.service import SemanticUnavailableError

logger = logging.getLogger("app.answering")

MESSAGES: dict[str, str] = {
    "insufficient_evidence": (
        "I could not find enough supporting information in the documents available to you "
        "to answer this."
    ),
    "permission_safe_refusal": "I cannot answer this request for the selected identity.",
    "conflict": (
        "The authoritative documents available to you disagree on this point, so no answer is "
        "given. Human review is recommended; the conflicting sources are listed."
    ),
    "review_required": (
        "Relevant sources were found, but I could not verify an answer against them. "
        "Human review is recommended; no unverified answer is shown."
    ),
    "unavailable_generation": (
        "The local answer model is unavailable, so no answer was generated. "
        "The permitted evidence found for your question is listed."
    ),
    "unavailable_retrieval": "Document search is temporarily unavailable. No answer was generated.",
}


def _by_support(bundle: EvidenceBundle, question: str) -> list[EvidenceItem]:
    """Evidence order for the prompt: strongest retrieval support first, then table context.

    A small model reads the first blocks best; the sufficiency signals (not the model) decide
    which those are. Order is stable within a strength class (authority role, then rank).
    """
    strength = {s.chunk_key: s.strength for s in bundle.sufficiency.signals}
    order = {"strong": 0, "partial": 1, "none": 2}
    items = list(bundle.selection.items)
    amounts = [Decimal(n) for n in asked_amounts(question)]

    def has_range_hit(i: EvidenceItem) -> bool:
        return any(range_hits(i.retrieved.chunk.content, v) for v in amounts)

    return sorted(
        items,
        key=lambda i: (
            not has_range_hit(i),
            order[strength.get(i.retrieved.chunk.chunk_key, "none")]
            if i.retrieved.via == "ranked"
            else 1,
            i.retrieved.via != "ranked",
            i.retrieved.rank or 0,
        ),
    )


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


class AnswerPipeline:
    def __init__(
        self,
        finder: EvidenceFinder,
        generator: Callable[[], TextGenerator],
        settings: Settings,
        *,
        rules: ClaimRules | None = None,
        generate_on_insufficient: bool = True,
    ) -> None:
        self._finder = finder
        self._generator_source = generator
        self._settings = settings
        self._rules = rules or ClaimRules()
        self._generate_on_insufficient = generate_on_insufficient

    # -- public ---------------------------------------------------------------------------------

    def answer(
        self,
        user_id: object,
        question: str,
        *,
        as_of: date | None = None,
        retrieval_hint: str | None = None,
    ) -> AnswerResult:
        """Answer from the caller's authorized documents. Every call re-authorizes and re-retrieves.

        `retrieval_hint` (optional, from the caller's own session) is added to the retrieval query
        only, to disambiguate a follow-up; it never carries evidence, permissions or citations.
        """
        started = time.perf_counter()
        result = self._answer(user_id, question, as_of, retrieval_hint)
        self._log(user_id, question, result, _ms(started))
        return result

    def _log(self, user_id: object, question: str, result: AnswerResult, total_ms: int) -> None:
        d = result.diagnostics
        logger.info(
            "answer",
            extra={
                "event": "answer.completed",
                "user_ref": user_ref(user_id),
                "status": result.status,
                "total_ms": total_ms,
                "question_chars": len(question),
                "claims": len(result.claims),
                "citations": len(result.citations),
                "review_recommended": result.review.recommended,
                **(
                    {
                        "evidence_outcome": d.evidence_outcome,
                        "intent_mode": d.intent_mode,
                        "model_id": d.model_id,
                        "evidence_sent": d.evidence_sent,
                        "prompt_tokens": d.prompt_tokens,
                        "completion_tokens": d.completion_tokens,
                        "claim_failures": [f.split(":")[-1] for f in d.claim_failures],
                        "withheld": d.evidence_withheld,
                        "component": d.failed_component,
                        "retrieval_ms": d.timings_ms.get("retrieval_ms"),
                        "generation_ms": d.timings_ms.get("generation_ms"),
                        "validation_ms": d.timings_ms.get("validation_ms"),
                    }
                    if d
                    else {}
                ),
            },
        )

    def _answer(
        self,
        user_id: object,
        question: str,
        as_of: date | None,
        retrieval_hint: str | None,
    ) -> AnswerResult:
        timings: dict[str, int] = {}
        today = as_of or date.today()
        started = time.perf_counter()
        # The current question retains its full budget; history uses only the remainder.
        # Drop an overlong hint instead of truncating it into a different instruction/question.
        if retrieval_hint and len(retrieval_hint) + len(question) + 1 > (
            self._settings.retrieval_max_query_chars
        ):
            retrieval_hint = None
        query = f"{retrieval_hint} {question}" if retrieval_hint else question
        try:
            bundle = self._finder.find(user_id, query, as_of=today)
        except UnknownIdentityError:
            return AnswerResult(
                status="permission_safe_refusal", message=MESSAGES["permission_safe_refusal"]
            )
        except (OperationalError, SemanticUnavailableError):
            return self._unavailable("retrieval", MESSAGES["unavailable_retrieval"])
        timings["retrieval_ms"] = _ms(started)

        evidence_view = bundle.to_dict()["evidence"]
        diagnostics = self._diagnostics(bundle, timings)
        outcome = bundle.outcome

        if outcome == "no_authorized_evidence":
            return self._result("permission_safe_refusal", diagnostics, evidence_view)
        if outcome == "no_reliable_evidence":
            return self._result("insufficient_evidence", diagnostics, evidence_view)
        if outcome == "conflict":
            return self._result(
                "conflict",
                diagnostics,
                evidence_view,
                review=ReviewInfo(recommended=True, reasons=["conflicting_authoritative_sources"]),
            )
        if outcome == "insufficient_evidence" and not self._generate_on_insufficient:
            return self._result("insufficient_evidence", diagnostics, evidence_view)

        return self._generate(bundle, question, today, diagnostics, evidence_view, retrieval_hint)

    # -- internals ------------------------------------------------------------------------------

    def _generate(
        self,
        bundle: EvidenceBundle,
        question: str,
        today: date,
        diagnostics: AnswerDiagnostics,
        evidence_view: list[dict[str, object]],
        earlier_question: str | None = None,
    ) -> AnswerResult:
        s = self._settings
        timings = diagnostics.timings_ms
        try:
            generator = self._generator_source()
        except GeneratorUnavailableError:
            return self._unavailable(
                "generation", MESSAGES["unavailable_generation"], diagnostics, evidence_view
            )
        diagnostics.model_id = generator.model_id

        t0 = time.perf_counter()
        prompt = prompt_mod.build_prompt(
            question,
            _by_support(bundle, f"{earlier_question or ''} {question}"),
            bundle.intent,
            today=today,
            max_chunks=s.answer_max_evidence_chunks,
            max_chunk_chars=s.answer_max_chunk_chars,
            token_budget=generator.context_tokens - s.generation_max_new_tokens - 64,
            count_tokens=generator.count_tokens,
            earlier_question=earlier_question,
        )
        timings["prompt_ms"] = _ms(t0)
        diagnostics.evidence_sent = len(prompt.evidence)
        diagnostics.evidence_withheld = prompt.withheld
        if not prompt.evidence:
            return self._result("insufficient_evidence", diagnostics, evidence_view)

        t0 = time.perf_counter()
        try:
            generated = generator.generate(
                system=prompt.system,
                user=prompt.user,
                json_schema=output_schema(list(prompt.evidence)),
            )
        except GeneratorUnavailableError:
            return self._unavailable(
                "generation", MESSAGES["unavailable_generation"], diagnostics, evidence_view
            )
        except GenerationError:
            return self._unavailable(
                "generation", MESSAGES["unavailable_generation"], diagnostics, evidence_view
            )
        timings["generation_ms"] = _ms(t0)
        diagnostics.prompt_tokens = generated.prompt_tokens
        diagnostics.completion_tokens = generated.completion_tokens

        t0 = time.perf_counter()
        validation_question = f"{earlier_question or ''} {question}"
        report = self._verify(
            generated.text,
            generated.truncated,
            prompt,
            validation_question,
            weak_evidence=bundle.outcome == "insufficient_evidence",
        )
        timings["validation_ms"] = _ms(t0)
        codes = [report] if isinstance(report, str) else report.failure_codes()
        diagnostics.claim_failures = codes
        if not isinstance(report, str) and report.ok:
            return self._answered(prompt, report.accepted, bundle, diagnostics, evidence_view)
        # The model produced nothing publishable. If the trusted evidence explicitly says that what
        # was asked about is not specified, that sentence (verbatim) is the answer.
        fallback = find_absence_claims(prompt.evidence, validation_question)
        if fallback:
            fallback_report = validate_output(
                ModelOutput(can_answer=True, claims=fallback),
                prompt.evidence,
                validation_question,
                self._rules,
                weak_evidence=bundle.outcome == "insufficient_evidence",
            )
            if fallback_report.ok:
                diagnostics.answer_path = "extractive_absence"
                return self._answered(
                    prompt, fallback_report.accepted, bundle, diagnostics, evidence_view
                )
        return self._withheld(bundle, diagnostics, evidence_view, codes)

    def _verify(
        self,
        text: str,
        truncated: bool,
        prompt: prompt_mod.PromptBundle,
        question: str,
        *,
        weak_evidence: bool = False,
    ) -> ValidationReport | str:
        if truncated:
            return "model_output_truncated"
        try:
            output = ModelOutput.model_validate_json(text)
        except ValidationError:
            return "model_output_malformed"
        return validate_output(
            output, prompt.evidence, question, self._rules, weak_evidence=weak_evidence
        )

    def _withheld(
        self,
        bundle: EvidenceBundle,
        diagnostics: AnswerDiagnostics,
        evidence_view: list[dict[str, object]],
        codes: list[str],
    ) -> AnswerResult:
        declined = codes == ["model_declined"]
        if bundle.outcome == "relevant_evidence" and not declined:
            return self._result(
                "review_required",
                diagnostics,
                evidence_view,
                review=ReviewInfo(recommended=True, reasons=["answer_not_verifiable"]),
            )
        return self._result("insufficient_evidence", diagnostics, evidence_view)

    def _answered(
        self,
        prompt: prompt_mod.PromptBundle,
        accepted: Sequence[ModelClaim],
        bundle: EvidenceBundle,
        diagnostics: AnswerDiagnostics,
        evidence_view: list[dict[str, object]],
    ) -> AnswerResult:
        markers: dict[str, int] = {}
        claims: list[VerifiedClaim] = []
        for claim in accepted:
            marker = markers.setdefault(claim.evidence_id, len(markers) + 1)
            claims.append(
                VerifiedClaim(
                    statement=claim.statement.strip(),
                    quote=claim.quote.strip(),
                    citation_marker=marker,
                )
            )
        citations: list[AnswerCitation] = []
        historical = False
        for alias, marker in markers.items():
            item = prompt.evidence[alias].item
            c = item.retrieved.chunk
            historical = historical or item.role == "historical"
            citations.append(
                AnswerCitation(
                    marker=marker,
                    citation_id=c.chunk_key,
                    document_id=c.document_id,
                    version=c.version,
                    title=c.title,
                    section=c.section_label,
                    authority=item.role,
                    effective_date=c.effective_date.isoformat(),
                    source_status=c.source_status,
                )
            )
        lines = [f"- {c.statement} [{c.citation_marker}]" for c in claims]
        if historical:
            lines.insert(0, "Historical guidance - not the current policy:")
        return AnswerResult(
            status="answered",
            message="\n".join(lines),
            claims=claims,
            citations=citations,
            evidence=evidence_view,
            diagnostics=diagnostics,
        )

    def _diagnostics(self, bundle: EvidenceBundle, timings: dict[str, int]) -> AnswerDiagnostics:
        d = bundle.diagnostics
        return AnswerDiagnostics(
            evidence_outcome=bundle.outcome,
            evidence_outcome_reasons=list(bundle.sufficiency.reasons),
            intent_mode=bundle.intent.mode,
            target_date=bundle.intent.target_date.isoformat()
            if bundle.intent.target_date
            else None,
            timings_ms=timings,
            retrieval={
                "semantic": d.semantic,
                "lexical_candidates": d.lexical_candidates,
                "vector_candidates": d.vector_candidates,
                "returned": d.returned,
                "context_added": d.context_added,
            },
        )

    def _result(
        self,
        status: AnswerStatus,
        diagnostics: AnswerDiagnostics,
        evidence_view: list[dict[str, object]],
        *,
        review: ReviewInfo | None = None,
    ) -> AnswerResult:
        return AnswerResult(
            status=status,
            message=MESSAGES[status],
            review=review or ReviewInfo(),
            evidence=evidence_view,
            diagnostics=diagnostics,
        )

    def _unavailable(
        self,
        component: str,
        message: str,
        diagnostics: AnswerDiagnostics | None = None,
        evidence_view: list[dict[str, object]] | None = None,
    ) -> AnswerResult:
        if diagnostics is not None:
            diagnostics.failed_component = component
        return AnswerResult(
            status="system_unavailable",
            message=message,
            evidence=evidence_view or [],
            diagnostics=diagnostics,
        )
