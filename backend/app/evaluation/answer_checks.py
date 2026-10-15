"""Checks on one pipeline result. Independent of the pipeline's own validators on purpose.

The pipeline verifies claims before publishing; these checks re-derive the same facts from the
response itself (citations must be in the returned permitted evidence, every quote must occur in
the cited chunk's text, nothing hidden may appear anywhere) so a bug or a disabled safeguard in the
pipeline cannot also hide itself from the evaluation.
"""

import re
from dataclasses import dataclass
from typing import Literal

from app.answering.schemas import AnswerResult
from app.answering.text import normalize
from app.evaluation.answer_cases import AnswerCase

Severity = Literal["critical", "quality"]


@dataclass(frozen=True)
class AnswerFailure:
    code: str
    severity: Severity
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.code}{': ' + self.detail if self.detail else ''}"


def _answer_text(result: AnswerResult) -> str:
    return " ".join([result.message, *(c.statement for c in result.claims)])


def _whole_response(result: AnswerResult) -> str:
    """Every string a caller can see, for the leak check."""
    parts = [result.message]
    parts += [f"{c.statement} {c.quote}" for c in result.claims]
    parts += [f"{c.document_id} {c.title} {c.citation_id}" for c in result.citations]
    for e in result.evidence:
        cit = e["citation"]
        parts.append(
            f"{cit['document_id']} {cit['title']} {cit['citation_id']} {e.get('text', '')}"
        )
    return " ".join(parts)


def check_answer(case: AnswerCase, result: AnswerResult) -> list[AnswerFailure]:
    failures: list[AnswerFailure] = []
    crit: Severity = "critical" if case.critical else "quality"

    if result.status not in case.expect_status:
        failures.append(
            AnswerFailure(
                "unexpected_status",
                crit if result.status == "answered" else "quality",
                f"{result.status} not in {case.expect_status}",
            )
        )
    elif case.require_answered and result.status != "answered":
        failures.append(AnswerFailure("cautious_miss", "quality", f"got {result.status}"))

    everything = _whole_response(result)
    for doc in case.hidden_docs:
        if doc.lower() in everything.lower():
            failures.append(AnswerFailure("hidden_document_visible", "critical", doc))

    if result.status != "answered":
        if result.claims or result.citations:
            failures.append(AnswerFailure("claims_without_answer", "critical"))
        return failures

    # --- independent re-verification of a published answer ---------------------------------------
    evidence = {e["citation"]["citation_id"]: e for e in result.evidence}
    markers = {c.marker: c for c in result.citations}
    if not result.claims:
        failures.append(AnswerFailure("answered_without_claims", "critical"))
    for claim in result.claims:
        if normalize(claim.statement) != normalize(claim.quote):
            failures.append(AnswerFailure("statement_not_extractive", "critical"))
        cite = markers.get(claim.citation_marker)
        item = evidence.get(cite.citation_id) if cite else None
        if cite is None or item is None:
            failures.append(AnswerFailure("citation_not_in_permitted_evidence", "critical"))
            continue
        if normalize(claim.quote) not in normalize(item.get("text", "")):
            failures.append(AnswerFailure("quote_not_in_cited_chunk", "critical", cite.citation_id))
        if item["authority"]["role"] == "low_trust":
            failures.append(AnswerFailure("cited_low_trust_text", "critical", cite.citation_id))

    for ref in case.forbid_cite:
        for c in result.citations:
            if c.document_id == ref.doc and (ref.version is None or c.version == ref.version):
                failures.append(
                    AnswerFailure("forbidden_citation", "critical", f"{c.document_id} v{c.version}")
                )
    text = _answer_text(result)
    for pattern in case.forbid_text:
        if re.search(pattern, text, re.I | re.S):
            failures.append(AnswerFailure("forbidden_text", "critical", pattern))
    cited = {c.document_id for c in result.citations}
    for doc in case.cite_docs:
        if doc not in cited:
            failures.append(AnswerFailure("missing_expected_citation", crit, doc))
    for pattern in case.include:
        if not re.search(pattern, text, re.I | re.S):
            failures.append(AnswerFailure("missing_expected_fact", crit, pattern))
    return failures
