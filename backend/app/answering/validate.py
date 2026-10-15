"""Conservative extractive claim validation.

A published statement must equal its authorized source quote (normalizing whitespace,
case and dashes only). Questions and titles never provide factual support. Prose quotes
must retain sentence boundaries; table amounts are checked against quoted rows. Explicit
scope restrictions in the evidence are checked separately. These checks do not prove
semantic relevance or discover conditions in documents that retrieval did not find.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

from app.answering import injection
from app.answering.prompt import PromptEvidence
from app.answering.schemas import ModelClaim, ModelOutput
from app.answering.text import (
    Interval,
    canonical_number,
    content_stems,
    intervals,
    is_bare_amount_label,
    is_year,
    normalize,
    numbers,
)


@dataclass(frozen=True)
class ClaimRules:
    min_quote_chars: int = 12
    min_quote_words: int = 3
    min_question_coverage: float = 0.25  # share of question content words the claims must touch
    # Evidence that retrieval itself rated only 'potentially relevant but insufficient' needs the
    # claims to address much more of what was asked before an answer is published.
    min_question_coverage_weak_evidence: float = 0.6
    min_amount: int = 1000  # numbers at least this large in a question must be covered


@dataclass(frozen=True)
class ClaimCheck:
    index: int
    evidence_id: str
    failures: tuple[str, ...]
    scope: str = ""  # the quote plus the text just before it in the same chunk (table row labels)

    @property
    def ok(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class ValidationReport:
    checks: tuple[ClaimCheck, ...]
    answer_failures: tuple[str, ...]
    accepted: tuple[ModelClaim, ...] = ()  # verified, de-duplicated claims (what may be published)
    dropped: int = 0  # structurally useless claims removed without failing the answer

    @property
    def ok(self) -> bool:
        return not self.answer_failures and all(c.ok for c in self.checks) and bool(self.accepted)

    def failure_codes(self) -> list[str]:
        codes = list(self.answer_failures)
        codes += [f"claim{c.index + 1}:{f}" for c in self.checks for f in c.failures]
        return codes


def check_claim(
    index: int,
    claim: ModelClaim,
    evidence: Mapping[str, PromptEvidence],
    question: str,
    rules: ClaimRules,
) -> ClaimCheck:
    failures: list[str] = []
    source = evidence.get(claim.evidence_id)
    if source is None:
        return ClaimCheck(index, claim.evidence_id, ("unknown_evidence_id",))
    quote, statement = claim.quote.strip(), claim.statement.strip()
    if (
        len(quote) < rules.min_quote_chars
        or len(quote.split()) < rules.min_quote_words
        or is_bare_amount_label(quote)
    ):
        failures.append("quote_too_short")
    elif normalize(quote) not in normalize(source.shown_text):
        failures.append("quote_not_in_evidence")
    if injection.scan(quote) or injection.scan(statement):
        failures.append("instruction_like_text_in_claim")
    if not statement:
        failures.append("empty_statement")
    if "quote_not_in_evidence" in failures or "quote_too_short" in failures or not statement:
        return ClaimCheck(index, claim.evidence_id, tuple(failures))

    if normalize(statement) != normalize(quote):
        failures.append("statement_not_extractive")
    # A substring cut from a conditional sentence can reverse its practical meaning.
    # Tables are row evidence; sentence punctuation is not meaningful there.
    if source.item.retrieved.chunk.chunk_type != "structured":
        shown = source.shown_text
        label = source.item.retrieved.chunk.section_label
        if label and shown.startswith(label):
            shown = shown[len(label) :].lstrip()
        flat, needle = normalize(shown), normalize(quote)
        at = flat.find(needle)
        before, after = flat[:at].rstrip(), flat[at + len(needle) :].lstrip()
        # Quoting the heading together with the passage is also valid.
        if at < 0:
            flat = normalize(source.shown_text)
            at = flat.find(needle)
            before, after = flat[:at].rstrip(), flat[at + len(needle) :].lstrip()
        if (before and before[-1] not in ".!?:") or (
            after and needle[-1:] not in ".!?" and after[:1] not in ".!?"
        ):
            failures.append("quote_omits_sentence_context")
    return ClaimCheck(index, claim.evidence_id, tuple(dict.fromkeys(failures)), quote)


def validate_output(
    output: ModelOutput,
    evidence: Mapping[str, PromptEvidence],
    question: str,
    rules: ClaimRules | None = None,
    *,
    weak_evidence: bool = False,
) -> ValidationReport:
    rules = rules or ClaimRules()
    if not output.can_answer:
        return ValidationReport((), ("model_declined",))
    if not output.claims:
        return ValidationReport((), ("no_claims",))
    seen: set[tuple[str, str]] = set()
    checks: list[ClaimCheck] = []
    claims: list[ModelClaim] = []
    for i, claim in enumerate(output.claims):
        key = (claim.evidence_id, normalize(claim.statement))
        if key in seen:
            continue  # a repeated claim adds nothing; it is dropped, not a failure
        seen.add(key)
        checks.append(check_claim(i, claim, evidence, question, rules))
        claims.append(claim)
    # A claim whose only defect is a too-short quote (e.g. just a table cell) carries no fact;
    # drop it. Any other defect means the model invented or distorted something: fail the answer.
    droppable = {c.index for c in checks if c.failures == ("quote_too_short",)}
    kept = [(c, cl) for c, cl in zip(checks, claims, strict=True) if c.index not in droppable]
    live_checks = tuple(c for c, _ in kept)
    accepted = tuple(cl for c, cl in kept if c.ok)
    answer_failures: tuple[str, ...] = ()
    if not live_checks:
        answer_failures = ("no_claims",)
    elif all(c.ok for c in live_checks):
        answer_failures = _answer_level_failures(
            [(cl, c.scope) for c, cl in kept],
            question,
            rules,
            weak_evidence,
            [ev.shown_text for ev in evidence.values()],
        ) + _scope_failures(accepted, evidence, question)
    return ValidationReport(live_checks, answer_failures, accepted, len(droppable))


# Source language, not document ids or fixed answers. These cues mark restrictions
# that must not disappear when an excerpt is used to grant permission.
_RESTRICTION = re.compile(
    r"\b(must|only|unless|except|provided that|subject to)\b|"
    r"\bdoes not (supersede|override|replace)\b|\bif\b.*\b(controls|consult|refer)",
    re.I,
)
_PERMISSION = re.compile(r"\b(may|allowed|permitted|satisfies|not required)\b", re.I)
_RELATION_QUESTION = re.compile(r"\b(override|supersede|precedence|prevail|controls?)\b", re.I)
_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _scope_failures(
    claims: tuple[ModelClaim, ...], evidence: Mapping[str, PromptEvidence], question: str
) -> tuple[str, ...]:
    """Withhold omitted applicable restrictions, including advisory exceptions.

    Use full retrieved chunks, not their possibly truncated prompt prefixes. A relevant
    exception must be quoted even when the model elected to cite another document.
    Permission claims citing advisory evidence require its restrictions regardless of
    keyword overlap: scope is not inferred from a model's assertion that it applies.
    """
    quoted = " ".join(normalize(c.quote) for c in claims)
    question_words = content_stems(question)
    for alias, ev in evidence.items():
        permission = any(c.evidence_id == alias and _PERMISSION.search(c.quote) for c in claims)
        advisory = "advisory" in ev.item.retrieved.chunk.source_status.casefold()
        for sentence in _SENTENCES.split(" ".join(ev.item.retrieved.chunk.content.split())):
            if not _RESTRICTION.search(sentence):
                continue
            relevant = len(content_stems(sentence) & question_words) >= 2
            relation = bool(_RELATION_QUESTION.search(question)) and bool(
                re.search(r"\b(supersede|override|controls|precedence)\b", sentence, re.I)
            )
            if (relevant or relation or (permission and advisory)) and normalize(
                sentence
            ) not in quoted:
                return ("applicable_scope_not_quoted",)
    return ()


def _bounded(iv: Interval) -> bool:
    return iv.low is not None and iv.high is not None


def _answer_level_failures(
    claims: list[tuple[ModelClaim, str]],
    question: str,
    rules: ClaimRules,
    weak_evidence: bool = False,
    evidence_texts: list[str] | None = None,
) -> tuple[str, ...]:
    """Do the verified claims, taken together, address what was asked?

    Every claim can be a faithful quote and still answer a different question. Two cheap checks:
    an amount the user asked about must be covered by some quote (verbatim or inside a stated
    range, including the row label just before the quote), and the claims must share a minimum
    fraction of the question's content words. When the evidence states a BOUNDED range that
    contains the amount (e.g. a matrix row "250,000-999,999"), an open-ended threshold elsewhere
    ("50,000 or more") does not count: the answer must use the most specific stated range.
    """
    failures: list[str] = []
    asked = {n for n in numbers(question) if not is_year(n) and Decimal(n) >= rules.min_amount}
    for n in sorted(asked, key=Decimal):
        value = Decimal(n)
        need_bounded = any(
            _bounded(iv) and iv.contains(value)
            for text in evidence_texts or []
            for iv in intervals(text)
        )
        covered = any(
            n in numbers(scope)
            or any(
                i.contains(value) and (_bounded(i) or not need_bounded) for i in intervals(scope)
            )
            for _claim, scope in claims
        )
        if not covered:
            failures.append("question_amount_not_covered")
            break
    question_stems = content_stems(question)
    if question_stems:
        claim_stems: set[str] = set()
        for c, _scope in claims:
            claim_stems |= content_stems(c.statement) | content_stems(c.quote)
        needed = (
            rules.min_question_coverage_weak_evidence
            if weak_evidence
            else rules.min_question_coverage
        )
        if len(question_stems & claim_stems) / len(question_stems) < needed:
            failures.append("claims_off_topic")
    return tuple(failures)


__all__ = [
    "ClaimCheck",
    "ClaimRules",
    "ValidationReport",
    "canonical_number",
    "check_claim",
    "validate_output",
]
