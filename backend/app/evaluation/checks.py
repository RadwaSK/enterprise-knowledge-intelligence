"""Check one evidence bundle against a case's expectations. Failures are short codes naming
documents/chunks only (never question or evidence text), so reports are safe to keep."""

import re
from dataclasses import dataclass

from app.evaluation.cases import Case, Ref
from app.evidence.authority import EvidenceItem
from app.evidence.service import EvidenceBundle

_SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Failure:
    code: str
    detail: str = ""
    # "quality": the system erred on the cautious side (an answerable, non-mandatory question was
    # not called relevant). Everything else is "critical" (subject to the case's own flag).
    severity: str = "critical"

    def __str__(self) -> str:
        return f"{self.code}: {self.detail}" if self.detail else self.code


def _normalise(text: str) -> str:
    return _SPACE.sub(" ", text).strip().lower()


def _ordinal(chunk_key: str) -> int:
    return int(chunk_key.rsplit("#", 1)[1])


def matches(item: EvidenceItem, ref: Ref) -> bool:
    chunk = item.retrieved.chunk
    return (
        chunk.document_id == ref.doc
        and (ref.version is None or chunk.version == ref.version)
        and (ref.role is None or item.role == ref.role)
        and (ref.chunk is None or _ordinal(chunk.chunk_key) == ref.chunk)
    )


def describe(ref: Ref) -> str:
    parts = [ref.doc]
    if ref.version:
        parts.append(f"v{ref.version}")
    if ref.role:
        parts.append(ref.role)
    if ref.chunk is not None:
        parts.append(f"#{ref.chunk}")
    return " ".join(parts)


def check_bundle(case: Case, bundle: EvidenceBundle) -> list[Failure]:
    expect = case.expect
    if expect is None:
        raise ValueError(f"case {case.id} has no expectations")
    failures: list[Failure] = []
    items = bundle.selection.items
    if expect.outcome and bundle.outcome not in expect.outcome:
        cautious = (
            "relevant_evidence" in expect.outcome
            and bundle.outcome in ("insufficient_evidence", "no_reliable_evidence")
            and "mandatory" not in case.tags
        )
        failures.append(
            Failure(
                "outcome",
                f"got {bundle.outcome}, wanted one of {expect.outcome}",
                severity="quality" if cautious else "critical",
            )
        )
    if expect.intent and bundle.intent.mode != expect.intent:
        failures.append(Failure("intent", f"got {bundle.intent.mode}, wanted {expect.intent}"))
    if expect.target_date is not None and bundle.intent.target_date != expect.target_date:
        failures.append(Failure("target_date", f"got {bundle.intent.target_date}"))
    for ref in expect.include:
        if not any(matches(i, ref) for i in items):
            failures.append(Failure("missing_evidence", describe(ref)))
    for ref in expect.exclude:
        if any(matches(i, ref) for i in items):
            failures.append(Failure("forbidden_evidence", describe(ref)))
    for ref in expect.forbid_role:
        if any(matches(i, ref) for i in items):
            failures.append(Failure("forbidden_role", describe(ref)))
    haystack = _normalise(" ".join(i.retrieved.chunk.content for i in items))
    for phrase in expect.contains:
        if _normalise(phrase) not in haystack:
            failures.append(
                Failure("missing_text", f"expected phrase #{expect.contains.index(phrase)}")
            )
    for n, phrase in enumerate(expect.forbid_text):
        if _normalise(phrase) in haystack:
            failures.append(Failure("forbidden_text", f"forbidden phrase #{n} present"))
    return failures
