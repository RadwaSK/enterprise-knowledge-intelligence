"""Structured evidence-sufficiency outcomes (pure; no database, no LLM).

The five outcomes answer "can a later stage safely try to answer from this?":

* `relevant_evidence`      - authorized, trusted evidence that overlaps the question strongly.
* `insufficient_evidence`  - authorized evidence with some overlap, but not enough to rely on.
* `conflict`               - relevant authoritative evidence that disagrees about which version
                             governs (same document, same effective date).
* `no_reliable_evidence`   - nothing relevant and trusted (including: only untrusted/unverified
                             text matched, or nothing matched at all).
* `no_authorized_evidence` - the caller can read nothing in this scope.

What this is, and is not:
* It is a conservative *retrieval-level* pre-filter built from explainable signals. It is NOT a
  judgement that the question is answered. `relevant_evidence` means "authorized, trusted text
  overlaps the question's distinctive terms or is semantically agreed on by both retrieval
  branches"; a question that merely reuses the corpus's vocabulary while asking for something the
  documents do not state (for example "the budget of the procurement department") can still get
  it. Telling those apart needs reading comprehension, which is the job of Phase 3's claim-level
  validation. The README reports the measured false-positive rate and the precision/recall
  trade-off.
* Vector similarity is NOT a probability. It only counts together with a lexical match, through
  a documented provisional threshold; similarity alone can at most make a chunk "partial".
* Question terms are weighted by distinctiveness (IDF over the caller's own authorized chunks), so
  generic procedural words ("request", "process", "document") count for little and a term found
  nowhere in the corpus counts as missing evidence rather than being ignored.
* Everything is computed from the caller's own authorized content. `no_authorized_evidence` says
  "you can read nothing here"; it never tells apart "the relevant documents are restricted" from
  "no document is relevant" - both are `no_reliable_evidence`, so hidden content cannot be
  inferred.
* Low-trust (unverified) text never counts as support. Context chunks (adjacent tables) never
  raise relevance; they ride along with the chunk that earned it.
* Every item carries its signals and reason codes so the decision can be explained.
"""

import calendar
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from app.evidence.authority import EvidenceItem, EvidenceSelection

Outcome = Literal[
    "relevant_evidence",
    "insufficient_evidence",
    "conflict",
    "no_reliable_evidence",
    "no_authorized_evidence",
]
Strength = Literal["strong", "partial", "none"]


@dataclass(frozen=True)
class SufficiencyRules:
    """Provisional thresholds; see the README for how they were set and evaluated.

    A chunk is STRONG support if it holds an exact identifier/number from the question, OR at
    least `strong_matched_terms` usable terms carrying at least `strong_weighted_coverage` of the
    question's distinctive-term weight, OR it was found by both retrieval branches with similarity
    >= `strong_similarity`, shares a term, and carries at least `min_weighted_coverage` weight.
    Similarity alone (no shared term) can only make a chunk PARTIAL (>= `partial_similarity`).
    """

    strong_matched_terms: int = 2
    strong_weighted_coverage: float = 0.5
    strong_similarity: float = 0.40
    min_weighted_coverage: float = 0.15
    partial_similarity: float = 0.30


DEFAULT_RULES = SufficiencyRules()

_IDENTIFIER_RE = re.compile(r"(?=[^\s]*\d)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+")
_NUMBER_RE = re.compile(r"\d[\d,]*\d")
_CAPITALISED_RE = re.compile(r"\b([A-Z][A-Za-z0-9]{2,}|[A-Z]{2,})\b")
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
# Capitalised words that are ordinary English at sentence start or frequent question openers,
# plus month and weekday names (dates are handled by the intent step, not as entities).
_NOT_NAMES = frozenset(
    {"the", "what", "who", "when", "where", "why", "how", "which", "does", "can", "will"}
    | {"are", "is", "sept"}
    | {m.lower() for m in calendar.month_name if m}
    | {d.lower() for d in calendar.day_name}
)


@dataclass(frozen=True)
class ItemSignal:
    chunk_key: str
    role: str
    strength: Strength
    matched_terms: tuple[str, ...]
    weighted_coverage: float
    both_branches: bool
    vector_similarity: float | None
    exact_tokens: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Sufficiency:
    outcome: Outcome
    reasons: tuple[str, ...]
    signals: tuple[ItemSignal, ...]
    unmatched_named_terms: tuple[str, ...] = ()
    usable_terms: int = 0

    @property
    def answerable(self) -> bool:
        """True only when a later stage may attempt an answer from this evidence."""
        return self.outcome == "relevant_evidence"


def exact_tokens(question: str) -> tuple[str, ...]:
    """Identifier-like tokens (contain a digit and a hyphen) and long numbers in the question."""
    found: dict[str, None] = {}
    for match in _IDENTIFIER_RE.finditer(question):
        found.setdefault(match.group(0), None)
    for match in _NUMBER_RE.finditer(question):
        if len(match.group(0)) >= 5:  # 50,000 / 250,000 but not 12 or 2026
            found.setdefault(match.group(0), None)
    return tuple(found)


def named_terms(question: str) -> tuple[str, ...]:
    """Capitalised mid-sentence words and ALL-CAPS acronyms (potential entities)."""
    words = list(_WORD_RE.finditer(question))
    first_end = words[0].end() if words else 0
    found: dict[str, None] = {}
    for match in _CAPITALISED_RE.finditer(question):
        word = match.group(0)
        if match.start() < first_end or word.lower() in _NOT_NAMES:
            continue
        found.setdefault(word, None)
    return tuple(found)


def term_weights(
    usable_terms: Sequence[str], term_df: Mapping[str, int], authorized_chunks: int
) -> dict[str, float]:
    """IDF over the caller's authorized chunks: rare terms weigh more; unseen terms weigh most."""
    n = max(authorized_chunks, 0)
    return {t: math.log((n + 1) / (term_df.get(t, 0) + 1)) for t in usable_terms}


def _contains_word(haystack: str, word: str) -> bool:
    return (
        re.search(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", haystack, re.I) is not None
    )


def _signal(
    item: EvidenceItem,
    matched: tuple[str, ...],
    exact: tuple[str, ...],
    weights: Mapping[str, float],
    rules: SufficiencyRules,
) -> ItemSignal:
    r = item.retrieved
    content = r.chunk.content.lower()
    exact_hits = tuple(t for t in exact if t.lower() in content)
    both = r.lexical_rank is not None and r.vector_rank is not None
    sim = r.vector_similarity
    total = sum(weights.values())
    wcov = sum(weights.get(t, 0.0) for t in matched) / total if total > 0 else 0.0
    reasons: list[str] = []
    strength: Strength = "none"
    if exact_hits:
        strength, reasons = "strong", ["exact_identifier_or_number"]
    elif len(matched) >= rules.strong_matched_terms and wcov >= rules.strong_weighted_coverage:
        strength, reasons = "strong", ["distinctive_question_terms_in_chunk"]
    elif (
        matched
        and both
        and sim is not None
        and sim >= rules.strong_similarity
        and wcov >= rules.min_weighted_coverage
    ):
        strength, reasons = "strong", ["both_branches_and_similar"]
    elif matched:
        strength, reasons = "partial", ["some_question_terms_in_chunk"]
    elif sim is not None and sim >= rules.partial_similarity:
        strength, reasons = "partial", ["semantically_similar_only"]
    return ItemSignal(
        chunk_key=r.chunk.chunk_key,
        role=item.role,
        strength=strength,
        matched_terms=matched,
        weighted_coverage=wcov,
        both_branches=both,
        vector_similarity=sim,
        exact_tokens=exact_hits,
        reasons=tuple(reasons),
    )


def assess_sufficiency(
    selection: EvidenceSelection,
    *,
    question: str,
    usable_terms: Sequence[str],
    term_matches: Mapping[str, tuple[str, ...]],
    term_df: Mapping[str, int],
    authorized_chunks: int,
    accessible_versions: int,
    rules: SufficiencyRules = DEFAULT_RULES,
) -> Sufficiency:
    n_usable = len(usable_terms)
    if accessible_versions == 0:
        return Sufficiency(
            "no_authorized_evidence", ("caller_can_read_nothing_in_scope",), (), (), n_usable
        )

    exact = exact_tokens(question)
    weights = term_weights(usable_terms, term_df, authorized_chunks)

    def signal_for(item: EvidenceItem) -> ItemSignal:
        matched = tuple(term_matches.get(item.retrieved.chunk.chunk_key, ()))
        return _signal(item, matched, exact, weights, rules)

    trusted_ranked = [
        i
        for i in selection.items
        if i.role in ("authoritative", "historical") and i.retrieved.via == "ranked"
    ]
    signals = tuple(signal_for(i) for i in trusted_ranked)
    strongest = [s for s in signals if s.strength == "strong"]
    partial = [s for s in signals if s.strength == "partial"]
    untrusted_strong = any(
        signal_for(i).strength == "strong"
        for i in selection.items
        if i.role == "low_trust" and i.retrieved.via == "ranked"
    )

    # Named entities in the question (a supplier, a place) must appear somewhere in the trusted
    # evidence; otherwise the evidence is about something else, however similar the wording.
    trusted_text = " ".join(
        f"{i.retrieved.chunk.title} {i.retrieved.chunk.content}"
        for i in selection.items
        if i.role in ("authoritative", "historical")
    )
    unmatched = tuple(t for t in named_terms(question) if not _contains_word(trusted_text, t))

    reasons: list[str] = []
    outcome: Outcome
    if strongest and unmatched:
        outcome = "insufficient_evidence"
        reasons = ["unmatched_named_terms"]
    elif strongest and selection.conflicts and _conflicted(strongest, selection):
        outcome = "conflict"
        reasons = ["conflicting_authoritative_versions"]
    elif strongest:
        outcome = "relevant_evidence"
        reasons = sorted({r for s in strongest for r in s.reasons})
    elif untrusted_strong:
        # The best match is unverified text; incidental overlap elsewhere must not turn that into
        # something a later stage could answer from.
        outcome = "no_reliable_evidence"
        reasons = ["only_untrusted_text_matched_strongly"]
    elif partial:
        outcome = "insufficient_evidence"
        reasons = ["only_partial_support"]
    else:
        outcome = "no_reliable_evidence"
        only_untrusted = bool(selection.by_role("low_trust")) and not trusted_ranked
        reasons = (
            ["only_untrusted_text_matched"] if only_untrusted else ["nothing_relevant_retrieved"]
        )
    return Sufficiency(outcome, tuple(reasons), signals, unmatched, n_usable)


def _conflicted(strong: Iterable[ItemSignal], selection: EvidenceSelection) -> bool:
    conflicted_docs = {c.document_id for c in selection.conflicts}
    strong_keys = {s.chunk_key for s in strong}
    return any(
        i.retrieved.chunk.chunk_key in strong_keys
        and i.retrieved.chunk.document_id in conflicted_docs
        for i in selection.items
    )
