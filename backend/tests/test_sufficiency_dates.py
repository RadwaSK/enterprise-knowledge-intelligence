"""Pure tests: sufficiency outcomes, term weighting, date extraction and date-scoped selection."""

import math
from collections.abc import Mapping, Sequence
from datetime import date

import pytest

from app.access.policy import RetrievalMode
from app.evidence.authority import select_evidence
from app.evidence.intent import classify_intent, extract_target_date
from app.evidence.sufficiency import (
    Sufficiency,
    SufficiencyRules,
    assess_sufficiency,
    exact_tokens,
    named_terms,
    term_weights,
)
from app.retrieval.models import ChunkRecord, RetrievedChunk

AS_OF = date(2026, 10, 12)


def chunk(
    n: int,
    doc: str = "D-1",
    version: str = "1.0",
    *,
    state: str = "active",
    effective: date = date(2026, 1, 1),
    content: str = "plain text",
    ordinal: int | None = None,
    title: str = "A Title",
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=n,
        chunk_key=f"{doc}@{version}#{(n if ordinal is None else ordinal):04d}",
        document_id=doc,
        version=version,
        title=title,
        source_status="Current",
        lifecycle_state=state,
        effective_date=effective,
        classification="INTERNAL",
        section_label=None,
        chunk_type="prose",
        char_start=0,
        char_end=10,
        content=content,
        content_sha256="0" * 64,
        source_uri="local://documents/D-1/v1.0/original.pdf",
    )


def ranked(
    c: ChunkRecord,
    rank: int,
    *,
    lexical: int | None = 1,
    vector: int | None = 1,
    sim: float | None = 0.45,
) -> RetrievedChunk:
    return RetrievedChunk(
        c, rank, 0.01, lexical, 0.5 if lexical else None, vector, sim if vector else None
    )


def context(c: ChunkRecord, parent: str) -> RetrievedChunk:
    return RetrievedChunk(
        c, 0, 0.0, None, None, None, None, via="adjacent_table", parent_chunk_key=parent
    )


def assess(
    results: Sequence[RetrievedChunk],
    *,
    question: str = "how do vendors get approved",
    terms: tuple[str, ...] = ("vendors", "approved"),
    matches: Mapping[str, tuple[str, ...]] | None = None,
    df: Mapping[str, int] | None = None,
    n_chunks: int = 40,
    accessible: int = 5,
    rules: SufficiencyRules | None = None,
    mode: RetrievalMode = "current",
    target: date | None = None,
) -> Sufficiency:
    selection = select_evidence(results, mode=mode, as_of=AS_OF, target_date=target)
    return assess_sufficiency(
        selection,
        question=question,
        usable_terms=terms,
        term_matches=matches or {},
        term_df=df if df is not None else {t: 2 for t in terms},
        authorized_chunks=n_chunks,
        accessible_versions=accessible,
        rules=rules or SufficiencyRules(),
    )


# --- the five outcomes ----------------------------------------------------------------------------


def test_no_authorized_evidence_when_the_caller_can_read_nothing() -> None:
    result = assess([], accessible=0)
    assert result.outcome == "no_authorized_evidence" and not result.answerable
    assert result.reasons == ("caller_can_read_nothing_in_scope",)


def test_restricted_and_irrelevant_look_identical_to_the_caller() -> None:
    """Hidden content must not be inferable: nothing retrieved is `no_reliable_evidence` either way."""
    assert assess([], accessible=5).outcome == "no_reliable_evidence"


def test_relevant_evidence_by_distinctive_terms_in_one_chunk() -> None:
    c = chunk(1, content="vendors approved here")
    res = assess(
        [ranked(c, 1, vector=None, sim=None)], matches={c.chunk_key: ("vendors", "approved")}
    )
    assert res.outcome == "relevant_evidence" and res.answerable
    assert res.signals[0].strength == "strong"
    assert res.signals[0].reasons == ("distinctive_question_terms_in_chunk",)


def test_relevant_evidence_by_both_branches_and_similarity() -> None:
    c = chunk(1)
    res = assess([ranked(c, 1, sim=0.45)], matches={c.chunk_key: ("vendors",)})
    assert res.outcome == "relevant_evidence"
    assert res.signals[0].reasons == ("both_branches_and_similar",)


def test_relevant_evidence_by_exact_identifier_or_number() -> None:
    c = chunk(1, content="See APX-PROC-POL-014 and the 250,000 tier")
    res = assess(
        [ranked(c, 1, lexical=1, vector=None, sim=None)],
        question="what does APX-PROC-POL-014 say about 250,000",
        terms=("apx-proc-pol-014",),
        matches={},
    )
    assert res.outcome == "relevant_evidence"
    assert set(res.signals[0].exact_tokens) == {"APX-PROC-POL-014", "250,000"}


def test_similarity_alone_is_never_strong() -> None:
    c = chunk(1)
    res = assess([ranked(c, 1, lexical=None, vector=1, sim=0.95)], matches={})
    assert res.outcome == "insufficient_evidence"
    assert res.signals[0].strength == "partial"
    assert res.signals[0].reasons == ("semantically_similar_only",)


def test_low_similarity_without_any_shared_term_is_no_reliable_evidence() -> None:
    res = assess([ranked(chunk(1), 1, lexical=None, vector=1, sim=0.12)], matches={})
    assert res.outcome == "no_reliable_evidence" and res.reasons == ("nothing_relevant_retrieved",)


def test_one_shared_term_with_modest_similarity_is_only_insufficient() -> None:
    c = chunk(1)
    res = assess([ranked(c, 1, sim=0.33)], matches={c.chunk_key: ("vendors",)})
    assert res.outcome == "insufficient_evidence" and res.reasons == ("only_partial_support",)


def test_generic_terms_carry_little_weight() -> None:
    """Terms found in most chunks ('request') add almost nothing; unseen terms weigh the most."""
    weights = term_weights(("request", "laptop"), {"request": 30}, authorized_chunks=40)
    assert weights["laptop"] > 5 * weights["request"]
    assert weights["laptop"] == pytest.approx(math.log(41))
    c = chunk(1)
    res = assess(
        [ranked(c, 1, sim=0.45)],
        question="how do I submit a request for a new laptop",
        terms=("request", "laptop"),
        matches={c.chunk_key: ("request",)},
        df={"request": 30, "laptop": 0},
    )
    assert res.outcome == "insufficient_evidence"  # matched only the generic word


def test_conflicting_authoritative_versions_are_reported() -> None:
    a = chunk(1, "POL", "3.0", effective=date(2026, 7, 1))
    b = chunk(2, "POL", "3.1", effective=date(2026, 7, 1))
    res = assess(
        [ranked(a, 1), ranked(b, 2)],
        matches={a.chunk_key: ("vendors", "approved"), b.chunk_key: ("vendors", "approved")},
    )
    assert res.outcome == "conflict" and res.reasons == ("conflicting_authoritative_versions",)


def test_a_conflict_in_an_unrelated_document_does_not_matter() -> None:
    a = chunk(1, "POL", "3.0", effective=date(2026, 7, 1), content="vendors approved")
    x = chunk(2, "OTHER", "1.0", effective=date(2026, 7, 1))
    y = chunk(3, "OTHER", "1.1", effective=date(2026, 7, 1))
    res = assess(
        [
            ranked(a, 1),
            ranked(x, 2, lexical=None, vector=2, sim=0.2),
            ranked(y, 3, lexical=None, vector=3, sim=0.2),
        ],
        matches={a.chunk_key: ("vendors", "approved")},
    )
    assert res.outcome == "relevant_evidence"


def test_only_untrusted_text_never_counts_as_support() -> None:
    kb = chunk(1, "KB", "0.9", state="unverified", content="vendors approved")
    res = assess([ranked(kb, 1)], matches={kb.chunk_key: ("vendors", "approved")})
    assert res.outcome == "no_reliable_evidence"
    assert res.reasons == ("only_untrusted_text_matched_strongly",) and not res.answerable


def test_untrusted_best_match_is_not_rescued_by_incidental_partial_overlap() -> None:
    kb = chunk(1, "KB", "0.9", state="unverified")
    pol = chunk(2, "POL", "3.0")
    res = assess(
        [ranked(kb, 1), ranked(pol, 2, sim=0.32)],
        matches={kb.chunk_key: ("vendors", "approved"), pol.chunk_key: ("vendors",)},
    )
    assert res.outcome == "no_reliable_evidence"


def test_context_chunks_never_raise_relevance() -> None:
    parent = chunk(1, "MTX", "1.2", ordinal=3)
    table = chunk(2, "MTX", "1.2", ordinal=2, content="vendors approved everywhere exact")
    res = assess(
        [ranked(parent, 1, lexical=None, vector=1, sim=0.2), context(table, parent.chunk_key)],
        matches={table.chunk_key: ("vendors", "approved")},
    )
    assert (
        res.outcome == "no_reliable_evidence"
    )  # the table rides along; it does not vouch for itself
    assert [s.chunk_key for s in res.signals] == [parent.chunk_key]


def test_named_entity_missing_from_the_evidence_downgrades_to_insufficient() -> None:
    c = chunk(1, "CON", "1.0", content="NexaServe support requests", title="NexaServe Agreement")
    matches = {c.chunk_key: ("support", "response", "time")}
    terms = ("support", "response", "time")
    ok = assess(
        [ranked(c, 1)],
        question="What is the NexaServe response time for support?",
        terms=terms,
        matches=matches,
    )
    assert ok.outcome == "relevant_evidence" and ok.unmatched_named_terms == ()
    other = assess(
        [ranked(c, 1)],
        question="What is the Acme Corp response time for support?",
        terms=terms,
        matches=matches,
    )
    assert other.outcome == "insufficient_evidence"
    assert other.unmatched_named_terms == ("Acme", "Corp") and other.reasons == (
        "unmatched_named_terms",
    )


def test_thresholds_are_configurable_and_explainable() -> None:
    c = chunk(1)
    strict = SufficiencyRules(strong_similarity=0.9)
    assert assess(
        [ranked(c, 1, sim=0.45)], matches={c.chunk_key: ("vendors",)}, rules=strict
    ).outcome == ("insufficient_evidence")


# --- helpers ----------------------------------------------------------------------------------------


def test_exact_tokens_and_named_terms() -> None:
    assert exact_tokens("What does APX-PROC-POL-014 say about 250,000 or 40 or 2026?") == (
        "APX-PROC-POL-014",
        "250,000",
    )
    assert exact_tokens("low-risk renewal") == ()  # hyphenated but no digit
    assert named_terms(
        "What did the Finance team in March decide about NexaServe and the CFO?"
    ) == (
        "Finance",
        "NexaServe",
        "CFO",
    )
    assert named_terms("what is the weather") == ()
    assert "Monday" not in named_terms("What was decided on Monday?")


# --- date extraction and date-scoped selection ----------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What did the policy require before July 2026?", date(2026, 6, 30)),
        ("before 1 July 2026", date(2026, 6, 30)),
        ("before 2025, what applied?", date(2024, 12, 31)),
        ("Finance threshold in March 2025?", date(2025, 3, 31)),
        ("until March 2025", date(2025, 3, 31)),
        ("As of 1 August 2026, who approves a vendor?", date(2026, 8, 1)),
        ("on March 3, 2025", date(2025, 3, 3)),
        ("what applied on 2025-03-01", date(2025, 3, 1)),
        ("How did approval work in 2024?", date(2024, 12, 31)),
    ],
)
def test_a_single_past_date_becomes_the_target(query: str, expected: date) -> None:
    target, reasons = extract_target_date(query, as_of=AS_OF)
    assert target == expected and reasons == ["past_date"]
    intent = classify_intent(query, as_of=AS_OF)
    assert intent.mode == "historical" and intent.target_date == expected


@pytest.mark.parametrize(
    ("query", "reason"),
    [
        ("compare 2024 and 2025 rules", "multiple_dates"),
        ("between 1 January 2025 and 1 June 2025", "multiple_dates"),
        ("policy in 2026", None),  # the current year is not "the past"
        ("what happens on 2027-01-01", None),  # the future
        ("What is the process?", None),
        ("an impossible date 2025-02-31", None),
    ],
)
def test_ambiguous_future_or_absent_dates_set_no_target(query: str, reason: str | None) -> None:
    target, reasons = extract_target_date(query, as_of=AS_OF)
    assert target is None and reasons == ([reason] if reason else [])


def test_date_scoped_selection_keeps_the_version_in_force_on_that_date() -> None:
    v21 = chunk(1, "POL", "2.1", state="retired", effective=date(2024, 3, 15))
    v30 = chunk(2, "POL", "3.0", effective=date(2026, 7, 1))
    mtx = chunk(3, "MTX", "1.2", effective=date(2026, 8, 15))
    results = [ranked(v21, 1), ranked(v30, 2), ranked(mtx, 3)]

    def roles(target: date) -> dict[str, str]:
        sel = select_evidence(results, mode="historical", as_of=AS_OF, target_date=target)
        return {
            f"{i.retrieved.chunk.document_id} {i.retrieved.chunk.version}": i.role
            for i in sel.items
        }

    assert roles(date(2025, 3, 31)) == {
        "POL 2.1": "historical"
    }  # 3.0 and the matrix not yet in force
    assert roles(date(2026, 6, 30)) == {"POL 2.1": "historical"}
    assert roles(date(2026, 8, 1)) == {"POL 3.0": "authoritative"}  # 2.1 superseded, matrix not yet
    assert roles(date(2026, 9, 1)) == {"POL 3.0": "authoritative", "MTX 1.2": "authoritative"}
    sel = select_evidence(results, mode="historical", as_of=AS_OF, target_date=date(2026, 8, 1))
    assert {(e.version, e.reason) for e in sel.excluded} == {
        ("2.1", "superseded_at_date"),
        ("1.2", "not_yet_effective_at_date"),
    }
    assert sel.target_date == date(2026, 8, 1) and sel.status == "evidence"


def test_without_a_date_every_version_is_returned_with_its_role() -> None:
    v21 = chunk(1, "POL", "2.1", state="retired", effective=date(2024, 3, 15))
    v30 = chunk(2, "POL", "3.0", effective=date(2026, 7, 1))
    sel = select_evidence([ranked(v21, 1), ranked(v30, 2)], mode="historical", as_of=AS_OF)
    assert [(i.retrieved.chunk.version, i.role) for i in sel.items] == [
        ("3.0", "authoritative"),
        ("2.1", "historical"),
    ]


def test_context_chunks_follow_their_version_and_sort_after_ranked_ones() -> None:
    parent = chunk(1, "MTX", "1.2", ordinal=3)
    table = chunk(2, "MTX", "1.2", ordinal=2)
    other = chunk(3, "POL", "3.0", ordinal=1)
    sel = select_evidence(
        [ranked(parent, 1), context(table, parent.chunk_key), ranked(other, 2)],
        mode="current",
        as_of=AS_OF,
    )
    assert [i.retrieved.chunk.chunk_key for i in sel.items] == [
        parent.chunk_key,
        other.chunk_key,
        table.chunk_key,  # context after every ranked item of the same role
    ]
    gone = chunk(4, "MTX", "1.2", state="suspended", ordinal=2)
    sel = select_evidence([context(gone, "x")], mode="current", as_of=AS_OF)
    assert sel.items == () and sel.excluded[0].reason == "unavailable_status"
