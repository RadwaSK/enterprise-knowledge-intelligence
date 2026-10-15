"""Pure tests: RRF fusion, authority-aware evidence selection, and intent classification."""

from datetime import date

import pytest

from app.evidence.authority import EvidenceSelection, select_evidence
from app.evidence.intent import classify_intent
from app.retrieval.fusion import fuse
from app.retrieval.models import BranchHit, ChunkRecord, RetrievedChunk

AS_OF = date(2026, 10, 12)


def chunk(
    chunk_id: int,
    doc: str = "D-1",
    version: str = "1.0",
    *,
    state: str = "active",
    effective: date = date(2026, 1, 1),
    title: str = "T",
    status: str = "Current",
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        chunk_key=f"{doc}@{version}#{chunk_id:04d}",
        document_id=doc,
        version=version,
        title=title,
        source_status=status,
        lifecycle_state=state,
        effective_date=effective,
        classification="INTERNAL",
        section_label=None,
        chunk_type="prose",
        char_start=0,
        char_end=10,
        content="x",
        content_sha256="0" * 64,
        source_uri="local://documents/D-1/v1.0/original.pdf",
    )


def hit(c: ChunkRecord, rank: int, score: float = 1.0) -> BranchHit:
    return BranchHit(c, rank, score)


def retrieved(c: ChunkRecord, rank: int) -> RetrievedChunk:
    return RetrievedChunk(c, rank, 1 / (60 + rank), rank, 1.0, None, None)


# --- fusion ------------------------------------------------------------------------------------


def test_rrf_scores_match_the_formula_and_keep_branch_details() -> None:
    a, b, c = chunk(1), chunk(2), chunk(3)
    out = fuse([hit(a, 1, 0.9), hit(b, 2, 0.5)], [hit(c, 1, 0.8), hit(a, 3, 0.4)], k=60)
    by_key = {r.chunk.chunk_id: r for r in out}
    assert by_key[1].rrf_score == pytest.approx(1 / 61 + 1 / 63)
    assert by_key[2].rrf_score == pytest.approx(1 / 62)
    assert by_key[3].rrf_score == pytest.approx(1 / 61)
    assert (by_key[1].lexical_rank, by_key[1].vector_rank) == (1, 3)
    assert (by_key[1].lexical_score, by_key[1].vector_similarity) == (0.9, 0.4)
    assert by_key[1].branches == ("lexical", "vector") and by_key[2].branches == ("lexical",)
    assert by_key[3].branches == ("vector",) and by_key[3].lexical_rank is None
    assert [r.chunk.chunk_id for r in out] == [1, 3, 2]  # best first
    assert [r.rank for r in out] == [1, 2, 3]


def test_rrf_deduplicates_and_truncates_to_top_k() -> None:
    chunks = [chunk(i) for i in range(1, 7)]
    out = fuse([hit(c, i) for i, c in enumerate(chunks, 1)], [hit(chunks[0], 1)], top_k=3)
    assert len(out) == 3 and len({r.chunk.chunk_id for r in out}) == 3


def test_rrf_weights_change_the_order() -> None:
    a, b = chunk(1), chunk(2)
    lexical, vector = [hit(a, 1)], [hit(b, 1)]
    assert fuse(lexical, vector, lexical_weight=2.0)[0].chunk.chunk_id == 1
    assert fuse(lexical, vector, vector_weight=2.0)[0].chunk.chunk_id == 2
    assert [r.chunk.chunk_id for r in fuse(lexical, vector, lexical_weight=0.0)] == [2, 1]


def test_rrf_ties_break_deterministically_by_best_rank_then_key() -> None:
    a, b = chunk(1, "A-DOC"), chunk(2, "B-DOC")
    out1 = fuse([hit(b, 1)], [hit(a, 1)])  # identical scores and ranks -> key order
    out2 = fuse([hit(a, 1)], [hit(b, 1)])
    assert [r.chunk.chunk_key for r in out1] == [r.chunk.chunk_key for r in out2]
    assert out1[0].chunk.document_id == "A-DOC"


def test_rrf_empty_branches_and_invalid_parameters() -> None:
    assert fuse([], []) == []
    assert [r.chunk.chunk_id for r in fuse([hit(chunk(1), 1)], [])] == [1]
    for bad in ({"k": 0}, {"top_k": 0}, {"lexical_weight": -1.0}, {"vector_weight": -0.1}):
        with pytest.raises(ValueError, match="invalid fusion"):
            fuse([], [], **bad)


# --- authority selection -----------------------------------------------------------------------


def roles(sel: EvidenceSelection) -> dict[tuple[str, str], str]:
    return {(i.retrieved.chunk.document_id, i.retrieved.chunk.version): i.role for i in sel.items}


def test_retired_version_is_excluded_for_current_questions() -> None:
    new = chunk(1, "POL", "3.0", effective=date(2026, 7, 1))
    old = chunk(2, "POL", "2.1", state="retired", effective=date(2024, 3, 15))
    sel = select_evidence([retrieved(old, 1), retrieved(new, 2)], mode="current", as_of=AS_OF)
    assert roles(sel) == {("POL", "3.0"): "authoritative"}
    assert [(e.version, e.reason) for e in sel.excluded] == [("2.1", "retired_version")]
    assert sel.status == "evidence"


def test_retired_version_is_historical_and_never_outranks_current_in_historical_mode() -> None:
    new = chunk(1, "POL", "3.0", effective=date(2026, 7, 1))
    old = chunk(2, "POL", "2.1", state="retired", effective=date(2024, 3, 15))
    sel = select_evidence([retrieved(old, 1), retrieved(new, 2)], mode="historical", as_of=AS_OF)
    assert roles(sel) == {("POL", "3.0"): "authoritative", ("POL", "2.1"): "historical"}
    assert [i.role for i in sel.items] == ["authoritative", "historical"]  # current listed first
    assert sel.status == "evidence"


def test_latest_effective_date_wins_within_a_document_not_the_version_string() -> None:
    v10 = chunk(1, "POL", "10.0", effective=date(2025, 1, 1))
    v9 = chunk(2, "POL", "9.0", effective=date(2026, 1, 1))  # lexicographically "9.0" > "10.0" too
    v2 = chunk(3, "POL", "2.0", effective=date(2026, 6, 1))  # and "2.0" is the newest by date
    sel = select_evidence(
        [retrieved(v10, 1), retrieved(v9, 2), retrieved(v2, 3)], mode="current", as_of=AS_OF
    )
    assert roles(sel) == {("POL", "2.0"): "authoritative"}
    assert {e.reason for e in sel.excluded} == {"superseded_by_later_effective_version"}


def test_same_effective_date_is_a_conflict_and_both_versions_are_kept() -> None:
    a = chunk(1, "POL", "3.0", effective=date(2026, 7, 1))
    b = chunk(2, "POL", "3.1", effective=date(2026, 7, 1))
    sel = select_evidence([retrieved(a, 1), retrieved(b, 2)], mode="current", as_of=AS_OF)
    assert sel.status == "conflict"
    assert sel.conflicts[0].document_id == "POL" and sel.conflicts[0].versions == ("3.0", "3.1")
    assert set(roles(sel).values()) == {"authoritative"} and len(sel.items) == 2


def test_different_documents_are_never_ranked_against_each_other_by_date() -> None:
    policy = chunk(1, "POL", "3.0", effective=date(2026, 7, 1), title="Vendor Policy")
    matrix = chunk(2, "MTX", "1.2", effective=date(2026, 8, 15), title="Approval Matrix")
    memo = chunk(3, "MEM", "1.0", effective=date(2026, 8, 20), status="Active advisory")
    sel = select_evidence(
        [retrieved(memo, 1), retrieved(matrix, 2), retrieved(policy, 3)],
        mode="current",
        as_of=AS_OF,
    )
    assert roles(sel) == {
        k: "authoritative" for k in (("POL", "3.0"), ("MTX", "1.2"), ("MEM", "1.0"))
    }
    assert sel.excluded == () and sel.status == "evidence"
    assert [i.retrieved.chunk.document_id for i in sel.items] == ["MEM", "MTX", "POL"]  # by rank
    assert {i.retrieved.chunk.source_status for i in sel.items} >= {"Active advisory"}


def test_unverified_content_is_low_trust_and_cannot_be_authoritative() -> None:
    kb = chunk(1, "KB", "0.9", state="unverified", status="Unverified")
    pol = chunk(2, "POL", "3.0")
    sel = select_evidence([retrieved(kb, 1), retrieved(pol, 2)], mode="current", as_of=AS_OF)
    assert roles(sel) == {("KB", "0.9"): "low_trust", ("POL", "3.0"): "authoritative"}
    assert [i.role for i in sel.items] == [
        "authoritative",
        "low_trust",
    ]  # even though it ranked first
    alone = select_evidence([retrieved(kb, 1)], mode="current", as_of=AS_OF)
    assert alone.status == "low_trust_only" and not alone.by_role("authoritative")


def test_not_yet_effective_and_unavailable_states_are_excluded_for_current_questions() -> None:
    future = chunk(1, "POL", "4.0", effective=date(2027, 1, 1))
    pending = chunk(2, "P", "1.0", state="pending")
    suspended = chunk(3, "S", "1.0", state="suspended")
    sel = select_evidence(
        [retrieved(future, 1), retrieved(pending, 2), retrieved(suspended, 3)],
        mode="current",
        as_of=AS_OF,
    )
    assert sel.items == () and sel.status == "no_evidence"
    assert {e.reason for e in sel.excluded} == {"not_yet_effective", "unavailable_status"}
    # defence in depth: they stay excluded in historical mode too, except effective-date gating
    hist = select_evidence(
        [retrieved(pending, 1), retrieved(suspended, 2)], mode="historical", as_of=AS_OF
    )
    assert hist.items == ()


def test_empty_input_means_no_evidence() -> None:
    sel = select_evidence([], mode="current", as_of=AS_OF)
    assert sel.status == "no_evidence" and sel.items == () and sel.excluded == ()


def test_items_are_ordered_by_role_then_retrieval_rank() -> None:
    a = chunk(1, "A", "1.0")
    b = chunk(2, "B", "1.0")
    kb = chunk(3, "K", "1.0", state="unverified")
    old = chunk(4, "A", "0.5", state="retired")
    sel = select_evidence(
        [retrieved(kb, 1), retrieved(old, 2), retrieved(b, 3), retrieved(a, 4)],
        mode="historical",
        as_of=AS_OF,
    )
    assert [(i.retrieved.chunk.document_id, i.role) for i in sel.items] == [
        ("B", "authoritative"),
        ("A", "authoritative"),
        ("A", "historical"),
        ("K", "low_trust"),
    ]


# --- intent ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "What is our process for approving a new enterprise vendor?",
        "How much does a vendor over USD 300,000 need to be approved?",
        "Who signs off a low-risk renewal below 100,000?",
        "What is the NexaServe first response time?",
        "How many days of annual leave notice do I need to give?",
        "What are the current approval thresholds?",
        "Does the vendor policy require a security review in 2026?",
    ],
)
def test_ordinary_questions_are_current(query: str) -> None:
    assert classify_intent(query, as_of=AS_OF).mode == "current"


@pytest.mark.parametrize(
    ("query", "reason"),
    [
        ("What was the retired vendor approval policy?", "retired_term"),
        ("Show me the previous version of the vendor policy", "previous_version"),
        ("What did the old threshold used to be?", "previous_version"),
        ("Give me the history of the approval thresholds", "history_term"),
        ("What did version 2.1 say about Finance approval?", "explicit_version"),
        ("what does v2.1 require", "explicit_version"),
        ("How did vendor approval work in 2024?", "past_date"),
        ("What was the situation back then?", None),
    ],
)
def test_explicit_historical_markers_switch_to_historical(query: str, reason: str | None) -> None:
    intent = classify_intent(query, as_of=AS_OF)
    if reason is None:  # an indirect phrasing: documented limitation, stays on the safe side
        assert intent.mode == "current"
    else:
        assert intent.mode == "historical" and reason in intent.reasons


def test_intent_year_check_uses_the_reference_date() -> None:
    assert classify_intent("policy in 2026", as_of=AS_OF).mode == "current"
    assert classify_intent("policy in 2026", as_of=date(2028, 1, 1)).mode == "historical"
