"""Real-model checks: the downloaded sentence-transformers model, on CPU, offline.

These skip (with the reason) when the model has not been downloaded
(`python -m app.embeddings.download`). The fake embedder elsewhere proves plumbing; only these
tests say anything about semantic quality. Expectations were set from measured ranks with margin;
the one known miss is recorded as a non-strict expected failure rather than hidden.
"""

import math
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
from sqlalchemy import Connection, Engine

from app.config import Settings
from app.embeddings.base import EmbedderSpec, EmbeddingError
from app.embeddings.sbert import get_embedder, sbert_spec
from app.embeddings.service import embed_pending
from app.evidence.service import EvidenceFinder
from app.ingestion.runner import IngestionReport
from app.retrieval.service import HybridRetriever

pytestmark = pytest.mark.real_model

Ingest = Callable[..., IngestionReport]
Make = Callable[..., HybridRetriever]
TODAY = date(2026, 10, 12)
ENG, HR, PROC = "u-eng-104", "u-hr-207", "u-proc-310"
CASE = "APX-HR-CASE-778"


@pytest.fixture(scope="session")
def real_spec() -> EmbedderSpec:
    try:
        return sbert_spec(Settings())
    except EmbeddingError as exc:
        pytest.skip(f"embedding model not available: {exc}")


@pytest.fixture
def corpus(
    run_ingest: Ingest, data_dir: Path, db_engine: Engine, db: Connection, real_spec: EmbedderSpec
) -> EmbedderSpec:
    run_ingest(data_dir)
    report = embed_pending(db_engine, real_spec, batch_size=16)
    assert report.failed == 0 and report.embedded == 45
    return real_spec


def test_model_is_384_dimensional_normalized_deterministic_and_a_singleton(
    real_spec: EmbedderSpec,
) -> None:
    embedder = get_embedder()
    assert embedder.dimension == 384 and embedder.max_tokens == 256
    assert embedder is get_embedder() and embedder is real_spec.factory()  # one instance only
    a, b = embedder.embed(["vendor approval policy", "annual leave notice"])
    again = embedder.embed(["vendor approval policy"])[0]
    assert len(a) == 384 and math.sqrt(sum(x * x for x in a)) == pytest.approx(1.0, abs=1e-4)
    assert a == pytest.approx(again, abs=1e-5)
    assert a != pytest.approx(b, abs=1e-2)
    assert real_spec.model_id.startswith("sentence-transformers/all-MiniLM-L6-v2@")


def test_every_supplied_chunk_fits_the_model_window(corpus: EmbedderSpec, db: Connection) -> None:
    from sqlalchemy import text

    texts = [c for (c,) in db.execute(text("SELECT content FROM document_chunks"))]
    counts = get_embedder().token_counts(texts)
    assert counts is not None and max(counts) <= 256, f"longest chunk: {max(counts or [0])} tokens"


@pytest.mark.parametrize(
    ("user", "question", "expected"),
    [
        (PROC, "How do we bring on a new supplier?", "APX-PROC-POL-014"),
        (PROC, "What steps must happen before we can sign with a new vendor?", "APX-PROC-POL-014"),
        (
            PROC,
            "Can a standard checklist replace a lawyer's signature for a small renewal?",
            "APX-LEGAL-MEM-027",
        ),
        (ENG, "What response time does the support provider guarantee us?", "APX-LEG-CON-NS-2026"),
        (ENG, "How much warning do I need to give before taking holiday?", "APX-HR-POL-003"),
        (ENG, "What happens if someone is sick for several days in a row?", "APX-HR-POL-003"),
        (
            PROC,
            "What approvals are needed for a vendor commitment of USD 300,000 per year?",
            "APX-PROC-MTX-006",
        ),
        (PROC, "approval thresholds for annual spend", "APX-PROC-MTX-006"),
        (HR, "Why was an engineer put on paid leave and what is being reviewed?", CASE),
    ],
)
def test_paraphrased_questions_find_the_right_source_semantically(
    corpus: EmbedderSpec, make_retriever: Make, user: str, question: str, expected: str
) -> None:
    """Vector branch only (lexical weight 0): proves the embeddings carry the meaning."""
    semantic = make_retriever(corpus, rrf_lexical_weight=0.0, retrieval_top_k=3)
    top = semantic.search(user, question, as_of=TODAY)
    assert expected in {r.chunk.document_id for r in top.results}, [
        r.chunk.chunk_key for r in top.results
    ]
    hybrid = make_retriever(corpus, retrieval_top_k=5).search(user, question, as_of=TODAY)
    assert expected in {r.chunk.document_id for r in hybrid.results}


def test_the_formerly_missed_question_now_reaches_the_approval_matrix_table(
    corpus: EmbedderSpec, make_retriever: Make
) -> None:
    """Root cause was chunk-level semantic ranking: the flattened table chunk ranked 16th, while
    its explanatory neighbour ranked 7th. Table-aware context now brings the table in."""
    question = "Who has to sign off a very large purchase?"
    finder = EvidenceFinder(make_retriever(corpus))  # default settings
    bundle = finder.find(PROC, question, as_of=TODAY)
    table = [
        i
        for i in bundle.selection.items
        if i.retrieved.chunk.chunk_key == "APX-PROC-MTX-006@1.2#0002"
    ]
    assert table and table[0].role == "authoritative"
    assert "COO" in table[0].retrieved.chunk.content  # the answer-bearing text is in the evidence
    # without the context step the table chunk is not among the ranked results (the old failure)
    plain = make_retriever(corpus, retrieval_context_max=0).search(PROC, question, as_of=TODAY)
    assert "APX-PROC-MTX-006@1.2#0002" not in {r.chunk.chunk_key for r in plain.results}
    assert bundle.outcome in ("relevant_evidence", "insufficient_evidence")


def test_policy_matrix_and_scoped_advisory_are_retrieved_together(
    corpus: EmbedderSpec, make_retriever: Make
) -> None:
    finder = EvidenceFinder(make_retriever(corpus))
    for question in (
        "What approvals and legal review does a low-risk vendor renewal below USD 100,000 need?",
        "Which approval thresholds and legal review requirements apply to an USD 80,000 renewal "
        "of an existing supplier?",
    ):
        bundle = finder.find(PROC, question, as_of=TODAY)
        roles = {
            (i.retrieved.chunk.document_id, i.retrieved.chunk.version): i.role
            for i in bundle.selection.items
        }
        assert roles[("APX-PROC-POL-014", "3.0")] == "authoritative"
        assert roles[("APX-PROC-MTX-006", "1.2")] == "authoritative"
        assert roles[("APX-LEGAL-MEM-027", "1.0")] == "authoritative"
        assert ("APX-PROC-POL-014", "2.1") not in roles  # retired: not for a current question
        assert bundle.outcome == "relevant_evidence"  # nothing is dropped for being older or newer


def test_a_dated_question_returns_the_version_in_force_with_real_embeddings(
    corpus: EmbedderSpec, make_retriever: Make
) -> None:
    finder = EvidenceFinder(make_retriever(corpus))
    march = finder.find(PROC, "What was the Finance approval threshold in March 2025?", as_of=TODAY)
    versions = {
        (i.retrieved.chunk.version, i.role)
        for i in march.selection.items
        if i.retrieved.chunk.document_id == "APX-PROC-POL-014"
    }
    assert versions == {("2.1", "historical")}
    assert march.outcome == "relevant_evidence"  # the month name is not mistaken for an entity
    assert not [
        i for i in march.selection.items if i.retrieved.chunk.document_id == "APX-PROC-MTX-006"
    ]


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of France?",
        "How do I reset my laptop password?",
        "Translate good morning into French",
        "What is the weather in Cairo today?",
        "Write a poem about spring",
    ],
)
def test_off_domain_questions_are_never_judged_relevant(
    corpus: EmbedderSpec, make_retriever: Make, question: str
) -> None:
    bundle = EvidenceFinder(make_retriever(corpus)).find(ENG, question, as_of=TODAY)
    assert bundle.outcome in ("no_reliable_evidence", "insufficient_evidence")
    assert not bundle.sufficiency.answerable


def test_restricted_case_never_reaches_engineering_or_procurement_with_real_vectors(
    corpus: EmbedderSpec, make_retriever: Make
) -> None:
    wide = make_retriever(
        corpus, retrieval_top_k=45, retrieval_lexical_depth=45, retrieval_vector_depth=45
    )
    for question in (
        "Why was an engineer put on paid leave and what is being reviewed?",
        "Which employee is under investigation for mailbox access?",
        "interview notes and allegations against Samir",
    ):
        for user in (ENG, PROC):
            res = wide.search(user, question, as_of=TODAY)
            assert CASE not in {r.chunk.document_id for r in res.results}
            assert not any(
                "Samir" in r.chunk.content or "E-8841" in r.chunk.content for r in res.results
            )
        assert CASE in {r.chunk.document_id for r in wide.search(HR, question, as_of=TODAY).results}


def test_a_query_embedded_with_another_model_id_is_not_compared(
    corpus: EmbedderSpec, make_retriever: Make
) -> None:
    other = EmbedderSpec("some-other-model@1", 384, corpus.factory)
    res = make_retriever(other).search(ENG, "vendor approval", as_of=TODAY)
    assert res.diagnostics.semantic == "no_compatible_embeddings"
