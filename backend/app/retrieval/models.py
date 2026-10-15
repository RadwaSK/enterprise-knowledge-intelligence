"""Result types for retrieval. Everything here describes content the caller is authorized to see."""

from dataclasses import dataclass
from datetime import date
from typing import Literal


@dataclass(frozen=True)
class ChunkRecord:
    """One authorized chunk with the metadata later stages need for authority and citations."""

    chunk_id: int
    chunk_key: str
    document_id: str
    version: str
    title: str
    source_status: str
    lifecycle_state: str
    effective_date: date
    classification: str
    section_label: str | None
    chunk_type: str
    char_start: int
    char_end: int
    content: str
    content_sha256: str
    source_uri: str  # internal: never put in a response; previews go through an ACL-checked API


@dataclass(frozen=True)
class Citation:
    """Stable, traceable reference to a chunk (safe to show to a caller who can read it)."""

    citation_id: str  # == chunk_key: "<document_id>@<version>#<ordinal>"
    document_id: str
    version: str
    title: str
    section_label: str | None
    char_start: int
    char_end: int
    content_sha256: str


@dataclass(frozen=True)
class BranchHit:
    """A candidate from one retrieval branch, before fusion."""

    chunk: ChunkRecord
    rank: int  # 1-based within the branch
    score: float  # lexical: ts_rank_cd; vector: cosine similarity (1 - distance)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: ChunkRecord
    rank: int  # final 1-based rank after fusion
    rrf_score: float
    lexical_rank: int | None
    lexical_score: float | None
    vector_rank: int | None
    vector_similarity: float | None
    # "ranked": found by a branch and fused. "adjacent_table": a table/field-list chunk
    # next to a retrieved prose chunk, added as supporting context (rank 0, not scored).
    via: Literal["ranked", "adjacent_table"] = "ranked"
    parent_chunk_key: str | None = None

    @property
    def citation(self) -> Citation:
        c = self.chunk
        return Citation(
            c.chunk_key,
            c.document_id,
            c.version,
            c.title,
            c.section_label,
            c.char_start,
            c.char_end,
            c.content_sha256,
        )

    @property
    def branches(self) -> tuple[str, ...]:
        if self.via != "ranked":
            return (self.via,)
        found = []
        if self.lexical_rank is not None:
            found.append("lexical")
        if self.vector_rank is not None:
            found.append("vector")
        return tuple(found)


SemanticState = Literal["used", "unavailable", "no_compatible_embeddings"]


@dataclass(frozen=True)
class RetrievalDiagnostics:
    """Safe, coarse diagnostics: counts over the caller's own authorized candidates only."""

    mode: str
    lexical_terms: int
    lexical_candidates: int
    vector_candidates: int
    fused_candidates: int
    returned: int
    semantic: SemanticState
    embedding_model: str | None
    context_added: int = 0
    accessible_versions: int = 0  # versions this caller may read in this scope


@dataclass(frozen=True)
class RetrievalResult:
    results: tuple[RetrievedChunk, ...]
    diagnostics: RetrievalDiagnostics
    context: tuple[RetrievedChunk, ...] = ()  # adjacent table chunks (supporting context)
    usable_terms: tuple[str, ...] = ()  # question terms that are not stop words
    term_matches: tuple[tuple[str, tuple[str, ...]], ...] = ()  # (chunk_key, matched terms)
    term_df: tuple[tuple[str, int], ...] = ()  # (term, authorized chunks containing it)
    authorized_chunks: int = 0  # chunks the caller may read in this scope
    date_scope: date | None = None

    def matches(self) -> dict[str, tuple[str, ...]]:
        return dict(self.term_matches)

    def document_frequencies(self) -> dict[str, int]:
        return dict(self.term_df)
