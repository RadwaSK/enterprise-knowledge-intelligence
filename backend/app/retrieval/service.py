"""Authorized hybrid retrieval: identity -> access-scoped lexical + vector search -> RRF.

The public entry point takes a *user id*, not groups: the identity is resolved server-side from
the identity directory and an unknown id is denied. Both branches run under the same access
scope inside SQL. The returned diagnostics and the log line contain only counts over the
caller's own authorized candidates (no ids, titles, text, or anything about hidden content).
"""

import logging
import re
from collections.abc import Callable
from datetime import date

from sqlalchemy import Engine

from app.access.identity import IdentityDirectory
from app.access.policy import AccessQuery, RetrievalMode
from app.config import Settings
from app.embeddings.base import (
    Embedder,
    EmbedderSpec,
    EmbedderUnavailableError,
    EmbeddingError,
    vector_literal,
)
from app.retrieval.fusion import fuse
from app.retrieval.models import (
    BranchHit,
    RetrievalDiagnostics,
    RetrievalResult,
    RetrievedChunk,
    SemanticState,
)
from app.retrieval.queries import (
    accessible_version_count,
    adjacent_tables,
    lexical_hits,
    query_terms,
    term_matches,
    term_statistics,
    usable_terms,
    vector_hits,
)

logger = logging.getLogger("app.retrieval")

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class InvalidQueryError(ValueError):
    """The query is empty, not text, or too long."""


class SemanticUnavailableError(RuntimeError):
    """Semantic retrieval was required but could not run."""


class HybridRetriever:
    def __init__(
        self,
        engine: Engine,
        directory: IdentityDirectory,
        settings: Settings,
        embedder_spec: Callable[[], EmbedderSpec] | EmbedderSpec | None = None,
        *,
        require_semantic: bool = False,
    ) -> None:
        self._engine = engine
        self._directory = directory
        self._settings = settings
        self._spec_source = embedder_spec
        self._require_semantic = require_semantic
        self._spec: EmbedderSpec | None = None
        self._embedder: Embedder | None = None

    def _clean(self, query: object) -> str:
        if not isinstance(query, str):
            raise InvalidQueryError("query must be text")
        cleaned = _CONTROL_RE.sub(" ", query).strip()
        if not cleaned:
            raise InvalidQueryError("query is empty")
        if len(cleaned) > self._settings.retrieval_max_query_chars:
            raise InvalidQueryError("query is too long")
        return cleaned

    def _semantic(self, cleaned: str) -> tuple[str, str] | None:
        """(model id, query vector literal), or None when semantic search cannot run."""
        try:
            if self._spec is None:
                source = self._spec_source
                if source is None:
                    raise EmbedderUnavailableError("no embedder configured")
                self._spec = source() if callable(source) else source
            if self._embedder is None:
                self._embedder = self._spec.factory()
            vector = self._embedder.embed([cleaned])[0]
            if len(vector) != self._settings.embedding_dimension:
                raise EmbeddingError("query vector has the wrong width")
            return self._spec.model_id, vector_literal(vector)
        except EmbeddingError as exc:
            if self._require_semantic:
                raise SemanticUnavailableError(str(exc)) from exc
            return None

    def search(
        self,
        user_id: object,
        query: object,
        *,
        mode: RetrievalMode = "current",
        as_of: date | None = None,
        top_k: int | None = None,
        date_scope: date | None = None,
    ) -> RetrievalResult:
        """Authorized hybrid search.

        `date_scope` (historical questions that name a date) limits candidates to versions already
        effective on that date; the authority step then picks the version in force.
        """
        scope = self._directory.resolve(user_id)  # raises UnknownIdentityError -> deny
        cleaned = self._clean(query)
        if mode not in ("current", "historical"):
            raise InvalidQueryError("unsupported retrieval mode")
        if date_scope is not None and mode != "historical":
            raise InvalidQueryError("a date scope needs a historical question")
        s = self._settings
        access = (
            AccessQuery(scope, mode, date_scope, date_scoped=True)
            if date_scope is not None
            else AccessQuery(scope, mode, as_of or date.today())
        )
        terms = query_terms(cleaned)
        semantic = self._semantic(cleaned)

        with self._engine.connect() as conn:
            lexical = lexical_hits(conn, access, terms, s.retrieval_lexical_depth)
            vector: list[BranchHit] = []
            state: SemanticState = "unavailable"
            model_id: str | None = None
            if semantic is not None:
                model_id, qvec = semantic
                vector = vector_hits(conn, access, qvec, model_id, s.retrieval_vector_depth)
                state = "used" if vector else "no_compatible_embeddings"
            fused = fuse(
                lexical,
                vector,
                k=s.rrf_k,
                lexical_weight=s.rrf_lexical_weight,
                vector_weight=s.rrf_vector_weight,
                top_k=top_k or s.retrieval_top_k,
            )
            ranked_ids = [r.chunk.chunk_id for r in fused]
            adjacent = adjacent_tables(
                conn,
                access,
                ranked_ids,
                s.retrieval_context_max,
                qvec=semantic[1] if semantic else None,
                model_id=model_id,
            )
            usable = usable_terms(conn, terms)
            context_ids = [chunk.chunk_id for _parent, chunk in adjacent]
            matches = term_matches(conn, access, ranked_ids + context_ids, usable)
            accessible = accessible_version_count(conn, access)
            doc_freq, authorized_chunks = term_statistics(conn, access, usable)
            conn.rollback()

        context = tuple(
            RetrievedChunk(
                chunk=chunk,
                rank=0,
                rrf_score=0.0,
                lexical_rank=None,
                lexical_score=None,
                vector_rank=None,
                vector_similarity=None,
                via="adjacent_table",
                parent_chunk_key=parent_key,
            )
            for parent_key, chunk in adjacent
        )
        diagnostics = RetrievalDiagnostics(
            mode=mode,
            lexical_terms=len(terms),
            lexical_candidates=len(lexical),
            vector_candidates=len(vector),
            fused_candidates=len({h.chunk.chunk_id for h in (*lexical, *vector)}),
            returned=len(fused),
            semantic=state,
            embedding_model=model_id,
            context_added=len(context),
            accessible_versions=accessible,
        )
        logger.info(
            "retrieval finished",
            extra={
                "event": "retrieval",
                "mode": mode,
                "lexical_candidates": diagnostics.lexical_candidates,
                "vector_candidates": diagnostics.vector_candidates,
                "returned": diagnostics.returned,
                "semantic": state,
            },
        )
        return RetrievalResult(
            results=tuple(fused),
            diagnostics=diagnostics,
            context=context,
            usable_terms=usable,
            term_matches=tuple(sorted(matches.items())),
            term_df=tuple(sorted(doc_freq.items())),
            authorized_chunks=authorized_chunks,
            date_scope=date_scope,
        )
