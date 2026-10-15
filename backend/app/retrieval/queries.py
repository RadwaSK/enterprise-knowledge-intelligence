"""The two retrieval queries. Each embeds ACCESS_PREDICATE in its WHERE clause, so authorization
is applied before ranking and before LIMIT: restricted rows are never candidates, never take a
rank, and never push an authorized chunk out of the top-N.

Note for the future: if an approximate vector index (HNSW/IVFFlat) is ever added, the filter must
be re-verified, because ANN scans can apply WHERE after the index lookup. There is no ANN index
today (exact scan), which is also what makes the filter-then-rank order hold.
"""

import re
from typing import Any

from sqlalchemy import Connection, text

from app.access.policy import ACCESS_PREDICATE, AccessQuery
from app.retrieval.models import BranchHit, ChunkRecord

_SELECT = """
    c.chunk_id, c.chunk_key, v.document_id, v.version, v.title, v.source_status,
    v.lifecycle_state, v.effective_date, v.classification, c.section_label, c.chunk_type,
    c.char_start, c.char_end, c.content, c.content_sha256, v.source_uri
"""

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._,/-]*[A-Za-z0-9]|[A-Za-z0-9]")
MAX_TERMS = 40
MAX_TERM_CHARS = 64

# OR of the per-term english tsqueries (so identifiers such as APX-PROC-POL-014 and numbers such
# as 250,000 keep matching exactly), re-parsed with the 'simple' config so stems are not stemmed
# twice. Stop-word-only terms produce '' and are dropped; no usable term -> no lexical candidates.
_LEXICAL_SQL = f"""
    WITH q AS (
        SELECT to_tsquery('simple', NULLIF(string_agg(tq, ' | '), '')) AS tsq
        FROM (
            SELECT plainto_tsquery('english', t)::text AS tq
            FROM unnest(CAST(:terms AS text[])) AS t
        ) s
        WHERE tq <> ''
    )
    SELECT {_SELECT}, ts_rank_cd(c.tsv, q.tsq, 1) AS score
    FROM q, document_chunks c JOIN document_versions v ON v.version_id = c.version_id
    WHERE q.tsq IS NOT NULL AND c.tsv @@ q.tsq AND ({ACCESS_PREDICATE})
    ORDER BY score DESC, c.chunk_key
    LIMIT :depth
"""  # noqa: S608 - both interpolated fragments are module constants

# Document frequency of each usable question term over the caller's AUTHORIZED chunks, and the
# number of authorized chunks. Statistics come only from content the caller may read.
_DF_SQL = f"""
    SELECT t.term, (
        SELECT count(*) FROM document_chunks c
        JOIN document_versions v ON v.version_id = c.version_id
        WHERE c.tsv @@ plainto_tsquery('english', t.term) AND ({ACCESS_PREDICATE})
    ) AS df
    FROM unnest(CAST(:terms AS text[])) AS t(term)
"""  # noqa: S608

_CHUNK_COUNT_SQL = f"""
    SELECT count(*) FROM document_chunks c
    JOIN document_versions v ON v.version_id = c.version_id WHERE {ACCESS_PREDICATE}
"""  # noqa: S608

_COUNT_SQL = f"""
    SELECT count(*) FROM document_versions v WHERE {ACCESS_PREDICATE}
"""  # noqa: S608

_VECTOR_SQL = f"""
    SELECT {_SELECT}, (c.embedding <=> CAST(:qvec AS vector)) AS distance
    FROM document_chunks c JOIN document_versions v ON v.version_id = c.version_id
    WHERE c.embedding_status = 'embedded'
      AND c.embedding_model = :model
      AND c.embedded_content_sha256 = c.content_sha256
      AND ({ACCESS_PREDICATE})
    ORDER BY distance, c.chunk_key
    LIMIT :depth
"""  # noqa: S608


_USABLE_TERMS_SQL = """
    SELECT t FROM unnest(CAST(:terms AS text[])) AS t
    WHERE plainto_tsquery('english', t)::text <> ''
"""

# Which usable question terms occur in which (already authorized) chunks; the access predicate is
# applied again so this can never touch a chunk the caller may not read.
_TERM_MATCH_SQL = f"""
    SELECT c.chunk_key, t.term
    FROM document_chunks c
    JOIN document_versions v ON v.version_id = c.version_id
    CROSS JOIN unnest(CAST(:terms AS text[])) AS t(term)
    WHERE c.chunk_id = ANY(CAST(:ids AS bigint[]))
      AND plainto_tsquery('english', t.term)::text <> ''
      AND c.tsv @@ plainto_tsquery('english', t.term)
      AND ({ACCESS_PREDICATE})
    ORDER BY c.chunk_key, t.term
"""  # noqa: S608 - the interpolated fragment is a module constant

# Table-aware context: structured chunks (tables, field lists) directly before/after a retrieved
# prose chunk of the same version, same access predicate. Candidates are later ordered by their
# own similarity to the question (when comparable embeddings exist), then by parent rank.
_ADJACENT_SQL = f"""
    SELECT DISTINCT ON (n.chunk_id) {_SELECT}, p.chunk_key AS parent_key,
           array_position(CAST(:ids AS bigint[]), p.chunk_id) AS parent_pos,
           CASE WHEN n.embedding_status = 'embedded' AND n.embedding_model = :model
                     AND n.embedded_content_sha256 = n.content_sha256
                THEN n.embedding <=> CAST(:qvec AS vector) END AS own_distance
    FROM document_chunks p
    JOIN document_chunks c ON c.version_id = p.version_id
         AND c.ordinal IN (p.ordinal - 1, p.ordinal + 1)
         AND c.chunk_type = 'structured'
    JOIN document_chunks n ON n.chunk_id = c.chunk_id
    JOIN document_versions v ON v.version_id = c.version_id
    WHERE p.chunk_id = ANY(CAST(:ids AS bigint[])) AND p.chunk_type = 'prose'
      AND c.chunk_id <> ALL(CAST(:ids AS bigint[]))
      AND ({ACCESS_PREDICATE})
    ORDER BY n.chunk_id, parent_pos
"""  # noqa: S608


def query_terms(query: str) -> list[str]:
    """Distinct, bounded search terms (original case kept; the database lowercases/stems)."""
    seen: dict[str, None] = {}
    for match in _TOKEN_RE.findall(query):
        term = match[:MAX_TERM_CHARS].rstrip(".,/-")
        if term:
            seen.setdefault(term, None)
    return list(seen)[:MAX_TERMS]


def _record(row: Any) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=row.chunk_id,
        chunk_key=row.chunk_key,
        document_id=row.document_id,
        version=row.version,
        title=row.title,
        source_status=row.source_status,
        lifecycle_state=row.lifecycle_state,
        effective_date=row.effective_date,
        classification=row.classification,
        section_label=row.section_label,
        chunk_type=row.chunk_type,
        char_start=row.char_start,
        char_end=row.char_end,
        content=row.content,
        content_sha256=row.content_sha256.strip(),
        source_uri=row.source_uri,
    )


def usable_terms(conn: Connection, terms: list[str]) -> tuple[str, ...]:
    """Terms that survive the english stop-word list (what lexical search can really use)."""
    if not terms:
        return ()
    rows = conn.execute(text(_USABLE_TERMS_SQL), {"terms": terms}).scalars().all()
    return tuple(rows)


def term_matches(
    conn: Connection, access: AccessQuery, chunk_ids: list[int], terms: tuple[str, ...]
) -> dict[str, tuple[str, ...]]:
    """chunk_key -> usable question terms found in that chunk (authorized chunks only)."""
    if not chunk_ids or not terms or not access.scope.groups:
        return {}
    found: dict[str, list[str]] = {}
    rows = conn.execute(
        text(_TERM_MATCH_SQL), {**access.params(), "ids": chunk_ids, "terms": list(terms)}
    )
    for chunk_key, term in rows:
        found.setdefault(chunk_key, []).append(term)
    return {k: tuple(v) for k, v in found.items()}


def adjacent_tables(
    conn: Connection,
    access: AccessQuery,
    ranked_ids: list[int],
    limit: int,
    *,
    qvec: str | None = None,
    model_id: str | None = None,
) -> list[tuple[str, ChunkRecord]]:
    """(parent chunk key, adjacent structured chunk), at most `limit`.

    Ordered by the context chunk's own cosine distance to the question when it has a comparable
    embedding (so the table that matches the question wins a scarce slot over boilerplate field
    lists), then by the parent's rank.
    """
    if not ranked_ids or limit < 1 or not access.scope.groups:
        return []
    params = {**access.params(), "ids": ranked_ids, "qvec": qvec, "model": model_id}
    rows = conn.execute(text(_ADJACENT_SQL), params).all()
    ordered = sorted(
        rows,
        key=lambda r: (
            r.own_distance is None,
            r.own_distance if r.own_distance is not None else 0.0,
            r.parent_pos,
            r.chunk_id,
        ),
    )
    return [(r.parent_key, _record(r)) for r in ordered[:limit]]


def term_statistics(
    conn: Connection, access: AccessQuery, terms: tuple[str, ...]
) -> tuple[dict[str, int], int]:
    """({term: authorized chunks containing it}, number of authorized chunks)."""
    if not access.scope.groups:
        return {}, 0
    total = int(conn.execute(text(_CHUNK_COUNT_SQL), access.params()).scalar_one())
    if not terms:
        return {}, total
    rows = conn.execute(text(_DF_SQL), {**access.params(), "terms": list(terms)}).all()
    return {r[0]: int(r[1]) for r in rows}, total


def accessible_version_count(conn: Connection, access: AccessQuery) -> int:
    """How many versions this caller may read in this scope (a fact about the caller only)."""
    if not access.scope.groups:
        return 0
    return int(conn.execute(text(_COUNT_SQL), access.params()).scalar_one())


def lexical_hits(
    conn: Connection, access: AccessQuery, terms: list[str], depth: int
) -> list[BranchHit]:
    if not terms or not access.scope.groups:
        return []
    rows = conn.execute(
        text(_LEXICAL_SQL), {**access.params(), "terms": terms, "depth": depth}
    ).all()
    return [BranchHit(_record(r), rank, float(r.score)) for rank, r in enumerate(rows, start=1)]


def vector_hits(
    conn: Connection, access: AccessQuery, qvec: str, model_id: str, depth: int
) -> list[BranchHit]:
    if not access.scope.groups:
        return []
    rows = conn.execute(
        text(_VECTOR_SQL), {**access.params(), "qvec": qvec, "model": model_id, "depth": depth}
    ).all()
    return [
        BranchHit(_record(r), rank, 1.0 - float(r.distance)) for rank, r in enumerate(rows, start=1)
    ]


_BY_KEY_SQL = f"""
    SELECT {_SELECT}
    FROM document_chunks c JOIN document_versions v ON v.version_id = c.version_id
    WHERE c.chunk_key = :key AND ({ACCESS_PREDICATE})
"""  # noqa: S608


def chunk_by_key(conn: Connection, access: AccessQuery, chunk_key: str) -> ChunkRecord | None:
    """One chunk by citation id, only if the caller may read it (same predicate as search).

    An unknown key and a key the caller may not read both return None, so a caller cannot probe
    for the existence of restricted content.
    """
    if not access.scope.groups:
        return None
    row = conn.execute(text(_BY_KEY_SQL), {"key": chunk_key, **access.params()}).first()
    return _record(row) if row else None
