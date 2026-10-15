"""Reciprocal Rank Fusion of the lexical and vector branches (pure; no database).

score(chunk) = w_lexical / (k + lexical_rank) + w_vector / (k + vector_rank), summing only the
branches that returned the chunk. Candidates are deduplicated by chunk id; ties break on the
better single-branch rank and then on the chunk key, so the order is deterministic. The branch
ranks and raw scores are kept on every result for traceability.
"""

from collections.abc import Sequence

from app.retrieval.models import BranchHit, RetrievedChunk


def fuse(
    lexical: Sequence[BranchHit],
    vector: Sequence[BranchHit],
    *,
    k: int = 60,
    lexical_weight: float = 1.0,
    vector_weight: float = 1.0,
    top_k: int = 8,
) -> list[RetrievedChunk]:
    if k < 1 or top_k < 1 or lexical_weight < 0 or vector_weight < 0:
        raise ValueError("invalid fusion parameters")
    lex = {h.chunk.chunk_id: h for h in lexical}
    vec = {h.chunk.chunk_id: h for h in vector}
    scored: list[tuple[float, int, str, RetrievedChunk]] = []
    for chunk_id in lex.keys() | vec.keys():
        lh, vh = lex.get(chunk_id), vec.get(chunk_id)
        chunk = (lh or vh).chunk  # type: ignore[union-attr]
        score = (lexical_weight / (k + lh.rank) if lh else 0.0) + (
            vector_weight / (k + vh.rank) if vh else 0.0
        )
        best_rank = min(h.rank for h in (lh, vh) if h)
        scored.append(
            (
                score,
                best_rank,
                chunk.chunk_key,
                RetrievedChunk(
                    chunk=chunk,
                    rank=0,
                    rrf_score=score,
                    lexical_rank=lh.rank if lh else None,
                    lexical_score=lh.score if lh else None,
                    vector_rank=vh.rank if vh else None,
                    vector_similarity=vh.score if vh else None,
                ),
            )
        )
    scored.sort(key=lambda s: (-s[0], s[1], s[2]))
    return [
        RetrievedChunk(
            r.chunk,
            position,
            r.rrf_score,
            r.lexical_rank,
            r.lexical_score,
            r.vector_rank,
            r.vector_similarity,
        )
        for position, (_s, _b, _k, r) in enumerate(scored[:top_k], start=1)
    ]
