"""Retrieval-configuration sweep: how do the fusion/depth/context settings affect recall?

Computed over the dataset's retrieval cases, on the scratch database, with the real embedder.
Informational only (not pass/fail): it is how the provisional RRF defaults are evaluated.
"""

from dataclasses import dataclass
from typing import Any

from app.evaluation.cases import Case
from app.evaluation.checks import matches
from app.evaluation.env import EVAL_AS_OF, EvalEnv

CONFIGS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("default (k=60, 1:1, depth 20/20, top 8, context 4)", {}),
    ("no table context", {"retrieval_context_max": 0}),
    ("lexical only", {"__lexical_only__": True}),
    ("vector only (lexical weight 0)", {"rrf_lexical_weight": 0.0}),
    ("weights lexical 2 : vector 1", {"rrf_lexical_weight": 2.0}),
    ("weights lexical 1 : vector 2", {"rrf_vector_weight": 2.0}),
    ("rrf_k = 10", {"rrf_k": 10}),
    ("rrf_k = 30", {"rrf_k": 30}),
    ("rrf_k = 100", {"rrf_k": 100}),
    ("top_k = 5", {"retrieval_top_k": 5}),
    ("top_k = 12", {"retrieval_top_k": 12}),
    ("depth 10/10", {"retrieval_lexical_depth": 10, "retrieval_vector_depth": 10}),
    ("depth 40/40", {"retrieval_lexical_depth": 40, "retrieval_vector_depth": 40}),
)


@dataclass(frozen=True)
class SweepRow:
    name: str
    cases_with_includes: int
    all_includes_found: int
    heldout_found: str  # "found/total" among held-out cases that name evidence
    chunk_found: str  # "found/total" among individual answer-bearing chunks
    mrr_ranked: float  # reciprocal rank of the first matching *ranked* chunk (context excluded)
    false_relevant: int  # irrelevant questions wrongly judged relevant
    missed_relevant: int  # questions that need `relevant_evidence` but did not get it


def _needs_relevant(case: Case) -> bool:
    expect = case.expect
    return bool(expect and expect.outcome == ["relevant_evidence"])


def sweep(env: EvalEnv, cases: list[Case]) -> list[SweepRow]:
    retrieval = [c for c in cases if c.type == "retrieval" and c.user and c.question and c.expect]
    rows: list[SweepRow] = []
    for name, overrides in CONFIGS:
        lexical_only = overrides.pop("__lexical_only__", False)
        finder = env.lexical_only_finder(**overrides) if lexical_only else env.finder(**overrides)
        with_inc = all_found = 0
        held_total = held_found = 0
        chunk_total = chunk_found = 0
        rr_sum = 0.0
        false_rel = missed = 0
        for case in retrieval:
            expect = case.expect
            if expect is None or case.user is None or case.question is None:
                continue
            bundle = finder.find(case.user, case.question, mode=case.mode, as_of=EVAL_AS_OF)
            if case.family == "irrelevant" and bundle.outcome == "relevant_evidence":
                false_rel += 1
            if _needs_relevant(case) and bundle.outcome != "relevant_evidence":
                missed += 1
            if not expect.include:
                continue
            with_inc += 1
            ok = all(any(matches(i, ref) for i in bundle.selection.items) for ref in expect.include)
            all_found += ok
            if case.split == "heldout":
                held_total += 1
                held_found += ok
            for ref in expect.include:
                if ref.chunk is not None:
                    chunk_total += 1
                    chunk_found += any(matches(i, ref) for i in bundle.selection.items)
            rank = next(
                (
                    r.rank
                    for r in bundle.retrieval.results
                    if any(
                        ref.doc == r.chunk.document_id
                        and (ref.version is None or ref.version == r.chunk.version)
                        and (
                            ref.chunk is None
                            or int(r.chunk.chunk_key.rsplit("#", 1)[1]) == ref.chunk
                        )
                        for ref in expect.include
                    )
                ),
                None,
            )
            rr_sum += 1 / rank if rank else 0.0
        rows.append(
            SweepRow(
                name=name,
                cases_with_includes=with_inc,
                all_includes_found=all_found,
                heldout_found=f"{held_found}/{held_total}",
                chunk_found=f"{chunk_found}/{chunk_total}",
                mrr_ranked=rr_sum / with_inc if with_inc else 0.0,
                false_relevant=false_rel,
                missed_relevant=missed,
            )
        )
    return rows
