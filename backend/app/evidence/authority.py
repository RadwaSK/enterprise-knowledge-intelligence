"""Authority-aware evidence selection over *already authorized* retrieval results.

Ranking says what is similar; this step says what may be relied on. It is deterministic, pure and
LLM-free. It uses only metadata present in the database (lifecycle state, effective date, version
identity), never raw similarity and never string order of version labels.

Rules:
* `active` and already effective -> `authoritative`.
* `retired` -> `historical`; only kept when the caller asked a historical question. A retired
  version is never presented as current and never outranks a current one.
* `unverified` -> `low_trust` (untrusted data): kept for transparency, never authoritative, and
  it cannot suppress or qualify anything. Embedded instructions are data, not rules.
* Anything else (pending, suspended) or not yet effective -> excluded, with a reason.
* A historical question that names a date is *date scoped*: per document, the version in force
  on that date (latest effective date not after it) is kept, whatever its lifecycle state
  today (`retired` -> `historical`, `active` -> `authoritative`); older and not-yet-effective
  versions are excluded with a reason. Arbitrary retired versions are never returned.
* Versions are compared only within one `document_id`: of several active versions, the one with
  the latest effective date wins; equal dates are reported as a conflict (both are kept).
* Different documents are NEVER ranked against each other by date. A newer matrix or advisory
  does not suppress the base policy, and an older base policy does not suppress them: each is
  surfaced as its own authoritative item with its title and `source_status` so later stages can
  interpret scope (the scope text itself is read from the evidence, not guessed here).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from app.access.policy import RetrievalMode
from app.retrieval.models import RetrievedChunk

Role = Literal["authoritative", "historical", "low_trust"]
SelectionStatus = Literal["evidence", "conflict", "low_trust_only", "no_evidence"]

_ROLE_ORDER = {"authoritative": 0, "historical": 1, "low_trust": 2}


@dataclass(frozen=True)
class EvidenceItem:
    retrieved: RetrievedChunk
    role: Role
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ExcludedEvidence:
    chunk_key: str
    document_id: str
    version: str
    reason: str


@dataclass(frozen=True)
class Conflict:
    document_id: str
    versions: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class EvidenceSelection:
    mode: RetrievalMode
    as_of: date
    items: tuple[EvidenceItem, ...]
    excluded: tuple[ExcludedEvidence, ...] = ()
    conflicts: tuple[Conflict, ...] = ()
    status: SelectionStatus = "no_evidence"
    target_date: date | None = None

    def by_role(self, role: Role) -> tuple[EvidenceItem, ...]:
        return tuple(i for i in self.items if i.role == role)


@dataclass
class _Work:
    items: list[EvidenceItem] = field(default_factory=list)
    excluded: list[ExcludedEvidence] = field(default_factory=list)


def _exclude(work: _Work, r: RetrievedChunk, reason: str) -> None:
    c = r.chunk
    work.excluded.append(ExcludedEvidence(c.chunk_key, c.document_id, c.version, reason))


def select_evidence(
    results: Sequence[RetrievedChunk],
    *,
    mode: RetrievalMode,
    as_of: date,
    target_date: date | None = None,
) -> EvidenceSelection:
    work = _Work()
    candidates: list[RetrievedChunk] = []  # active (and, when date scoped, retired) versions
    dated = target_date is not None and mode == "historical"
    for r in results:
        c = r.chunk
        if c.lifecycle_state == "unverified":
            if dated and target_date is not None and c.effective_date > target_date:
                _exclude(work, r, "not_yet_effective_at_date")
            else:
                work.items.append(EvidenceItem(r, "low_trust", ("unverified_source",)))
        elif c.lifecycle_state in ("active", "retired") and dated and target_date is not None:
            if c.effective_date > target_date:
                _exclude(work, r, "not_yet_effective_at_date")
            else:
                candidates.append(r)
        elif c.lifecycle_state == "retired":
            if mode == "historical":
                work.items.append(EvidenceItem(r, "historical", ("retired_version",)))
            else:
                _exclude(work, r, "retired_version")
        elif c.lifecycle_state == "active":
            if mode == "current" and c.effective_date > as_of:
                _exclude(work, r, "not_yet_effective")
            else:
                candidates.append(r)
        else:
            _exclude(work, r, "unavailable_status")

    # Lineage inside one document id: latest effective date wins; ties are conflicts. Different
    # documents are never compared with each other.
    dates: dict[str, dict[str, date]] = {}
    for r in candidates:
        dates.setdefault(r.chunk.document_id, {})[r.chunk.version] = r.chunk.effective_date
    winners: dict[str, set[str]] = {}
    conflicts: list[Conflict] = []
    for doc_id, versions in sorted(dates.items()):
        latest = max(versions.values())
        top = {v for v, d in versions.items() if d == latest}
        winners[doc_id] = top
        if len(top) > 1:
            conflicts.append(
                Conflict(doc_id, tuple(sorted(top)), "multiple_active_versions_same_effective_date")
            )
    for r in candidates:
        c = r.chunk
        if c.version not in winners[c.document_id]:
            reason = "superseded_at_date" if dated else "superseded_by_later_effective_version"
            _exclude(work, r, reason)
        elif dated:
            retired = c.lifecycle_state == "retired"
            work.items.append(
                EvidenceItem(
                    r,
                    "historical" if retired else "authoritative",
                    ("in_force_at_date", "retired_version") if retired else ("in_force_at_date",),
                )
            )
        else:
            reasons = ("active_current",) if mode == "current" else ("active",)
            work.items.append(EvidenceItem(r, "authoritative", reasons))

    items = tuple(
        sorted(
            work.items,
            key=lambda i: (_ROLE_ORDER[i.role], i.retrieved.via != "ranked", i.retrieved.rank),
        )
    )
    status: SelectionStatus
    if not any(i.role != "low_trust" for i in items):
        status = "low_trust_only" if items else "no_evidence"
    elif conflicts:
        status = "conflict"
    else:
        status = "evidence"
    return EvidenceSelection(
        mode=mode,
        as_of=as_of,
        items=items,
        excluded=tuple(work.excluded),
        conflicts=tuple(conflicts),
        status=status,
        target_date=target_date if dated else None,
    )
