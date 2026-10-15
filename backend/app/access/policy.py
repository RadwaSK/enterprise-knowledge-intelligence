"""Authorization as a SQL predicate, applied inside every retrieval query.

`ACCESS_PREDICATE` is spliced into the WHERE clause of the lexical and the vector query (and of
`accessible_versions`), so candidates are selected, ranked and limited only among versions the
caller may read. Nothing is retrieved and filtered afterwards.

Precedence (documented in the README and covered by tests):

1. Default deny: nothing is readable unless every positive allow condition below holds. This
   is an invariant of this service, not a configurable database policy.
2. An explicit document-level deny for any of the caller's groups always wins.
3. A classification rule for the version's classification must allow one of the caller's groups
   (the maximum access boundary; a classification without a rule is denied).
4. The version's own `allowed_groups` must also contain one of the caller's groups (a version
   with no groups is denied).
5. Document overrides can only restrict: if a document has an allow list, the caller must be on
   it in addition to rules 3 and 4. An allow override can never grant access by itself.
6. The version must be present in the source, indexed, and in an eligible lifecycle state
   (ordinary retrieval: active or unverified, and already effective; suspended, pending and
   missing versions are never retrievable).
7. Historical mode additionally admits retired versions (still subject to rules 1-5). A
   historical question that names a date is *date scoped*: only versions already
   effective on that date are candidates (the version in force is then chosen by the
   authority step), instead of returning arbitrary retired versions.
"""

from dataclasses import dataclass
from datetime import date
from typing import Literal

from sqlalchemy import Connection, text

from app.access.identity import AccessScope

RetrievalMode = Literal["current", "historical"]

CURRENT_STATES = ("active", "unverified")
HISTORICAL_STATES = ("active", "unverified", "retired")

# Alias contract: `v` is document_versions.
# Bind parameters: groups, states, date_gate, as_of.
ACCESS_PREDICATE = """
    v.source_presence = 'present'
    AND v.ingestion_status = 'indexed'
    AND v.lifecycle_state = ANY(CAST(:states AS text[]))
    AND (NOT CAST(:date_gate AS boolean) OR v.effective_date <= CAST(:as_of AS date))
    AND NOT EXISTS (
        SELECT 1 FROM acl_document_overrides o
        WHERE o.document_id = v.document_id AND o.effect = 'deny'
          AND o.group_name = ANY(CAST(:groups AS text[])))
    AND EXISTS (
        SELECT 1 FROM acl_classification_rules r
        WHERE r.classification = v.classification
          AND r.group_name = ANY(CAST(:groups AS text[])))
    AND EXISTS (
        SELECT 1 FROM document_version_groups g
        WHERE g.version_id = v.version_id
          AND g.group_name = ANY(CAST(:groups AS text[])))
    AND (
        NOT EXISTS (
            SELECT 1 FROM acl_document_overrides o
            WHERE o.document_id = v.document_id AND o.effect = 'allow')
        OR EXISTS (
            SELECT 1 FROM acl_document_overrides o
            WHERE o.document_id = v.document_id AND o.effect = 'allow'
              AND o.group_name = ANY(CAST(:groups AS text[]))))
"""


@dataclass(frozen=True)
class AccessQuery:
    """Bind parameters for ACCESS_PREDICATE, derived only from a resolved scope."""

    scope: AccessScope
    mode: RetrievalMode
    as_of: date
    date_scoped: bool = False  # historical question that names a date

    def params(self) -> dict[str, object]:
        historical = self.mode == "historical"
        return {
            "groups": sorted(self.scope.groups),
            "states": list(HISTORICAL_STATES if historical else CURRENT_STATES),
            "date_gate": (not historical) or self.date_scoped,
            "as_of": self.as_of.isoformat(),
        }


# ACCESS_PREDICATE is a module constant (no user input is ever formatted into SQL).
_ACCESSIBLE_SQL = (
    "SELECT v.document_id, v.version FROM document_versions v "  # noqa: S608
    f"WHERE {ACCESS_PREDICATE} ORDER BY v.document_id, v.version"
)


def accessible_versions(conn: Connection, access: AccessQuery) -> list[tuple[str, str]]:
    """(document_id, version) pairs the caller may read; the same predicate retrieval uses."""
    if not access.scope.groups:
        return []
    rows = conn.execute(text(_ACCESSIBLE_SQL), access.params())
    return [(r[0], r[1]) for r in rows]
