"""Document lifecycle vocabulary.

`source_status` keeps the supplied wording verbatim. `lifecycle_state` is a small normalized
enum used by later authority logic. It is deliberately separate from ingestion status
(pending/indexed/failed) and from authorization (ACL tables).
"""

from typing import Literal, get_args

LifecycleState = Literal["active", "retired", "suspended", "pending", "unverified"]
LIFECYCLE_STATES: tuple[str, ...] = get_args(LifecycleState)

# Supplied status vocabulary -> normalized state. Matching is exact after trim/casefold.
# Only values present in the supplied pack (plus the obvious suspended/pending) are mapped;
# anything else normalizes to "pending" so that an unknown status can never become active.
_STATUS_MAP: dict[str, LifecycleState] = {
    "current": "active",
    "active": "active",
    "active advisory": "active",
    "open": "active",  # APX-HR-CASE-778: an open case record; assumption flagged in README
    "retired": "retired",
    "unverified": "unverified",
    "suspended": "suspended",
    "pending": "pending",
}


def normalize_status(source_status: str) -> tuple[LifecycleState, bool]:
    """Return (lifecycle_state, was_mapped). Unmapped statuses fail closed to 'pending'."""
    state = _STATUS_MAP.get(source_status.strip().casefold())
    return (state, True) if state else ("pending", False)
