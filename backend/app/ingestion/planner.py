"""Pure change-detection logic: compares the supplied pack with stored state. No database access.

Rules (documented in README):
* new (document_id, version): inserted. Lifecycle comes from the supplied status only in 'seed'
  mode; in 'incremental' mode a status that maps to 'active' is held at 'pending' until an
  operator validates it (no automatic activation).
* same key, same content hash, same metadata: unchanged.
* same key, same content hash, different metadata: metadata-only change. Changes are applied,
  except a status change that would make a non-active version 'active', which is blocked.
* same key, different normalized-text hash or original-file hash: rejected as a conflict
  (versions are immutable); a real update must arrive under a new version label.
* same key, unchanged bytes, but ingestion_status is not 'indexed': retried (chunks rebuilt).
* stored key absent from the source: flagged 'missing', never deleted.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from app.datapack import Entitlements
from app.ingestion.models import (
    METADATA_FIELDS,
    AclPlan,
    ContentConflict,
    ExistingVersion,
    Key,
    MetadataUpdate,
    NewVersion,
    SourceVersion,
    VersionPlan,
)
from app.lifecycle import normalize_status

SEED = "seed"
INCREMENTAL = "incremental"


def plan_versions(
    source: Sequence[SourceVersion],
    existing: Mapping[Key, ExistingVersion],
    mode: str,
) -> VersionPlan:
    plan = VersionPlan(mode=mode)
    source_keys: set[Key] = set()
    for src in sorted(source, key=lambda s: s.key):
        source_keys.add(src.key)
        stored = existing.get(src.key)
        if stored is None:
            plan.new.append(_plan_new(src, mode))
        elif stored.content_sha256 != src.content_sha256:
            plan.conflicts.append(
                ContentConflict(src.key, "normalized", stored.content_sha256, src.content_sha256)
            )
        elif stored.original_sha256 != src.original_sha256:
            plan.conflicts.append(
                ContentConflict(src.key, "original", stored.original_sha256, src.original_sha256)
            )
        else:
            _plan_existing(src, stored, plan)
    for key in sorted(existing.keys() - source_keys):
        if existing[key].source_presence == "present":
            plan.missing.append(existing[key])
    return plan


def _plan_new(src: SourceVersion, mode: str) -> NewVersion:
    state, mapped = normalize_status(src.metadata["source_status"])
    blocked = state == "active" and mode != SEED
    return NewVersion(src, "pending" if blocked else state, blocked, mapped)


def _plan_existing(src: SourceVersion, stored: ExistingVersion, plan: VersionPlan) -> None:
    changed = False
    if stored.source_presence == "missing":
        plan.restored.append(stored)
        changed = True
    if stored.ingestion_status != "indexed":
        plan.retry.append(stored)
        changed = True
    update = _plan_metadata(src, stored)
    if update is not None:
        plan.metadata_updates.append(update)
        changed = True
    if not changed:
        plan.unchanged.append(src.key)


def _plan_metadata(src: SourceVersion, stored: ExistingVersion) -> MetadataUpdate | None:
    diffs = {
        name: (stored.metadata[name], src.metadata[name])
        for name in METADATA_FIELDS
        if stored.metadata[name] != src.metadata[name]
    }
    if not diffs:
        return None
    applied = dict(diffs)
    blocked: dict[str, tuple[Any, Any]] = {}
    lifecycle = stored.lifecycle_state
    mapped = True
    if "source_status" in diffs:
        new_state, mapped = normalize_status(src.metadata["source_status"])
        if new_state == "active" and stored.lifecycle_state != "active":
            blocked["source_status"] = applied.pop("source_status")
        else:
            lifecycle = new_state
    new_metadata = {**stored.metadata, **{name: new for name, (_, new) in applied.items()}}
    return MetadataUpdate(stored, applied, blocked, new_metadata, lifecycle, mapped)


def plan_acl(
    entitlements: Entitlements,
    stored_rules: set[tuple[str, str, str]],
    stored_overrides: set[tuple[str, str, str]],
) -> AclPlan:
    """Diff supplied entitlements against stored ACL rows; changes are applied (and audited)."""
    if entitlements.default_rule != "deny":
        raise ValueError("only default-deny entitlements are supported")
    wanted_rules = {
        (rule.rule_id, rule.classification, group)
        for rule in entitlements.rules
        for group in rule.allow_groups
    }
    wanted_overrides = {
        (override.document_id, group, effect)
        for override in entitlements.document_overrides
        for effect, groups in (("allow", override.allow_groups), ("deny", override.deny_groups))
        for group in groups
    }
    return AclPlan(
        rules_add=frozenset(wanted_rules - stored_rules),
        rules_remove=frozenset(stored_rules - wanted_rules),
        overrides_add=frozenset(wanted_overrides - stored_overrides),
        overrides_remove=frozenset(stored_overrides - wanted_overrides),
    )
