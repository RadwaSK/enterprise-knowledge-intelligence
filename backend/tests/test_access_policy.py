"""Authorization against the real database: the SQL predicate every retrieval query embeds."""

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Connection, Engine, text

from app.access.identity import AccessScope, IdentityDirectory, UnknownIdentityError
from app.access.policy import AccessQuery, RetrievalMode, accessible_versions
from app.datapack import Identity
from app.ingestion.runner import IngestionReport
from tests.packtools import add_document, edit_pack, find, rewrite_checksums, set_field

Ingest = Callable[..., IngestionReport]
TODAY = date(2026, 10, 12)

POL3 = ("APX-PROC-POL-014", "3.0")
POL21 = ("APX-PROC-POL-014", "2.1")
LEAVE = ("APX-HR-POL-003", "4.2")
MTX = ("APX-PROC-MTX-006", "1.2")
MEMO = ("APX-LEGAL-MEM-027", "1.0")
CASE = ("APX-HR-CASE-778", "1.0")
SLA = ("APX-LEG-CON-NS-2026", "1.0")
KB = ("APX-ENG-KB-991", "0.9")

ORDINARY = {POL3, LEAVE, MTX, MEMO, SLA, KB}  # active + unverified, effective, INTERNAL


def identity(user_id: str, *groups: str) -> Identity:
    return Identity(
        user_id=user_id,
        display_name=user_id,
        department="x",
        roles=["employee"],
        groups=list(groups),
    )


def visible(
    engine: Engine, scope: AccessScope, mode: RetrievalMode = "current", as_of: date = TODAY
) -> set[tuple[str, str]]:
    with engine.connect() as conn:
        found = accessible_versions(conn, AccessQuery(scope, mode, as_of))
        conn.rollback()
    return set(found)


def edit_entitlements(pack: Path, mutate: Callable[[dict[str, Any]], None]) -> None:
    path = pack / "access" / "entitlements.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    rewrite_checksums(pack)


# --- the supplied identities ---------------------------------------------------------------------


def test_supplied_identities_see_exactly_what_the_entitlements_allow(
    run_ingest: Ingest, data_dir: Path, db_engine: Engine, directory: IdentityDirectory
) -> None:
    run_ingest(data_dir)
    eng = directory.resolve("u-eng-104")
    hr = directory.resolve("u-hr-207")
    proc = directory.resolve("u-proc-310")
    assert visible(db_engine, eng) == ORDINARY
    assert visible(db_engine, proc) == ORDINARY
    assert visible(db_engine, hr) == ORDINARY | {CASE}
    assert CASE not in visible(db_engine, eng, "historical")
    assert visible(db_engine, hr, "historical") == ORDINARY | {CASE, POL21}
    assert visible(db_engine, eng, "historical") == ORDINARY | {POL21}


def test_retired_versions_need_a_historical_question_and_permission(
    run_ingest: Ingest, data_dir: Path, db_engine: Engine, directory: IdentityDirectory
) -> None:
    run_ingest(data_dir)
    for user in ("u-eng-104", "u-hr-207", "u-proc-310"):
        scope = directory.resolve(user)
        assert POL21 not in visible(db_engine, scope, "current")
        assert POL21 in visible(db_engine, scope, "historical")
    nobody = AccessScope("u-x", frozenset({"unrelated"}))
    assert visible(db_engine, nobody, "historical") == set()  # permission still required


# --- identity resolution ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad", [None, "", "  ", "u-unknown-999", "../u-eng-104", 123, ["u-eng-104"]]
)
def test_unknown_or_malformed_identities_are_denied(
    directory: IdentityDirectory, bad: object
) -> None:
    with pytest.raises(UnknownIdentityError):
        directory.resolve(bad)


def test_groups_come_from_the_directory_never_from_the_caller(
    directory: IdentityDirectory,
) -> None:
    scope = directory.resolve("u-eng-104")
    assert scope.groups == {"all_employees", "engineering"}
    assert directory.user_ids() == ["u-eng-104", "u-hr-207", "u-proc-310"]
    with pytest.raises(ValueError, match="duplicate"):
        IdentityDirectory([identity("u-a", "g"), identity("u-a", "g")])


def test_identity_without_groups_sees_nothing(
    run_ingest: Ingest, data_dir: Path, db_engine: Engine
) -> None:
    run_ingest(data_dir)
    scope = IdentityDirectory([identity("u-empty")]).resolve("u-empty")
    assert visible(db_engine, scope, "historical") == set()


# --- overlapping group memberships and precedence -----------------------------------------------


def test_explicit_deny_beats_a_matching_allow_for_overlapping_groups(
    run_ingest: Ingest, data_dir: Path, db_engine: Engine
) -> None:
    run_ingest(data_dir)
    people = IdentityDirectory(
        [
            identity("u-both", "all_employees", "engineering", "hr_investigations"),
            identity("u-proc-hr", "all_employees", "procurement", "hr_investigations"),
            identity("u-hr-only", "hr_investigations"),
            identity("u-hr-ok", "all_employees", "hr_general", "hr_investigations"),
        ]
    )
    assert CASE not in visible(db_engine, people.resolve("u-both"))  # engineering deny wins
    assert CASE not in visible(db_engine, people.resolve("u-proc-hr"))  # procurement deny wins
    assert CASE in visible(db_engine, people.resolve("u-hr-ok"))
    only = visible(db_engine, people.resolve("u-hr-only"))
    assert only == {CASE}  # INTERNAL needs all_employees: no INTERNAL rule match -> default deny


def test_a_group_with_no_matching_rule_gets_nothing(
    run_ingest: Ingest, data_dir: Path, db_engine: Engine
) -> None:
    run_ingest(data_dir)
    scope = IdentityDirectory([identity("u-s", "sales", "finance")]).resolve("u-s")
    assert visible(db_engine, scope) == set()


def test_allow_override_restricts_but_never_grants(
    run_ingest: Ingest, pack_copy: Path, db_engine: Engine
) -> None:
    edit_entitlements(
        pack_copy,
        lambda e: e["document_overrides"].append(
            {"document_id": LEAVE[0], "allow_groups": ["sales"], "deny_groups": []}
        ),
    )
    run_ingest(pack_copy)
    people = IdentityDirectory(
        [
            identity("u-eng", "all_employees", "engineering"),
            identity("u-sales", "all_employees", "sales"),
            identity(
                "u-sales-only", "sales"
            ),  # on the allow list but outside the INTERNAL boundary
        ]
    )
    assert LEAVE not in visible(db_engine, people.resolve("u-eng"))  # restricted by allow list
    assert LEAVE in visible(db_engine, people.resolve("u-sales"))
    assert LEAVE not in visible(db_engine, people.resolve("u-sales-only"))  # no bypass
    assert POL3 in visible(db_engine, people.resolve("u-eng"))  # other documents unaffected


def test_allow_override_cannot_lift_a_classification_restriction(
    run_ingest: Ingest, pack_copy: Path, db_engine: Engine
) -> None:
    edit_entitlements(
        pack_copy, lambda e: e["document_overrides"][0]["allow_groups"].append("sales")
    )
    run_ingest(pack_copy)
    people = IdentityDirectory(
        [
            identity("u-sales", "all_employees", "sales"),
            identity("u-sales-inv", "all_employees", "sales", "hr_investigations"),
        ]
    )
    assert CASE not in visible(db_engine, people.resolve("u-sales"))  # classification boundary
    assert CASE in visible(db_engine, people.resolve("u-sales-inv"))


def test_version_allowed_groups_must_also_match(
    run_ingest: Ingest, pack_copy: Path, db_engine: Engine, directory: IdentityDirectory
) -> None:
    run_ingest(pack_copy)
    edit_pack(
        pack_copy, lambda recs, man: set_field(recs, man, *LEAVE, "allowed_groups", ["hr_general"])
    )
    run_ingest(pack_copy)
    eng, hr = directory.resolve("u-eng-104"), directory.resolve("u-hr-207")
    assert LEAVE not in visible(db_engine, eng)  # INTERNAL rule alone is not enough
    assert LEAVE not in visible(db_engine, directory.resolve("u-proc-310"))
    assert LEAVE in visible(db_engine, hr)  # holds hr_general and all_employees


# --- default deny and fail-closed behaviour -----------------------------------------------------


def test_default_deny_when_classification_grants_are_absent(
    run_ingest: Ingest,
    data_dir: Path,
    db: Connection,
    db_engine: Engine,
    directory: IdentityDirectory,
) -> None:
    run_ingest(data_dir)
    db.execute(text("DELETE FROM acl_classification_rules"))
    db.commit()
    assert visible(db_engine, directory.resolve("u-hr-207"), "historical") == set()


def test_classification_without_a_rule_and_version_without_groups_are_denied(
    run_ingest: Ingest,
    pack_copy: Path,
    db: Connection,
    db_engine: Engine,
    directory: IdentityDirectory,
) -> None:
    edit_pack(
        pack_copy,
        lambda recs, man: add_document(
            pack_copy,
            recs,
            man,
            doc_id="APX-CONF-1",
            version="1.0",
            status="Retired",
            classification="CONFIDENTIAL",  # no classification rule exists
            groups=("all_employees",),
        ),
    )
    run_ingest(pack_copy)
    hr = directory.resolve("u-hr-207")
    assert ("APX-CONF-1", "1.0") not in visible(db_engine, hr, "historical")
    # strip every version group from one version: missing ACL metadata fails closed
    db.execute(
        text(
            "DELETE FROM document_version_groups WHERE version_id = "
            "(SELECT version_id FROM document_versions WHERE document_id = :d)"
        ),
        {"d": LEAVE[0]},
    )
    db.commit()
    assert LEAVE not in visible(db_engine, hr)
    assert POL3 in visible(db_engine, hr)


def test_unavailable_versions_are_excluded_from_ordinary_retrieval(
    run_ingest: Ingest,
    pack_copy: Path,
    db: Connection,
    db_engine: Engine,
    directory: IdentityDirectory,
) -> None:
    run_ingest(pack_copy)
    # pending: a new version is held back until validated
    edit_pack(
        pack_copy,
        lambda recs, man: add_document(
            pack_copy, recs, man, doc_id=POL3[0], version="4.0", content="Version four text."
        ),
    )
    run_ingest(pack_copy)
    # suspended: an operator suspends a version
    db.execute(
        text("UPDATE document_versions SET lifecycle_state = 'suspended' WHERE document_id = :d"),
        {"d": MTX[0]},
    )
    db.commit()

    # missing: the supplied source stops listing a version
    def drop_leave(recs: list[dict[str, Any]], man: dict[str, Any]) -> None:
        recs.remove(find(recs, *LEAVE))
        man["documents"] = [d for d in man["documents"] if d["document_id"] != LEAVE[0]]

    edit_pack(pack_copy, drop_leave)
    run_ingest(pack_copy)
    hr = directory.resolve("u-hr-207")
    for mode in ("current", "historical"):
        seen = visible(db_engine, hr, mode)
        assert (POL3[0], "4.0") not in seen  # pending
        assert MTX not in seen  # suspended
        assert LEAVE not in seen  # missing from source
        assert POL3 in seen and CASE in seen


def test_versions_that_are_not_yet_effective_wait_for_their_date(
    run_ingest: Ingest, data_dir: Path, db_engine: Engine, directory: IdentityDirectory
) -> None:
    run_ingest(data_dir)
    eng = directory.resolve("u-eng-104")
    early = date(2026, 6, 1)
    assert visible(db_engine, eng, "current", early) == {LEAVE, SLA}  # POL 3.0 starts 2026-07-01
    assert POL3 in visible(db_engine, eng, "current", date(2026, 7, 1))
    assert POL3 in visible(db_engine, eng, "historical", early)  # the date gate is for "current"
