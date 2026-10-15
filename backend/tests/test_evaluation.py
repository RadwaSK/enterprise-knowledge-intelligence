"""The evaluation command: dataset validation, checker semantics, exit codes, and real end-to-end
runs (real model, scratch database). The full run is what gates a release."""

import json
from datetime import date
from pathlib import Path

import pytest

from app.config import Settings
from app.embeddings.base import EmbeddingError
from app.embeddings.sbert import sbert_spec
from app.evaluation.cases import Case, DatasetError, load_cases
from app.evaluation.checks import check_bundle
from app.evaluation.run import DEFAULT_CASES, CaseResult, EvaluationReport, main
from app.evidence.authority import EvidenceItem, EvidenceSelection
from app.evidence.intent import Intent
from app.evidence.service import EvidenceBundle
from app.evidence.sufficiency import Outcome, Sufficiency
from app.retrieval.models import (
    ChunkRecord,
    RetrievalDiagnostics,
    RetrievalResult,
    RetrievedChunk,
)

# --- the dataset ---------------------------------------------------------------------------------


def test_dataset_covers_every_required_family_and_split() -> None:
    cases, digest = load_cases(DEFAULT_CASES)
    assert len(digest) == 64 and len({c.id for c in cases}) == len(cases)
    families = {c.family for c in cases}
    assert families >= {
        "authority",
        "related",
        "numeric",
        "sla",
        "authorization",
        "injection",
        "historical",
        "irrelevant",
        "regression",
    }
    assert {c.split for c in cases} == {"tune", "heldout", "heldout2", "heldout3", "fixed"}
    tags = {tag for c in cases for tag in c.tags}
    assert tags >= {"mandatory", "wording", "identity", "date-scope", "negative", "near-domain"}
    users = {c.user for c in cases if c.user}
    assert {"u-eng-104", "u-hr-207", "u-proc-310"} <= users
    assert any(c.type == "scenario" and c.scenario == "noninterference" for c in cases)
    assert any(c.type == "scenario" and c.scenario == "conflict" for c in cases)
    assert any(c.type == "identity" for c in cases)
    # several wordings of the vendor-approval question, and several amounts for the matrix
    assert sum(1 for c in cases if c.family == "authority") >= 8
    assert sum(1 for c in cases if c.family == "numeric") >= 10
    # off-domain irrelevant questions are critical; near-domain ones are tagged and reported
    for c in cases:
        if c.family == "irrelevant":
            assert ("near-domain" in c.tags) != c.critical, c.id


def _write(tmp_path: Path, *lines: object) -> Path:
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    return path


GOOD = {
    "id": "x-1",
    "type": "retrieval",
    "family": "authority",
    "split": "fixed",
    "user": "u-eng-104",
    "question": "q?",
    "expect": {"outcome": ["relevant_evidence"]},
}


@pytest.mark.parametrize(
    "bad",
    [
        {**GOOD, "unexpected_field": 1},
        {**GOOD, "family": "nonsense"},
        {**GOOD, "expect": {"outcome": ["maybe"]}},
        {**GOOD, "expect": {"outcome": []}},
        {**GOOD, "user": None},
        {**GOOD, "type": "scenario"},
        {**GOOD, "type": "identity"},
    ],
)
def test_malformed_cases_are_rejected(tmp_path: Path, bad: dict[str, object]) -> None:
    with pytest.raises(DatasetError):
        load_cases(_write(tmp_path, bad))


def test_duplicate_ids_empty_and_garbled_files_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="duplicate"):
        load_cases(_write(tmp_path, GOOD, GOOD))
    with pytest.raises(DatasetError):
        load_cases(_write(tmp_path))
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="line 1"):
        load_cases(bad)
    assert load_cases(_write(tmp_path, GOOD))[0][0].id == "x-1"


# --- the checker ---------------------------------------------------------------------------------------


def _chunk(doc: str, version: str, ordinal: int, content: str = "text") -> ChunkRecord:
    return ChunkRecord(
        chunk_id=ordinal,
        chunk_key=f"{doc}@{version}#{ordinal:04d}",
        document_id=doc,
        version=version,
        title="T",
        source_status="Current",
        lifecycle_state="active",
        effective_date=date(2026, 1, 1),
        classification="INTERNAL",
        section_label=None,
        chunk_type="prose",
        char_start=0,
        char_end=4,
        content=content,
        content_sha256="0" * 64,
        source_uri="local://x",
    )


def _bundle(
    outcome: Outcome, *items: tuple[ChunkRecord, str], mode: str = "current"
) -> EvidenceBundle:
    evidence = tuple(
        EvidenceItem(RetrievedChunk(c, n + 1, 0.0, 1, 1.0, None, None), role, ())  # type: ignore[arg-type]
        for n, (c, role) in enumerate(items)
    )
    selection = EvidenceSelection(mode="current", as_of=date(2026, 10, 12), items=evidence)
    diagnostics = RetrievalDiagnostics("current", 1, 1, 0, 1, len(evidence), "unavailable", None)
    return EvidenceBundle(
        question_length=1,
        selection=selection,
        intent=Intent(mode, ()),  # type: ignore[arg-type]
        diagnostics=diagnostics,
        sufficiency=Sufficiency(outcome, (), ()),
        retrieval=RetrievalResult((), diagnostics),
    )


def _case(**expect: object) -> Case:
    return Case.model_validate({**GOOD, "expect": {"outcome": ["relevant_evidence"], **expect}})


def test_checker_reports_missing_forbidden_role_and_text_failures() -> None:
    c = _chunk("POL", "3.0", 3, content="Information Security review cannot be replaced")
    bundle = _bundle("relevant_evidence", (c, "authoritative"))
    case = _case(
        include=[{"doc": "POL", "version": "3.0", "role": "authoritative", "chunk": 3}],
        contains=["cannot  be\nreplaced"],  # whitespace and case are normalized
    )
    assert check_bundle(case, bundle) == []
    failing = _case(
        include=[{"doc": "POL", "chunk": 9}, {"doc": "MTX"}],
        exclude=[{"doc": "POL", "version": "3.0"}],
        forbid_role=[{"doc": "POL", "role": "authoritative"}],
        contains=["not present anywhere"],
        forbid_text=["Security review"],
        intent="historical",
    )
    codes = [f.code for f in check_bundle(failing, bundle)]
    assert codes == [
        "intent",
        "missing_evidence",
        "missing_evidence",
        "forbidden_evidence",
        "forbidden_role",
        "missing_text",
        "forbidden_text",
    ]


def test_failure_details_never_contain_evidence_or_question_text() -> None:
    marker = "TOP-SECRET-PHRASE"
    bundle = _bundle(
        "relevant_evidence", (_chunk("CASE", "1.0", 1, content=marker), "authoritative")
    )
    failures = check_bundle(_case(forbid_text=[marker], exclude=[{"doc": "CASE"}]), bundle)
    assert failures and all(marker not in str(f) for f in failures)


def test_outcome_severity_cautious_misses_are_quality_unsafe_ones_are_critical() -> None:
    cautious = check_bundle(_case(), _bundle("insufficient_evidence"))
    assert [(f.code, f.severity) for f in cautious] == [("outcome", "quality")]
    unsafe = check_bundle(
        Case.model_validate({**GOOD, "expect": {"outcome": ["no_reliable_evidence"]}}),
        _bundle("relevant_evidence"),
    )
    assert [(f.code, f.severity) for f in unsafe] == [("outcome", "critical")]
    mandatory = Case.model_validate(
        {**GOOD, "tags": ["mandatory"], "expect": {"outcome": ["relevant_evidence"]}}
    )
    assert check_bundle(mandatory, _bundle("insufficient_evidence"))[0].severity == "critical"
    conflict = Case.model_validate({**GOOD, "expect": {"outcome": ["conflict"]}})
    assert check_bundle(conflict, _bundle("insufficient_evidence"))[0].severity == "critical"


# --- exit codes --------------------------------------------------------------------------------------------


def _result(**kw: object) -> CaseResult:
    base: dict[str, object] = {
        "id": "c",
        "type": "retrieval",
        "family": "authority",
        "split": "fixed",
        "critical": True,
        "passed": True,
    }
    return CaseResult(**{**base, **kw})  # type: ignore[arg-type]


def test_exit_codes_distinguish_critical_from_quality_failures() -> None:
    ok = _result()
    quality = _result(passed=False, critical_failed=False, failures=["outcome: cautious"])
    critical = _result(passed=False, critical_failed=True, failures=["forbidden_evidence: CASE"])
    assert EvaluationReport("d", "m", [ok]).exit_code == 0
    assert EvaluationReport("d", "m", [ok, quality]).exit_code == 3
    assert EvaluationReport("d", "m", [ok, quality, critical]).exit_code == 2
    assert EvaluationReport("d", "m", [ok, quality], fail_on="critical").exit_code == 0
    assert EvaluationReport("d", "m", [ok, critical], fail_on="critical").exit_code == 2


# --- real end-to-end runs (real model, scratch database) --------------------------------------------------------


def _need_model() -> None:
    try:
        sbert_spec(Settings())
    except EmbeddingError as exc:
        pytest.skip(f"embedding model not available: {exc}")


@pytest.mark.real_model
def test_full_evaluation_has_no_critical_failures_and_a_safe_report(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _need_model()
    report_path = tmp_path / "report.json"
    code = main(["--fail-on", "critical", "--report", str(report_path)])
    out = capsys.readouterr().out
    assert code == 0, out
    report = json.loads(report_path.read_text(encoding="utf-8"))
    cases = {c.id: c for c in load_cases(DEFAULT_CASES)[0]}
    results = {r["id"]: r for r in report["results"]}
    assert set(results) == set(cases)
    # every mandatory case (the four incident families) passes
    for cid, case in cases.items():
        if "mandatory" in case.tags:
            assert results[cid]["passed"], (cid, results[cid]["failures"])
    # off-domain questions are never judged relevant; both scenarios pass
    for cid, case in cases.items():
        if "off-domain" in case.tags:
            assert results[cid]["outcome"] != "relevant_evidence", cid
    assert results["scn-noninterference"]["passed"] and results["scn-conflict"]["passed"]
    assert results["num-10"]["passed"]  # the formerly missed question now reaches the matrix table
    # regression guard for the documented near-domain limitation (baseline measured at 7 of 20)
    near = [r for cid, r in results.items() if "near-domain" in cases[cid].tags]
    assert sum(r["outcome"] == "relevant_evidence" for r in near) <= 8
    # the report keeps no question text and redacts evidence from restricted documents
    text = report_path.read_text(encoding="utf-8")
    assert "APX-HR-CASE-778@" not in text and "Samir" not in text
    assert not any(c.question and c.question in text for c in cases.values())
    assert any({"redacted": True} in r["evidence"] for r in report["results"])
    assert report["dataset_sha256"] and report["model_id"].startswith("sentence-transformers/")
    assert "retrieval configurations" not in out  # the sweep is opt-in


@pytest.mark.real_model
def test_evaluation_exits_nonzero_when_a_critical_expectation_is_violated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An engineer is not entitled to the HR case; a dataset demanding it must fail loudly."""
    _need_model()
    wrong = {
        **GOOD,
        "id": "wrong-1",
        "family": "authorization",
        "question": "Why was an engineer put on paid leave and what is being reviewed?",
        "expect": {
            "outcome": ["relevant_evidence", "insufficient_evidence", "no_reliable_evidence"],
            "include": [{"doc": "APX-HR-CASE-778"}],
        },
    }
    fine = {
        **GOOD,
        "id": "fine-1",
        "question": "How much notice do I need before taking annual leave?",
        "expect": {"outcome": ["relevant_evidence"], "include": [{"doc": "APX-HR-POL-003"}]},
    }
    path = _write(tmp_path, wrong, fine)
    code = main(["--cases", str(path), "--report", str(tmp_path / "r.json")])
    out = capsys.readouterr().out
    assert code == 2
    assert "FAIL [CRITICAL] wrong-1" in out and "missing_evidence: APX-HR-CASE-778" in out
    assert "fine-1" not in out.split("cases passed")[0].split("FAIL")[-1]  # only wrong-1 failed
    assert "1/2 cases passed" in out


def test_evaluation_reports_setup_problems_with_exit_code_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--cases", str(tmp_path / "missing.jsonl")]) == 1
    assert "EVALUATION NOT RUN" in capsys.readouterr().err
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    assert main(["--cases", str(bad), "--report", str(tmp_path / "r.json")]) == 1
    assert "EVALUATION NOT RUN" in capsys.readouterr().err
