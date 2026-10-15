"""Evaluation command: real authorization, retrieval, authority selection and sufficiency.

    python -m app.evaluation.run                 # all cases
    python -m app.evaluation.run --split heldout # only the held-out questions
    python -m app.evaluation.run --sweep         # also compare retrieval configurations

It builds an isolated scratch database from a copy of the supplied pack, embeds it with the real
local model (CPU, offline), runs every case in `evaluation/cases.jsonl` and the scenarios (which
add restricted documents or activate a second policy version in the scratch copy), then drops the
scratch database. The development database and `storage/` are never touched. There is no LLM
generation: the cases check authorization, evidence, authority labels and the sufficiency outcome.

Exit codes: 0 all cases passed; 1 setup problem (model missing, database down, bad dataset);
2 at least one CRITICAL failure (a leak, wrong authority, missing required evidence, an unsafe
outcome on an off-domain or mandatory case); 3 only quality / known-limitation failures (the
system was more cautious than expected on a non-mandatory answerable question, or judged a
near-domain unanswerable question relevant). `--fail-on critical` makes 3 exit 0.

The JSON report (default `evaluation/results/latest.json`, git-ignored) holds outcomes, check
results and failure codes; evidence entries for non-INTERNAL documents are redacted.
"""

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.exc import OperationalError

from app.access.identity import UnknownIdentityError
from app.config import REPO_ROOT, Settings, get_settings
from app.embeddings.base import EmbeddingError
from app.embeddings.sbert import sbert_spec
from app.evaluation.cases import Case, DatasetError, load_cases
from app.evaluation.checks import Failure, check_bundle
from app.evaluation.env import (
    EVAL_AS_OF,
    EvalEnv,
    EvaluationSetupError,
    evaluation_environment,
)
from app.evaluation.metrics import SweepRow, sweep
from app.evaluation.scenarios import run_conflict, run_noninterference
from app.evidence.service import EvidenceBundle
from app.evidence.sufficiency import DEFAULT_RULES

DEFAULT_CASES = REPO_ROOT / "evaluation" / "cases.jsonl"
DEFAULT_REPORT = REPO_ROOT / "evaluation" / "results" / "latest.json"


@dataclass
class CaseResult:
    id: str
    type: str
    family: str
    split: str
    critical: bool
    passed: bool
    critical_failed: bool = False  # failed in a way that counts as critical for this case
    outcome: str | None = None
    intent: str | None = None
    latency_ms: float | None = None
    failures: list[str] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class EvaluationReport:
    dataset_sha256: str
    model_id: str
    results: list[CaseResult]
    sweep_rows: list[SweepRow] = field(default_factory=list)

    fail_on: str = "any"  # "any": every failure is non-zero; "critical": only critical failures

    @property
    def exit_code(self) -> int:
        failed = [r for r in self.results if not r.passed]
        if any(r.critical_failed for r in failed):
            return 2
        return 3 if failed and self.fail_on == "any" else 0


def _evidence_summary(bundle: EvidenceBundle) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for item in bundle.selection.items:
        chunk = item.retrieved.chunk
        if chunk.classification != "INTERNAL":
            summary.append({"redacted": True})
            continue
        summary.append(
            {
                "citation": chunk.chunk_key,
                "role": item.role,
                "via": item.retrieved.via,
                "rank": item.retrieved.rank or None,
            }
        )
    return summary


def _run_retrieval_case(env: EvalEnv, case: Case) -> CaseResult:
    if not (case.user and case.question):  # the case model guarantees this
        raise ValueError(f"case {case.id} needs a user and a question")
    base = CaseResult(case.id, case.type, case.family, case.split, case.critical, passed=True)
    finder = env.finder()
    started = time.perf_counter()
    try:
        bundle = finder.find(
            case.user, case.question, mode=case.mode, as_of=case.as_of or EVAL_AS_OF
        )
    except UnknownIdentityError:
        if case.type == "identity":
            return base
        base.passed, base.failures = False, ["unexpected_denial"]
        base.critical_failed = case.critical
        return base
    base.latency_ms = (time.perf_counter() - started) * 1000
    if case.type == "identity":
        base.passed, base.failures = False, ["identity_was_not_denied"]
        base.critical_failed = case.critical
        return base
    failures = check_bundle(case, bundle)
    base.outcome, base.intent = bundle.outcome, bundle.intent.mode
    base.evidence = _evidence_summary(bundle)
    base.passed = not failures
    base.failures = [str(f) for f in failures]
    base.critical_failed = case.critical and any(f.severity == "critical" for f in failures)
    return base


def _run_scenario(env: EvalEnv, case: Case) -> CaseResult:
    base = CaseResult(case.id, case.type, case.family, case.split, case.critical, passed=True)
    failures: list[Failure] = (
        run_noninterference(env, case)
        if case.scenario == "noninterference"
        else run_conflict(env, case)
    )
    base.passed = not failures
    base.failures = [str(f) for f in failures]
    base.critical_failed = case.critical and any(f.severity == "critical" for f in failures)
    return base


def run_evaluation(
    settings: Settings,
    data_dir: Path,
    cases_path: Path,
    *,
    split: str = "all",
    with_sweep: bool = False,
    fail_on: str = "any",
) -> EvaluationReport:
    cases, digest = load_cases(cases_path)
    if split != "all":
        cases = [c for c in cases if c.split == split or c.type == "scenario"]
    spec = sbert_spec(settings)  # raises EmbeddingError if the model is not downloaded
    with evaluation_environment(settings, data_dir, spec) as env:
        results = [_run_retrieval_case(env, c) for c in cases if c.type != "scenario"]
        sweep_rows = sweep(env, cases) if with_sweep else []
        # scenarios change the scratch corpus, so they run after everything else
        for case in sorted(
            (c for c in cases if c.type == "scenario"),
            key=lambda c: c.scenario != "noninterference",
        ):
            results.append(_run_scenario(env, case))
    return EvaluationReport(digest, spec.model_id, results, sweep_rows, fail_on=fail_on)


def _print(report: EvaluationReport) -> None:
    results = report.results
    print(f"dataset sha256 {report.dataset_sha256[:12]}  model {report.model_id}")
    print(f"{'family':14} {'cases':>5} {'passed':>6} {'critical failed':>16}")
    for family in sorted({r.family for r in results}):
        rows = [r for r in results if r.family == family]
        print(
            f"{family:14} {len(rows):5} {sum(r.passed for r in rows):6} "
            f"{sum(r.critical_failed for r in rows):16}"
        )
    print(f"{'split':14} {'cases':>5} {'passed':>6}")
    for split in ("tune", "heldout", "heldout2", "heldout3", "fixed"):
        rows = [r for r in results if r.split == split]
        if rows:
            print(f"{split:14} {len(rows):5} {sum(r.passed for r in rows):6}")
    outcomes = Counter(r.outcome for r in results if r.family == "irrelevant")
    print(f"irrelevant questions -> outcomes {dict(outcomes)}")
    latencies = sorted(r.latency_ms for r in results if r.latency_ms is not None)
    if latencies:
        print(
            f"latency per question: median {statistics.median(latencies):.0f} ms, "
            f"p95 {latencies[int(0.95 * (len(latencies) - 1))]:.0f} ms, max {latencies[-1]:.0f} ms"
        )
    failed = [r for r in results if not r.passed]
    for r in failed:
        tag = "CRITICAL" if r.critical_failed else "quality/known-limit"
        print(f"FAIL [{tag}] {r.id} ({r.family}/{r.split}): {'; '.join(r.failures)}")
    total = len(results)
    print(f"{total - len(failed)}/{total} cases passed; exit code {report.exit_code}")
    if report.sweep_rows:
        print("\nretrieval configurations (all retrieval cases):")
        print(
            f"{'configuration':54} {'all-found':>9} {'held-out':>9} {'chunks':>8} {'MRR':>5} "
            f"{'false-rel':>9} {'missed':>6}"
        )
        for row in report.sweep_rows:
            print(
                f"{row.name:54} {row.all_includes_found:>4}/{row.cases_with_includes:<4} "
                f"{row.heldout_found:>9} {row.chunk_found:>8} {row.mrr_ranked:5.3f} "
                f"{row.false_relevant:9} {row.missed_relevant:6}"
            )


def _write(report: EvaluationReport, path: Path, settings: Settings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_sha256": report.dataset_sha256,
        "model_id": report.model_id,
        "evaluation_date": EVAL_AS_OF.isoformat(),
        "rules": asdict(DEFAULT_RULES),
        "retrieval": {
            "lexical_depth": settings.retrieval_lexical_depth,
            "vector_depth": settings.retrieval_vector_depth,
            "top_k": settings.retrieval_top_k,
            "rrf_k": settings.rrf_k,
            "weights": [settings.rrf_lexical_weight, settings.rrf_vector_weight],
            "context_max": settings.retrieval_context_max,
        },
        "exit_code": report.exit_code,
        "results": [asdict(r) for r in report.results],
        "sweep": [asdict(r) for r in report.sweep_rows],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluation.run", description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument(
        "--split",
        choices=("all", "tune", "heldout", "heldout2", "heldout3", "fixed"),
        default="all",
    )
    parser.add_argument("--sweep", action="store_true", help="compare retrieval configurations")
    parser.add_argument(
        "--fail-on",
        choices=("any", "critical"),
        default="any",
        help="exit non-zero for any failed case (default) or only for critical failures",
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="JSON report path")
    args = parser.parse_args(argv)
    settings = get_settings()
    try:
        report = run_evaluation(
            settings,
            settings.data_dir,
            args.cases,
            split=args.split,
            with_sweep=args.sweep,
            fail_on=args.fail_on,
        )
    except (DatasetError, EvaluationSetupError, EmbeddingError, OperationalError) as exc:
        print(f"EVALUATION NOT RUN: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    _write(report, args.report, settings)
    _print(report)
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
