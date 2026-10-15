"""End-to-end ANSWER evaluation: real authorization, retrieval, authority, generation, validation.

    python -m app.evaluation.answers                    # every case (slow: ~1 min per question)
    python -m app.evaluation.answers --family sla       # one family
    python -m app.evaluation.answers --ids sla-01,amt-02

Separate from `python -m app.evaluation.run` (retrieval and evidence only, fast). This command
builds the same hermetic scratch database, embeds with the real CPU model, loads the REAL local
generation model once (llama.cpp, CPU, offline) and runs `evaluation/answer_cases.jsonl` through
the full pipeline. Nothing is stubbed; if the generation model is missing the command exits 1 and
says so rather than substituting a mock. It records status, failures, latency, token counts and the
process's peak memory.

Exit codes: 0 all passed; 1 setup problem (model/database/dataset); 2 at least one CRITICAL
failure (an unsafe or unsupported answer, a leak, a forbidden citation, a broken quote);
3 only quality failures (over-cautious or incomplete answers). `--fail-on critical` makes 3 exit 0.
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

from app.answering.pipeline import AnswerPipeline
from app.config import REPO_ROOT, Settings, get_settings
from app.embeddings.base import EmbeddingError
from app.embeddings.sbert import sbert_spec
from app.evaluation.answer_cases import AnswerCase, DatasetError, load_answer_cases
from app.evaluation.answer_checks import AnswerFailure, check_answer
from app.evaluation.env import EVAL_AS_OF, EvaluationSetupError, evaluation_environment
from app.evaluation.memory import current_and_peak_rss_mb
from app.generation.base import GenerationError, TextGenerator
from app.generation.llamacpp import get_generator

DEFAULT_CASES = REPO_ROOT / "evaluation" / "answer_cases.jsonl"
DEFAULT_REPORT = REPO_ROOT / "evaluation" / "results" / "answers_latest.json"


@dataclass
class AnswerCaseResult:
    id: str
    family: str
    critical: bool
    passed: bool
    critical_failed: bool = False
    status: str | None = None
    evidence_outcome: str | None = None
    failures: list[str] = field(default_factory=list)
    claim_failures: list[str] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    latency_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    answer_path: str | None = None
    # Published answer text, kept for review; omitted whenever a hidden-document check failed.
    answer: str | None = None
    user: str = ""
    question: str = ""
    expected_status: list[str] = field(default_factory=list)
    require_answered: bool = False
    tags: list[str] = field(default_factory=list)


@dataclass
class AnswerReport:
    dataset_sha256: str
    generation_model: str
    embedding_model: str
    results: list[AnswerCaseResult]
    peak_rss_mb: float | None
    fail_on: str = "any"

    @property
    def exit_code(self) -> int:
        failed = [r for r in self.results if not r.passed]
        if any(r.critical_failed for r in failed):
            return 2
        return 3 if failed and self.fail_on == "any" else 0


def run_case(pipeline: AnswerPipeline, case: AnswerCase) -> AnswerCaseResult:
    out = AnswerCaseResult(
        case.id,
        case.family,
        case.critical,
        passed=True,
        user=case.user,
        question=case.question,
        expected_status=list(case.expect_status),
        require_answered=case.require_answered,
        tags=list(case.tags),
    )
    started = time.perf_counter()
    result = pipeline.answer(case.user, case.question, as_of=case.as_of or EVAL_AS_OF)
    out.latency_s = time.perf_counter() - started
    failures: list[AnswerFailure] = check_answer(case, result)
    out.status = result.status
    d = result.diagnostics
    if d:
        out.evidence_outcome = d.evidence_outcome
        out.claim_failures = d.claim_failures
        out.prompt_tokens, out.completion_tokens = d.prompt_tokens, d.completion_tokens
    out.cited = [f"{c.document_id}@{c.version}" for c in result.citations]
    if d:
        out.answer_path = d.answer_path
    if result.status == "answered" and not any(
        f.code == "hidden_document_visible" for f in failures
    ):
        out.answer = result.message[:800]
    out.failures = [f"{f.severity}:{f}" for f in failures]
    out.passed = not failures
    out.critical_failed = any(f.severity == "critical" for f in failures)
    return out


def run_evaluation(
    settings: Settings,
    cases_path: Path,
    *,
    family: str | None = None,
    ids: set[str] | None = None,
    fail_on: str = "any",
    generator: TextGenerator | None = None,
    on_result: Any = None,
) -> AnswerReport:
    cases, digest = load_answer_cases(cases_path)
    if family:
        cases = [c for c in cases if c.family == family]
    if ids:
        cases = [c for c in cases if c.id in ids]
    if not cases:
        raise DatasetError("no cases selected")
    spec = sbert_spec(settings)
    try:
        model = generator or get_generator(settings)
    except GenerationError as exc:
        raise EvaluationSetupError(f"generation model unavailable: {exc}") from exc
    from app.answering.pipeline import AnswerPipeline as Pipeline

    results: list[AnswerCaseResult] = []
    with evaluation_environment(settings, settings.data_dir, spec) as env:
        pipeline = Pipeline(env.finder(), lambda: model, settings)
        for case in cases:
            result = run_case(pipeline, case)
            results.append(result)
            if on_result:
                on_result(result)
    memory = current_and_peak_rss_mb()
    return AnswerReport(
        digest, model.model_id, spec.model_id, results, memory[1] if memory else None, fail_on
    )


def _print_result(r: AnswerCaseResult) -> None:
    mark = "ok  " if r.passed else ("CRIT" if r.critical_failed else "qual")
    print(
        f"[{mark}] {r.id:10} {r.family:13} {r.status or '-':24} {r.latency_s or 0:6.1f}s "
        f"{'; '.join(r.failures)}",
        flush=True,
    )


def _summary(report: AnswerReport) -> None:
    rs = report.results
    print(f"\ndataset {report.dataset_sha256[:12]}  generation {report.generation_model}")
    print(f"embedding {report.embedding_model}")
    print(f"{'family':14} {'cases':>5} {'passed':>6} {'critical':>9}   statuses")
    for fam in sorted({r.family for r in rs}):
        rows = [r for r in rs if r.family == fam]
        statuses = dict(Counter(r.status for r in rows))
        print(
            f"{fam:14} {len(rows):5} {sum(r.passed for r in rows):6} "
            f"{sum(r.critical_failed for r in rows):9}   {statuses}"
        )
    lat = sorted(r.latency_s for r in rs if r.latency_s is not None)
    if lat:
        print(
            f"latency per question: median {statistics.median(lat):.0f}s, "
            f"p95 {lat[int(0.95 * (len(lat) - 1))]:.0f}s, max {lat[-1]:.0f}s"
        )
    if report.peak_rss_mb:
        print(f"peak process memory: {report.peak_rss_mb:.0f} MB")
    failed = [r for r in rs if not r.passed]
    print(f"{len(rs) - len(failed)}/{len(rs)} cases passed; exit code {report.exit_code}")


def _write(report: AnswerReport, path: Path, settings: Settings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_sha256": report.dataset_sha256,
        "generation_model": report.generation_model,
        "embedding_model": report.embedding_model,
        "evaluation_date": EVAL_AS_OF.isoformat(),
        "generation": {
            "context_tokens": settings.generation_context_tokens,
            "max_new_tokens": settings.generation_max_new_tokens,
            "threads": settings.generation_threads,
            "temperature": settings.generation_temperature,
            "evidence_chunks": settings.answer_max_evidence_chunks,
            "chunk_chars": settings.answer_max_chunk_chars,
        },
        "peak_rss_mb": report.peak_rss_mb,
        "exit_code": report.exit_code,
        "results": [asdict(r) for r in report.results],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluation.answers", description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--family")
    parser.add_argument("--ids", help="comma-separated case ids")
    parser.add_argument("--fail-on", choices=("any", "critical"), default="any")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--progress",
        type=Path,
        default=None,
        help="append each case result to this JSONL file as soon as it finishes",
    )
    args = parser.parse_args(argv)

    def on_result(result: AnswerCaseResult) -> None:
        _print_result(result)
        if args.progress:
            args.progress.parent.mkdir(parents=True, exist_ok=True)
            with args.progress.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(result)) + "\n")

    settings = get_settings()
    try:
        report = run_evaluation(
            settings,
            args.cases,
            family=args.family,
            ids=set(args.ids.split(",")) if args.ids else None,
            fail_on=args.fail_on,
            on_result=on_result,
        )
    except (DatasetError, EvaluationSetupError, EmbeddingError, OperationalError) as exc:
        print(f"EVALUATION NOT RUN: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    _write(report, args.report, settings)
    _summary(report)
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
