"""CLI: ask a question as one of the supplied identities and get a verified, cited answer.

    python -m app.answering --user u-proc-310 "Who must approve a USD 300,000 vendor contract?"
    python -m app.answering --user u-eng-104 --json "What is NexaServe's response-time SLA?"

The identity selects a supplied demo identity (not authentication). Generation runs locally on the
CPU through the downloaded GGUF model; without it the command reports `system_unavailable` and
still lists the permitted evidence. Exit codes: 0 any answer state, 1 invalid question or setup
problem.
"""

import argparse
import json
import sys
import textwrap
from datetime import date

from app.answering.factory import build_pipeline
from app.answering.schemas import AnswerResult
from app.config import get_settings
from app.db import make_engine
from app.retrieval.service import InvalidQueryError


def render(result: AnswerResult) -> str:
    lines = [
        f"status: {result.status}",
        "",
        textwrap.fill(result.message, 100, replace_whitespace=False),
    ]
    if result.message.count("\n"):
        lines[2] = result.message
    if result.citations:
        lines += ["", "citations:"]
        for c in result.citations:
            where = f" - {c.section}" if c.section else ""
            lines.append(
                f"  [{c.marker}] {c.document_id} v{c.version} ({c.authority}, {c.source_status}, "
                f"effective {c.effective_date}){where}"
            )
        lines += ["", "verified quotes:"]
        for claim in result.claims:
            lines.append(f'  [{claim.citation_marker}] "{" ".join(claim.quote.split())}"')
    if result.review.recommended:
        lines += ["", f"review recommended: {result.review.reasons}"]
    d = result.diagnostics
    if d:
        lines += [
            "",
            f"evidence: {d.evidence_outcome} {d.evidence_outcome_reasons}; intent {d.intent_mode}",
            f"model: {d.model_id}; sent {d.evidence_sent} chunks, withheld {d.evidence_withheld}; "
            f"tokens in/out {d.prompt_tokens}/{d.completion_tokens}",
            f"claim failures: {d.claim_failures or 'none'}; timings ms: {d.timings_ms}",
        ]
        if d.failed_component:
            lines.append(f"failed component: {d.failed_component}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.answering", description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--user", required=True, help="supplied identity, e.g. u-eng-104")
    parser.add_argument(
        "--as-of", type=date.fromisoformat, default=None, help="treat this as today"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    engine = make_engine(settings.sqlalchemy_url())
    try:
        result = build_pipeline(settings, engine).answer(args.user, args.question, as_of=args.as_of)
    except InvalidQueryError as exc:
        print(f"INVALID QUESTION: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()
    print(json.dumps(result.model_dump(mode="json"), indent=2) if args.json else render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
