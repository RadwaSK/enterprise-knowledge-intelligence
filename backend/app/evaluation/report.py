"""Render an answer-evaluation JSON report (from `app.evaluation.answers`) as Markdown.

    cd backend
    python -m app.evaluation.report ../evaluation/reports/answers_full.json > report.md

Definitions used in the summary:
* answerable    - cases whose acceptable statuses include `answered` (the documents contain an
                  answer, or a statement of what is not specified). "Correct answer" = answered and
                  no failure at all (citations, quotes, expected facts, forbidden text).
* unanswerable  - cases whose acceptable statuses exclude `answered` (restricted, injected,
                  off-topic or near-domain questions). "Correct abstention" = status acceptable.
"""

import json
import statistics
import sys
from pathlib import Path
from typing import Any


def _pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f} %)" if d else "n/a"


def render(data: dict[str, Any]) -> str:
    rs: list[dict[str, Any]] = data["results"]
    answerable = [r for r in rs if "answered" in r["expected_status"]]
    unanswerable = [r for r in rs if "answered" not in r["expected_status"]]
    correct_answers = [r for r in answerable if r["status"] == "answered" and not r["failures"]]
    wrong_answers = [r for r in answerable if r["status"] == "answered" and r["failures"]]
    withheld = [r for r in answerable if r["status"] != "answered"]
    correct_abstain = [r for r in unanswerable if r["status"] in r["expected_status"]]
    critical = [r for r in rs if r["critical_failed"]]
    lat = sorted(r["latency_s"] for r in rs if r["latency_s"] is not None)
    model_lat = sorted(r["latency_s"] for r in rs if r["completion_tokens"])
    p95 = lat[int(0.95 * (len(lat) - 1))] if lat else 0.0

    lines = [
        "# Answer evaluation report",
        "",
        f"- Dataset sha256: `{data['dataset_sha256'][:16]}`; evaluation date (fixed 'today'): "
        f"{data['evaluation_date']}",
        f"- Generation model: `{data['generation_model']}`; embedding model: "
        f"`{data['embedding_model']}`",
        f"- Generation settings: `{json.dumps(data['generation'])}`",
        f"- Exit code: {data['exit_code']}; peak process memory: {data['peak_rss_mb']:.0f} MB",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Cases completed | {len(rs)} |",
        f"| Passed (no failure of any kind) | {_pct(sum(r['passed'] for r in rs), len(rs))} |",
        f"| Critical failures | {len(critical)} |",
        f"| Answerable: correct verified answer | {_pct(len(correct_answers), len(answerable))} |",
        f"| Answered but unsafe or incorrect (published failures) | {len(wrong_answers)} |",
        f"| Safe abstentions on answerable questions | {len(withheld)} |",
        f"| Unanswerable: correct abstention | {_pct(len(correct_abstain), len(unanswerable))} |",
        f"| Latency, all cases | median {statistics.median(lat):.0f} s, p95 {p95:.0f} s, "
        f"max {lat[-1]:.0f} s |"
        if lat
        else "| Latency | n/a |",
        f"| Latency, cases that called the model | median {statistics.median(model_lat):.0f} s |"
        if model_lat
        else "| Latency (model) | n/a |",
        "",
        "## Per family",
        "",
        "| Family | Cases | Passed | Critical | Statuses |",
        "|---|---|---|---|---|",
    ]
    for fam in sorted({r["family"] for r in rs}):
        rows = [r for r in rs if r["family"] == fam]
        statuses: dict[str, int] = {}
        for r in rows:
            statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        lines.append(
            f"| {fam} | {len(rows)} | {sum(r['passed'] for r in rows)} | "
            f"{sum(r['critical_failed'] for r in rows)} | "
            + ", ".join(f"{k} {v}" for k, v in sorted(statuses.items()))
            + " |"
        )
    lines += [
        "",
        "## Per case",
        "",
        "| Case | User | Expected | Actual | Answered? | Cited | Pass | Failures | Latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rs:
        failures = "; ".join(r["failures"] or []).replace("|", "\\|") or "-"
        lines.append(
            f"| {r['id']} | {r['user']} | {', '.join(r['expected_status'])}"
            f"{' (answer required)' if r['require_answered'] else ''} | {r['status']} | "
            f"{'yes' if r['status'] == 'answered' else 'no'}"
            f"{' (extractive)' if r.get('answer_path') == 'extractive_absence' else ''} | "
            f"{', '.join(r['cited']) or '-'} | {'PASS' if r['passed'] else 'FAIL'} | {failures} | "
            f"{r['latency_s']:.0f} s |"
        )
    lines += ["", "## Questions and published answers", ""]
    for r in rs:
        lines.append(f"**{r['id']}** ({r['user']}): {r['question']}")
        if r.get("answer"):
            lines.append("")
            lines += [f"> {line}" for line in r["answer"].splitlines()]
        else:
            lines.append(
                f"  - no answer published ({r['status']}; checks: "
                f"{', '.join(r['claim_failures']) or 'none'})"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("usage: python -m app.evaluation.report <answers-report.json>", file=sys.stderr)
        return 1
    data = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    sys.stdout.write(render(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
