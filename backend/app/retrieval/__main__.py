"""CLI: ask the retrieval/evidence pipeline a question as one of the supplied identities.

    python -m app.retrieval --user u-eng-104 "How much notice do I need for annual leave?"
    python -m app.retrieval --user u-proc-310 --json "Who has to sign off a very large purchase?"
    python -m app.retrieval --user u-proc-310 --mode historical "What did version 2.1 require?"

The user id selects a supplied demo identity (groups come from `identities.json`; this is not
authentication). The output is the authorized, ranked, cited, authority-labelled evidence plus the
sufficiency outcome and safe diagnostics. There is no generation. Without the downloaded model it
falls back to lexical search and says so (`--require-semantic` makes that an error).

Exit codes: 0 ok (whatever the outcome); 1 unknown identity, invalid question, or setup problem.
"""

import argparse
import json
import sys
import textwrap
from datetime import date

from sqlalchemy.exc import OperationalError

from app.access.identity import IdentityDirectory, UnknownIdentityError
from app.config import get_settings
from app.db import make_engine
from app.embeddings.base import EmbedderSpec, EmbeddingError
from app.embeddings.sbert import sbert_spec
from app.evidence.service import EvidenceBundle, EvidenceFinder
from app.retrieval.service import HybridRetriever, InvalidQueryError, SemanticUnavailableError


def _snippet(text: str, width: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def render(bundle: EvidenceBundle, *, full_text: bool) -> str:
    data = bundle.to_dict(include_text=True)
    lines = [
        f"intent:   {data['intent']['mode']} {data['intent']['reasons']}"
        + (
            f"  date scope: {data['intent']['target_date']}"
            if data["intent"]["target_date"]
            else ""
        ),
        f"outcome:  {data['outcome']}  {data['outcome_reasons']}"
        + (
            f"  unmatched names: {data['unmatched_named_terms']}"
            if data["unmatched_named_terms"]
            else ""
        ),
        f"selection: {data['selection_status']}",
        f"evidence ({len(data['evidence'])}):",
    ]
    for n, item in enumerate(data["evidence"], 1):
        cit, auth, ret = item["citation"], item["authority"], item["retrieval"]
        where = f" - {cit['section']}" if cit["section"] else ""
        lines.append(
            f"  {n:2}. [{auth['role']}] {cit['document_id']} v{cit['version']}{where}"
            f"  <{cit['citation_id']}>"
        )
        parts = [f"via {ret['via']}"]
        if ret["lexical_rank"]:
            parts.append(f"lexical #{ret['lexical_rank']} ({ret['lexical_score']:.3f})")
        if ret["vector_rank"]:
            parts.append(f"vector #{ret['vector_rank']} (sim {ret['vector_similarity']:.3f})")
        if ret["parent_citation_id"]:
            parts.append(f"next to {ret['parent_citation_id']}")
        if item["support"]:
            parts.append(
                f"support {item['support']['strength']} {item['support']['matched_terms']}"
            )
        lines.append("      " + " | ".join(parts) + f" | {auth['reasons']}")
        body = item["text"] if full_text else _snippet(item["text"])
        lines.extend(textwrap.indent(textwrap.fill(body, 96), "      > ").splitlines())
    for e in data["excluded"]:
        lines.append(f"  excluded {e['citation_id']}: {e['reason']}")
    for c in data["conflicts"]:
        lines.append(f"  CONFLICT {c['document_id']} versions {c['versions']}: {c['reason']}")
    d = data["diagnostics"]
    lines.append(
        "diagnostics: "
        f"semantic={d['semantic']} lexical={d['lexical_candidates']} "
        f"vector={d['vector_candidates']} "
        f"fused={d['fused_candidates']} returned={d['returned']} context={d['context_added']} "
        f"readable_versions={d['accessible_versions']}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.retrieval", description=__doc__)
    parser.add_argument("question", help="the natural-language question")
    parser.add_argument("--user", required=True, help="supplied identity, e.g. u-eng-104")
    parser.add_argument("--mode", choices=("current", "historical"), default=None)
    parser.add_argument(
        "--as-of", type=date.fromisoformat, default=None, help="treat this as today"
    )
    parser.add_argument("--target-date", type=date.fromisoformat, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--full-text", action="store_true", help="print whole chunks, not snippets")
    parser.add_argument("--require-semantic", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    engine = make_engine(settings.sqlalchemy_url())
    try:
        spec: EmbedderSpec | None = None
        try:
            spec = sbert_spec(settings)
        except EmbeddingError as exc:
            if args.require_semantic:
                print(f"SEMANTIC SEARCH UNAVAILABLE: {exc}", file=sys.stderr)
                return 1
            print(f"note: semantic search unavailable ({exc}); using lexical only", file=sys.stderr)
        retriever = HybridRetriever(
            engine,
            IdentityDirectory.from_data_dir(settings.data_dir),
            settings,
            spec,
            require_semantic=args.require_semantic,
        )
        try:
            bundle = EvidenceFinder(retriever).find(
                args.user,
                args.question,
                mode=args.mode,
                as_of=args.as_of,
                target_date=args.target_date,
                top_k=args.top_k,
            )
        except UnknownIdentityError:
            print("DENIED: unknown identity", file=sys.stderr)
            return 1
        except InvalidQueryError as exc:
            print(f"INVALID QUESTION: {exc}", file=sys.stderr)
            return 1
        except SemanticUnavailableError as exc:
            print(f"SEMANTIC SEARCH UNAVAILABLE: {exc}", file=sys.stderr)
            return 1
        except OperationalError:
            print("DATABASE UNAVAILABLE; start it with `docker compose up -d db`", file=sys.stderr)
            return 1
    finally:
        engine.dispose()
    if args.json:
        print(json.dumps(bundle.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(render(bundle, full_text=args.full_text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
