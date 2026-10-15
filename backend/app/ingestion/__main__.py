"""CLI: `python -m app.ingestion [--dry-run | --verify] [--embed | --no-embed]`.

After ingestion the embedding step runs when EMBED_ON_INGEST is true or `--embed` is given
(`--no-embed` overrides the setting). It is a separate stage: if the model is unavailable the
ingestion itself still stands, the problem is reported and exit code 2 is returned; rerun
`python -m app.embeddings` to retry.

Exit codes: 0 ok, 1 pack verification/schema/database/storage-setup problem (nothing written),
2 completed (or verified) but something needs review: a stored version's bytes differ from the
source, a version could not be stored safely, or storage integrity problems were found.
"""

import argparse
import sys

from sqlalchemy.engine import URL

from app.config import get_settings
from app.db import make_engine
from app.embeddings.base import EmbedderSpec, EmbeddingError
from app.embeddings.sbert import sbert_spec
from app.ingestion.runner import (
    DatabaseUnavailable,
    IngestionBlocked,
    IngestionReport,
    SchemaNotReady,
    run_ingestion,
    verify_stored,
)
from app.storage import StorageConfigError, get_storage
from app.storage.integrity import describe


def _print_report(report: IngestionReport) -> None:
    label = "DRY RUN (nothing written)" if report.dry_run else f"job {report.job_id}"
    print(f"ingestion mode={report.mode} {label}")
    for name, value in report.counts.items():
        print(f"  {name}: {value}")
    print(f"  acl_changed: {report.acl_changed}")
    groups = (
        ("changed (bytes differ, NOT applied)", report.conflicts),
        ("activation blocked (held for validation)", report.blocked_activations),
        ("missing from source (kept, flagged)", report.missing),
        ("status not in known vocabulary (held as pending)", report.unmapped_status),
        ("chunking failed", report.chunking_failed),
    )
    for title, keys in groups:
        for doc_id, version in keys:
            print(f"  {title}: {doc_id} v{version}")
    for (doc_id, version), code in report.storage_problems:
        print(f"  storage problem ({code}): {doc_id} v{version}")
    if report.embedding is not None:
        e = report.embedding
        print(
            f"  embedding ({e.model_id}): embedded {e.embedded}, failed {e.failed}, "
            f"already valid {e.skipped_valid}"
        )
    if report.embedding_error:
        print(f"  embedding NOT run: {report.embedding_error} (ingestion itself is complete)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ingestion", description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="plan only; write nothing")
    mode.add_argument(
        "--verify",
        action="store_true",
        help="read-only: check stored versions against managed storage (hashes, URIs, chunks)",
    )
    embed = parser.add_mutually_exclusive_group()
    embed.add_argument("--embed", action="store_true", help="embed pending chunks afterwards")
    embed.add_argument("--no-embed", action="store_true", help="skip embedding even if configured")
    args = parser.parse_args(argv)

    settings = get_settings()
    url: URL = settings.sqlalchemy_url()
    engine = make_engine(url)
    try:
        storage = get_storage(settings)
        if args.verify:
            checked, problems = verify_stored(engine, storage)
            for problem in problems:
                print(f"  INTEGRITY: {problem}")
            print(f"verified {checked} version(s): {describe(problems) or 'no problems'}")
            return 2 if problems else 0
        want_embedding = (args.embed or settings.embed_on_ingest) and not (
            args.no_embed or args.dry_run
        )
        spec: EmbedderSpec | None = None
        embedding_error: str | None = None
        if want_embedding:
            try:
                spec = sbert_spec(settings)
            except EmbeddingError as exc:
                embedding_error = str(exc)
        report = run_ingestion(
            engine,
            settings.data_dir,
            storage,
            dry_run=args.dry_run,
            embedder_spec=spec,
            embedding_batch_size=settings.embedding_batch_size,
            embedding_dimension=settings.embedding_dimension,
        )
        if embedding_error:
            report.embedding_error = embedding_error
    except IngestionBlocked as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        for line in exc.problems:
            print(f"  - {line}", file=sys.stderr)
        return 1
    except SchemaNotReady as exc:
        print(f"SCHEMA NOT READY: {exc}", file=sys.stderr)
        return 1
    except StorageConfigError as exc:
        print(f"STORAGE CONFIGURATION: {exc}", file=sys.stderr)
        return 1
    except DatabaseUnavailable as exc:
        print(
            f"DATABASE UNAVAILABLE at {url.host}:{url.port} ({exc}); "
            "start it with `docker compose up -d db`",
            file=sys.stderr,
        )
        return 1
    finally:
        engine.dispose()
    _print_report(report)
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
