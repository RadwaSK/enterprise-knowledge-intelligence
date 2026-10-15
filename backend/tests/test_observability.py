"""The log formatter is an allowlist: unknown fields, free text and exceptions never get out."""

import io
import json
import logging

from app.observability.safe_logging import (
    ALLOWED_FIELDS,
    configure_logging,
    request_id_var,
    user_ref,
)


def emit(**extra: object) -> dict[str, object]:
    buf = io.StringIO()
    logger = configure_logging("DEBUG", stream=buf)
    logger.info("a message that mentions Employee Relations and APX-HR-CASE-778", extra=extra)
    record: dict[str, object] = json.loads(buf.getvalue().strip())
    return record


def test_message_text_is_never_emitted_only_the_event_code() -> None:
    record = emit(event="demo.event")
    assert record["event"] == "demo.event"
    assert "Employee Relations" not in json.dumps(record)
    assert emit()["event"] == "unspecified"


def test_unknown_fields_are_dropped_and_unsafe_values_redacted() -> None:
    record = emit(
        event="demo",
        question="what is the hr case about?",  # not allowlisted -> dropped
        document_id="APX-HR-CASE-778",  # not allowlisted -> dropped
        status="has spaces and secrets: hunter2",  # allowlisted name, unsafe value -> redacted
        claim_failures=["quote_not_in_evidence", "free text here"],
        duration_ms=12,
    )
    assert "question" not in record and "document_id" not in record
    assert record["status"] == "[redacted]"
    assert record["claim_failures"] == ["quote_not_in_evidence", "[redacted]"]
    assert record["duration_ms"] == 12
    assert "hunter2" not in json.dumps(record)


def test_exceptions_are_reduced_to_a_type_name_without_message_or_trace() -> None:
    buf = io.StringIO()
    logger = configure_logging("DEBUG", stream=buf)
    try:
        raise ValueError("password=hunter2 in /srv/secret/path")
    except ValueError:
        logger.error("boom", exc_info=True, extra={"event": "demo.error"})
    out = buf.getvalue()
    assert "hunter2" not in out and "/srv" not in out and "Traceback" not in out
    assert json.loads(out)["error_code"] == "ValueError"


def test_request_id_is_attached_and_user_ref_is_a_non_reversible_label() -> None:
    token = request_id_var.set("abc123")
    try:
        assert emit(event="demo")["request_id"] == "abc123"
    finally:
        request_id_var.reset(token)
    ref = user_ref("u-hr-207")
    assert ref == user_ref("u-hr-207") and ref != user_ref("u-eng-104")
    assert "u-hr-207" not in ref and ref.startswith("u~")


def test_every_emitted_key_is_allowlisted() -> None:
    record = emit(event="demo", status="ok", total_ms=3, stage="x", bogus=1)
    assert set(record) <= ALLOWED_FIELDS | {"ts", "level", "logger"}


def test_configure_is_idempotent() -> None:
    configure_logging("INFO", stream=io.StringIO())
    configure_logging("INFO", stream=io.StringIO())
    handlers = [h for h in logging.getLogger("app").handlers if getattr(h, "_ekip_safe", False)]
    assert len(handlers) == 1
