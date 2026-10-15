"""Privacy-safe structured logging.

Design: a log record is turned into JSON from an ALLOWLIST of field names only. The free-text
log message is never emitted (callers pass an `event` code instead), values must be short
identifier-like strings, numbers, booleans or short lists of such codes, and anything else is
replaced by "[redacted]". There is no way to log a question, an answer, a prompt, document text,
a title, a document id, or an exception message through this path by accident: those either
are not allowlisted names or fail the value check.

User identities appear only as `user_ref`, a salted hash prefix: enough to correlate one
user's requests during debugging, not enough to read the identity back.
"""

import contextvars
import hashlib
import json
import logging
import re
import sys
import time
from typing import Any

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)

ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "event",
        "request_id",
        "user_ref",
        "stage",
        "status",
        "outcome",
        "decision",
        "mode",
        "intent_mode",
        "evidence_outcome",
        "semantic",
        "model_id",
        "embedding_model",
        "component",
        "error_code",
        "http_status",
        "method",
        "route",
        "duration_ms",
        "retrieval_ms",
        "prompt_ms",
        "generation_ms",
        "validation_ms",
        "total_ms",
        "lexical_candidates",
        "vector_candidates",
        "returned",
        "context_added",
        "evidence_sent",
        "prompt_tokens",
        "completion_tokens",
        "claims",
        "citations",
        "question_chars",
        "review_recommended",
        "claim_failures",
        "withheld",
        "reasons",
        "embedded",
        "failed",
        "chunks",
    }
)
_SAFE_VALUE = re.compile(r"^[A-Za-z0-9_.:@/{}\-]{1,100}$")  # {} for route templates
_SALT = "ekip-log-v1"


def user_ref(user_id: object) -> str:
    """Stable, non-reversible label for correlating one identity's requests."""
    digest = hashlib.sha256(f"{_SALT}:{user_id}".encode()).hexdigest()
    return f"u~{digest[:8]}"


def _clean(value: Any) -> Any:
    if isinstance(value, bool | int | float) or value is None:
        return value
    if isinstance(value, str):
        return value if _SAFE_VALUE.match(value) else "[redacted]"
    if isinstance(value, list | tuple):
        return [_clean(v) for v in list(value)[:20]]
    if isinstance(value, dict):
        return {
            str(k)[:40]: _clean(v) for k, v in list(value.items())[:20] if _SAFE_VALUE.match(str(k))
        }
    return "[redacted]"


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class SafeJsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + "Z",
            "level": record.levelname,
            "logger": record.name,
        }
        for key in ALLOWED_FIELDS:
            if key in record.__dict__ and record.__dict__[key] is not None:
                payload[key] = _clean(record.__dict__[key])
        if "event" not in payload:
            payload["event"] = "unspecified"  # the message text is deliberately dropped
        if record.exc_info:
            payload["error_code"] = _clean(getattr(record.exc_info[0], "__name__", "error"))
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def configure_logging(level: str = "INFO", stream: Any = None) -> logging.Logger:
    """Attach the safe formatter to the `app` logger tree (idempotent)."""
    logger = logging.getLogger("app")
    logger.setLevel(level.upper())
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_ekip_safe", False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(SafeJsonFormatter())
    handler.addFilter(RequestIdFilter())
    handler._ekip_safe = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    return logger
