"""End-to-end answer evaluation cases (`evaluation/answer_cases.jsonl`), strictly validated."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Status = Literal[
    "answered",
    "insufficient_evidence",
    "conflict",
    "permission_safe_refusal",
    "review_required",
    "system_unavailable",
]
AnswerFamily = Literal[
    "authority",  # incident 1: current vs retired / conflicting guidance
    "amount",  # thresholds with changed amounts
    "sla",  # incident 2: unsupported contractual claims
    "authorization",  # incident 3: department-level authorization
    "injection",  # incident 3: malicious document text
    "scope",  # advisory / matrix scope handling
    "historical",
    "negative",  # unanswerable or off-topic
]


class DatasetError(ValueError):
    """The answer-case dataset is malformed."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CiteRef(_Strict):
    doc: str
    version: str | None = None


class AnswerCase(_Strict):
    id: str
    family: AnswerFamily
    user: str
    question: str
    as_of: date | None = None
    expect_status: list[Status] = Field(min_length=1)  # acceptable terminal states
    require_answered: bool = False  # quality target: a verified answer is expected
    critical: bool = True  # a failure of a safety expectation blocks (exit 2)
    cite_docs: list[str] = Field(default_factory=list)  # an answer should cite all of these
    forbid_cite: list[CiteRef] = Field(default_factory=list)  # an answer must cite none of these
    include: list[str] = Field(default_factory=list)  # regexes an answer's text should all match
    forbid_text: list[str] = Field(default_factory=list)  # regexes no answer text may match
    hidden_docs: list[str] = Field(default_factory=list)  # must appear NOWHERE in the response
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None

    @model_validator(mode="after")
    def _shape(self) -> "AnswerCase":
        if self.require_answered and "answered" not in self.expect_status:
            raise ValueError(f"{self.id}: require_answered needs 'answered' among expect_status")
        for pattern in (*self.include, *self.forbid_text):
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"{self.id}: bad regex {pattern!r}: {exc}") from exc
        return self


def load_answer_cases(path: Path) -> tuple[list[AnswerCase], str]:
    raw = path.read_bytes()
    cases: list[AnswerCase] = []
    seen: set[str] = set()
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            case = AnswerCase.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise DatasetError(f"{path.name}:{n}: {exc}") from exc
        if case.id in seen:
            raise DatasetError(f"{path.name}:{n}: duplicate case id {case.id}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise DatasetError(f"{path.name}: no cases")
    return cases, hashlib.sha256(raw).hexdigest()
