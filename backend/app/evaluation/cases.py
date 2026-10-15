"""Evaluation case schema and loader (strictly validated; `evaluation/cases.jsonl`)."""

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Outcome = Literal[
    "relevant_evidence",
    "insufficient_evidence",
    "conflict",
    "no_reliable_evidence",
    "no_authorized_evidence",
]
Role = Literal["authoritative", "historical", "low_trust"]
Split = Literal["tune", "heldout", "heldout2", "heldout3", "fixed"]
Family = Literal[
    "authority",
    "related",
    "numeric",
    "sla",
    "authorization",
    "injection",
    "historical",
    "irrelevant",
    "regression",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Ref(_Strict):
    """A reference to evidence: document, optionally version, role and chunk ordinal."""

    doc: str
    version: str | None = None
    role: Role | None = None
    chunk: int | None = None


class Expect(_Strict):
    outcome: list[Outcome] = Field(default_factory=list)
    intent: Literal["current", "historical"] | None = None
    target_date: date | None = None
    include: list[Ref] = Field(default_factory=list)  # must be among the evidence items
    exclude: list[Ref] = Field(default_factory=list)  # must NOT be among them
    forbid_role: list[Ref] = Field(default_factory=list)  # must not hold this role
    contains: list[str] = Field(default_factory=list)  # phrases that must appear in the evidence
    forbid_text: list[str] = Field(default_factory=list)  # phrases that must never appear
    denied: bool = False  # the identity must be rejected


class Case(_Strict):
    id: str
    type: Literal["retrieval", "identity", "scenario"]
    family: Family
    split: Split
    user: str | None = None
    question: str | None = None
    expect: Expect | None = None
    critical: bool = True
    tags: list[str] = Field(default_factory=list)
    mode: Literal["current", "historical"] | None = None
    as_of: date | None = None
    notes: str | None = None
    scenario: Literal["noninterference", "conflict"] | None = None
    users: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _shape(self) -> "Case":
        if self.type in ("retrieval", "identity"):
            if not (self.user and self.question and self.expect):
                raise ValueError(f"{self.id}: needs user, question and expect")
            if self.type == "retrieval" and not (self.expect.outcome):
                raise ValueError(f"{self.id}: a retrieval case must state acceptable outcomes")
            if self.type == "identity" and not self.expect.denied:
                raise ValueError(f"{self.id}: an identity case must expect denial")
        else:
            if self.scenario is None:
                raise ValueError(f"{self.id}: a scenario case needs a scenario name")
            if self.scenario == "noninterference" and not (self.users and self.questions):
                raise ValueError(f"{self.id}: noninterference needs users and questions")
            if self.scenario == "conflict" and not (self.user and self.question and self.expect):
                raise ValueError(f"{self.id}: conflict needs user, question and expect")
        return self


class DatasetError(ValueError):
    """The dataset file is malformed (line number and ids only, never question text)."""


def load_cases(path: Path) -> tuple[list[Case], str]:
    """Parse and validate the dataset; returns (cases, SHA-256 of the file)."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DatasetError(f"cannot read {path.name}") from exc
    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = Case.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise DatasetError(f"{path.name} line {lineno}: {type(exc).__name__}") from exc
        if case.id in seen:
            raise DatasetError(f"{path.name} line {lineno}: duplicate id {case.id}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise DatasetError(f"{path.name}: no cases")
    return cases, hashlib.sha256(raw).hexdigest()
