"""Typed contracts for the answer pipeline.

`ModelOutput` is what the generator may return (schema-constrained). `AnswerResult` is the only
thing the rest of the system (CLI, API, UI) receives; it contains nothing the caller could not
already read.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

AnswerStatus = Literal[
    "answered",
    "insufficient_evidence",
    "conflict",
    "permission_safe_refusal",
    "review_required",
    "system_unavailable",
]


class ModelClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(max_length=8)
    quote: str = Field(max_length=400)
    statement: str = Field(max_length=500)


class ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    can_answer: bool
    claims: list[ModelClaim] = Field(default_factory=list, max_length=5)


def output_schema(evidence_ids: list[str]) -> dict[str, Any]:
    """JSON schema handed to the grammar-constrained generator (ids limited to this request).

    Either {"can_answer": false} or {"can_answer": true, "claims": [1..3 claims]}: a model that
    says it can answer cannot satisfy the grammar with an empty claim list.
    """
    claim = {
        "type": "object",
        "properties": {
            "evidence_id": {"type": "string", "enum": evidence_ids},
            "quote": {"type": "string", "maxLength": 320},
            "statement": {"type": "string", "maxLength": 420},
        },
        "required": ["evidence_id", "quote", "statement"],
        "additionalProperties": False,
    }
    return {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "can_answer": {"const": True},
                    "claims": {"type": "array", "minItems": 1, "maxItems": 3, "items": claim},
                },
                "required": ["can_answer", "claims"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"can_answer": {"const": False}},
                "required": ["can_answer"],
                "additionalProperties": False,
            },
        ]
    }


class AnswerCitation(BaseModel):
    marker: int
    citation_id: str
    document_id: str
    version: str
    title: str
    section: str | None
    authority: str  # authoritative | historical
    effective_date: str
    source_status: str


class VerifiedClaim(BaseModel):
    statement: str
    quote: str
    citation_marker: int


class ReviewInfo(BaseModel):
    recommended: bool = False
    reasons: list[str] = Field(default_factory=list)


class AnswerDiagnostics(BaseModel):
    evidence_outcome: str
    evidence_outcome_reasons: list[str]
    intent_mode: str
    target_date: str | None
    model_id: str | None = None
    evidence_sent: int = 0
    evidence_withheld: dict[str, int] = Field(default_factory=dict)  # reason code -> count
    claim_failures: list[str] = Field(default_factory=list)  # reason codes only
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    timings_ms: dict[str, int] = Field(default_factory=dict)
    retrieval: dict[str, Any] = Field(default_factory=dict)
    failed_component: str | None = None
    answer_path: str = "model"  # "model" or "extractive_absence" (verbatim 'not specified' quote)


class AnswerResult(BaseModel):
    status: AnswerStatus
    message: str  # always safe to show; for `answered` it is the verified answer text
    claims: list[VerifiedClaim] = Field(default_factory=list)
    citations: list[AnswerCitation] = Field(default_factory=list)
    review: ReviewInfo = Field(default_factory=ReviewInfo)
    evidence: list[dict[str, Any]] = Field(default_factory=list)  # permitted evidence, for display
    diagnostics: AnswerDiagnostics | None = None

    @property
    def answered(self) -> bool:
        return self.status == "answered"
