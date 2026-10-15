"""Request/response contracts for the HTTP API (validated server-side; browser not trusted)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.answering.schemas import AnswerResult

MAX_MESSAGE_CHARS = 1000
MAX_HISTORY_TURNS = 6


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    """`history` is only used to disambiguate a follow-up. Nothing in it carries permissions,
    evidence or citations; the server re-authorizes and re-retrieves for every message."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)


class ChatResponse(BaseModel):
    request_id: str
    result: AnswerResult


class IdentityOut(BaseModel):
    user_id: str
    display_name: str
    department: str
    roles: list[str]


class IdentitiesOut(BaseModel):
    notice: str
    identities: list[IdentityOut]


class CitationPreview(BaseModel):
    citation_id: str
    document_id: str
    version: str
    title: str
    section: str | None
    source_status: str
    lifecycle_state: str
    effective_date: str
    classification: str
    text: str
    note: str


class ReadyOut(BaseModel):
    database: bool
    embedding_model: bool
    generation_model: bool
    ready: bool


class ErrorOut(BaseModel):
    error: str
    request_id: str | None = None
