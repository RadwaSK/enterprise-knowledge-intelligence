"""Embedder contract shared by the embedding job and the retriever. No torch import here."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol


class EmbeddingError(Exception):
    """Base class for embedding failures."""


class EmbedderUnavailableError(EmbeddingError):
    """The model is not installed/downloaded or cannot be loaded."""


class EmbeddingDimensionError(EmbeddingError):
    """Vector width does not match the database column; nothing is written."""


class EmbeddingBusyError(EmbeddingError):
    """Another embedding run holds the lock."""


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One unit-length vector per text, computed locally."""
        ...

    def token_counts(self, texts: Sequence[str]) -> list[int] | None:
        """Token counts per text (for truncation reporting), or None if unavailable."""
        ...

    @property
    def max_tokens(self) -> int | None: ...


@dataclass(frozen=True)
class EmbedderSpec:
    """What the job and retriever need to know *before* loading a model.

    `model_id` is the value stored in `document_chunks.embedding_model`; vectors are only ever
    compared when this string is identical. `factory` loads the (process-wide single) model on
    first use, so runs with nothing to embed never touch it.
    """

    model_id: str
    dimension: int
    factory: Callable[[], Embedder]


def spec_for(embedder: Embedder) -> EmbedderSpec:
    return EmbedderSpec(embedder.model_id, embedder.dimension, lambda: embedder)


def vector_literal(vector: Sequence[float]) -> str:
    """pgvector text form, e.g. '[0.1,0.2]' (used with CAST(:v AS vector))."""
    return "[" + ",".join(format(float(x), ".8g") for x in vector) + "]"
