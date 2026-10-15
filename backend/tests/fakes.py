"""Deterministic test doubles. The fake embedder exercises plumbing only (status transitions,
batching, SQL, fusion); it says nothing about semantic quality, which is checked separately with
the real model (tests/test_real_embeddings.py)."""

import hashlib
import math
import re
from collections.abc import Sequence

from app.embeddings.base import EmbedderSpec, EmbedderUnavailableError

_WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Hashed bag-of-words vectors: texts sharing words are close. Unit length, 384-d."""

    def __init__(
        self,
        model_id: str = "fake-embedder@v1",
        dimension: int = 384,
        *,
        fail_when_text_contains: str | None = None,
        max_tokens: int | None = None,
        wrong_width: bool = False,
    ) -> None:
        self._model_id = model_id
        self._dimension = dimension
        self._fail_marker = fail_when_text_contains
        self._max_tokens = max_tokens
        self._wrong_width = wrong_width
        self.batches: list[int] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def max_tokens(self) -> int | None:
        return self._max_tokens

    def token_counts(self, texts: Sequence[str]) -> list[int] | None:
        return [len(_WORD.findall(t.lower())) for t in texts]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.batches.append(len(texts))
        if self._fail_marker and any(self._fail_marker in t for t in texts):
            raise RuntimeError("simulated model failure")
        width = 3 if self._wrong_width else self._dimension
        return [self._vector(t, width) for t in texts]

    @staticmethod
    def _vector(text: str, width: int) -> list[float]:
        vec = [0.0] * width
        for word in _WORD.findall(text.lower()):
            digest = hashlib.md5(word.encode(), usedforsecurity=False).digest()
            index = int.from_bytes(digest[:4], "big") % width
            vec[index] += 1.0 if digest[4] % 2 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]


class CountingFactory:
    """EmbedderSpec factory that records how often the 'model' was loaded."""

    def __init__(self, embedder: FakeEmbedder) -> None:
        self.embedder = embedder
        self.loads = 0

    def spec(self) -> EmbedderSpec:
        def factory() -> FakeEmbedder:
            self.loads += 1
            return self.embedder

        return EmbedderSpec(self.embedder.model_id, self.embedder.dimension, factory)


def unavailable_spec(model_id: str = "fake-embedder@v1") -> EmbedderSpec:
    def factory() -> FakeEmbedder:
        raise EmbedderUnavailableError("model is not downloaded")

    return EmbedderSpec(model_id, 384, factory)
