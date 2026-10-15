"""Replaceable text-generation contract.

The answer pipeline depends only on `TextGenerator`. Any runtime (llama.cpp today; Ollama, a
different GGUF, a stub in tests) plugs in by implementing it. A generator receives a fixed
system prompt and one user message, returns text constrained to a JSON schema, and must bound its
own time and tokens. It never receives tools, and never decides authorization.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol


class GenerationError(Exception):
    """The model ran but did not produce a usable result (timeout, malformed output)."""


class GeneratorUnavailableError(GenerationError):
    """The model or runtime is missing or cannot be loaded."""


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    truncated: bool  # stopped by the token cap or the time limit rather than naturally


class TextGenerator(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def context_tokens(self) -> int: ...

    def count_tokens(self, text: str) -> int: ...

    def generate(
        self,
        *,
        system: str,
        user: str,
        json_schema: Mapping[str, Any],
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        """One bounded, deterministic completion constrained to `json_schema`."""
        ...
