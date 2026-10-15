"""llama.cpp adapter: CPU only, quantized GGUF, one model instance, one request at a time.

`llama_cpp` is imported lazily. The GGUF file is fetched once by
`python -m app.generation.download` (network); loading is always from the local cache.
Output is constrained to a JSON schema with a grammar, so the answer is parseable by construction
- parseable is not the same as true; the validators in `app.answering` decide that.
"""

import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.generation.base import (
    GenerationError,
    GenerationResult,
    GeneratorUnavailableError,
)

_LOCK = threading.Lock()  # a single in-flight generation per process
_INSTANCE: "LlamaCppGenerator | None" = None
_REVISION_CHARS = 12


def model_path(settings: Settings) -> Path:
    """Where the GGUF lives in the local cache (does not check that it exists)."""
    repo_dir = "models--" + settings.generation_model_repo.replace("/", "--")
    snapshots = settings.embedding_cache_dir / repo_dir / "snapshots"
    if settings.generation_model_revision:
        return snapshots / settings.generation_model_revision / settings.generation_model_file
    candidates = (
        sorted(snapshots.glob(f"*/{settings.generation_model_file}")) if snapshots.exists() else []
    )
    return candidates[-1] if candidates else snapshots / "missing" / settings.generation_model_file


def download_model(settings: Settings | None = None) -> Path:
    """Fetch exactly one GGUF file (the only step that needs the network)."""
    settings = settings or get_settings()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise GeneratorUnavailableError("huggingface_hub is not installed") from exc
    settings.embedding_cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        return Path(
            hf_hub_download(
                settings.generation_model_repo,
                settings.generation_model_file,
                revision=settings.generation_model_revision or None,
                cache_dir=str(settings.embedding_cache_dir),
            )
        )
    except Exception as exc:
        raise GeneratorUnavailableError(f"could not download the generation model: {exc}") from exc


class LlamaCppGenerator:
    def __init__(self, settings: Settings) -> None:
        path = model_path(settings)
        if not path.exists():
            raise GeneratorUnavailableError(
                "generation model is not downloaded; run: python -m app.generation.download"
            )
        try:
            from llama_cpp import Llama
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise GeneratorUnavailableError(
                "generation dependencies are not installed; "
                'run: pip install -e "backend[generation]"'
            ) from exc
        try:
            self._llm: Any = Llama(
                model_path=str(path),
                n_ctx=settings.generation_context_tokens,
                n_threads=settings.generation_threads,
                n_batch=256,
                seed=settings.generation_seed,
                verbose=False,
                use_mmap=True,
            )
        except Exception as exc:
            raise GeneratorUnavailableError(
                f"could not load {settings.generation_model_file}"
            ) from exc
        revision = path.parent.name[:_REVISION_CHARS]
        self._model_id = (
            f"{settings.generation_model_repo}/{settings.generation_model_file}@{revision}"
        )
        self._ctx = settings.generation_context_tokens
        self._max_new = settings.generation_max_new_tokens
        self._timeout = settings.generation_timeout_seconds
        self._temperature = settings.generation_temperature

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def context_tokens(self) -> int:
        return self._ctx

    def count_tokens(self, text: str) -> int:
        return len(self._llm.tokenize(text.encode("utf-8"), add_bos=False, special=False))

    def generate(
        self,
        *,
        system: str,
        user: str,
        json_schema: Mapping[str, Any],
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        budget = min(max_new_tokens or self._max_new, self._max_new)
        # Qwen3's "/no_think" soft switch turns off the long reasoning preamble.
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"{user}\n\n/no_think"},
        ]
        prompt_tokens = sum(self.count_tokens(m["content"]) for m in messages) + 32
        if prompt_tokens + budget > self._ctx:
            raise GenerationError("prompt does not fit in the configured context window")
        started = time.perf_counter()
        parts: list[str] = []
        completion = 0
        truncated = False
        with _LOCK:
            try:
                stream = self._llm.create_chat_completion(
                    messages=messages,
                    max_tokens=budget,
                    temperature=self._temperature,
                    response_format={"type": "json_object", "schema": dict(json_schema)},
                    stream=True,
                )
                for chunk in stream:
                    choice = chunk["choices"][0]
                    piece = choice.get("delta", {}).get("content")
                    if piece:
                        parts.append(piece)
                        completion += 1
                    if choice.get("finish_reason") == "length":
                        truncated = True
                    if time.perf_counter() - started > self._timeout:
                        truncated = True
                        break
            except Exception as exc:
                raise GenerationError("the model failed while generating") from exc
        return GenerationResult(
            text="".join(parts),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion,
            seconds=time.perf_counter() - started,
            truncated=truncated,
        )


def get_generator(settings: Settings | None = None) -> LlamaCppGenerator:
    """The process-wide generator; the model is loaded once and never duplicated."""
    global _INSTANCE
    settings = settings or get_settings()
    with _LOCK:
        if _INSTANCE is None:
            _INSTANCE = LlamaCppGenerator(settings)
        return _INSTANCE
