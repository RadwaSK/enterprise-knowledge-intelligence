"""sentence-transformers adapter: CPU only, offline at run time, one model instance per process.

The model is fetched once by `python -m app.embeddings.download` (network). Everything else loads
it from the local cache with `local_files_only=True`, so inference never touches the network.
`torch` and `sentence_transformers` are imported lazily; importing this module is cheap.
"""

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.embeddings.base import (
    EmbedderSpec,
    EmbedderUnavailableError,
    EmbeddingDimensionError,
    EmbeddingError,
)

_REVISION_CHARS = 12
# Only what SentenceTransformer needs to run on PyTorch/CPU (~90 MB). The model repository also
# holds ONNX, OpenVINO, TensorFlow and Rust copies of the weights (> 1 GB) that are never used.
_ALLOWED_FILES = [
    "*.json",
    "*.txt",
    "model.safetensors",
    "1_Pooling/*",
    "2_Normalize/*",
]
_LOCK = threading.Lock()
_INSTANCE: "SentenceTransformerEmbedder | None" = None


def _snapshot_path(model_name: str, cache_dir: Path, *, offline: bool = True) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise EmbedderUnavailableError(
            'embedding dependencies are not installed; run: pip install -e "backend[embeddings]"'
        ) from exc
    try:
        return Path(
            snapshot_download(
                model_name,
                cache_dir=str(cache_dir),
                local_files_only=offline,
                allow_patterns=_ALLOWED_FILES,
            )
        )
    except Exception as exc:  # hub raises several types for "not cached" / network problems
        if offline:
            raise EmbedderUnavailableError(
                f"embedding model {model_name!r} is not downloaded; "
                "run: python -m app.embeddings.download"
            ) from exc
        raise EmbedderUnavailableError(f"could not download {model_name!r}: {exc}") from exc


def download_model(settings: Settings | None = None) -> Path:
    """Fetch the model into the local cache (the only step that needs the network)."""
    settings = settings or get_settings()
    settings.embedding_cache_dir.mkdir(parents=True, exist_ok=True)
    return _snapshot_path(settings.embedding_model, settings.embedding_cache_dir, offline=False)


def resolve_model_id(settings: Settings) -> str:
    """`<model name>@<revision>` from the local cache, without importing torch."""
    path = _snapshot_path(settings.embedding_model, settings.embedding_cache_dir)
    return f"{settings.embedding_model}@{path.name[:_REVISION_CHARS]}"


class SentenceTransformerEmbedder:
    def __init__(self, settings: Settings) -> None:
        path = _snapshot_path(settings.embedding_model, settings.embedding_cache_dir)
        self._model_id = f"{settings.embedding_model}@{path.name[:_REVISION_CHARS]}"
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise EmbedderUnavailableError(
                "embedding dependencies are not installed; "
                'run: pip install -e "backend[embeddings]"'
            ) from exc
        torch.set_num_threads(settings.embedding_threads)
        try:
            self._model: Any = SentenceTransformer(str(path), device="cpu")
        except Exception as exc:
            raise EmbedderUnavailableError(f"could not load {self._model_id}") from exc
        dimension_of = getattr(
            self._model, "get_embedding_dimension", self._model.get_sentence_embedding_dimension
        )
        self._dimension = int(dimension_of())
        if self._dimension != settings.embedding_dimension:
            raise EmbeddingDimensionError(
                f"model produces {self._dimension}-dimensional vectors but "
                f"EMBEDDING_DIMENSION is {settings.embedding_dimension}"
            )
        self._batch_size = settings.embedding_batch_size

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def max_tokens(self) -> int | None:
        value = getattr(self._model, "max_seq_length", None)
        return int(value) if value else None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vectors]

    def token_counts(self, texts: Sequence[str]) -> list[int] | None:
        tokenizer = getattr(self._model, "tokenizer", None)
        if tokenizer is None:
            return None
        encoded = tokenizer(list(texts), add_special_tokens=True, truncation=False)
        return [len(ids) for ids in encoded["input_ids"]]


def get_embedder(settings: Settings | None = None) -> SentenceTransformerEmbedder:
    """The process-wide embedder; the model is loaded once and never duplicated."""
    global _INSTANCE
    settings = settings or get_settings()
    with _LOCK:
        if _INSTANCE is None:
            _INSTANCE = SentenceTransformerEmbedder(settings)
        elif _INSTANCE.model_id != resolve_model_id(settings):
            raise EmbeddingError(
                "an embedding model with a different configuration is already loaded in this "
                "process; only one model instance is allowed"
            )
        return _INSTANCE


def sbert_spec(settings: Settings | None = None) -> EmbedderSpec:
    """Spec for the configured model. Raises EmbedderUnavailableError if it is not downloaded."""
    settings = settings or get_settings()
    return EmbedderSpec(
        resolve_model_id(settings),
        settings.embedding_dimension,
        lambda: get_embedder(settings),
    )
