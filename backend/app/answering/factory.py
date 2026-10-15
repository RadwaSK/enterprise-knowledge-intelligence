"""Compose the default pipeline: real retrieval + the configured local generator."""

from collections.abc import Callable

from sqlalchemy import Engine

from app.access.identity import IdentityDirectory
from app.answering.pipeline import AnswerPipeline
from app.config import Settings
from app.embeddings.base import EmbedderSpec, EmbeddingError
from app.embeddings.sbert import sbert_spec
from app.evidence.service import EvidenceFinder
from app.generation.base import TextGenerator
from app.generation.llamacpp import get_generator
from app.retrieval.service import HybridRetriever


def build_pipeline(
    settings: Settings,
    engine: Engine,
    *,
    generator: Callable[[], TextGenerator] | None = None,
    embedder_spec: EmbedderSpec | None = None,
    require_semantic: bool = False,
) -> AnswerPipeline:
    spec = embedder_spec
    if spec is None:
        try:
            spec = sbert_spec(settings)
        except EmbeddingError:
            spec = None  # lexical-only; the diagnostics say so
    retriever = HybridRetriever(
        engine,
        IdentityDirectory.from_data_dir(settings.data_dir),
        settings,
        spec,
        require_semantic=require_semantic,
    )
    return AnswerPipeline(
        EvidenceFinder(retriever),
        generator or (lambda: get_generator(settings)),
        settings,
    )
