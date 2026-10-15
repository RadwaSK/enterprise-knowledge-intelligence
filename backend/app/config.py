"""Application settings, loaded from environment variables and an optional .env file."""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    data_dir: Path = Field(default=REPO_ROOT / "data")
    storage_dir: Path = Field(default=REPO_ROOT / "storage")
    log_level: str = Field(default="INFO")

    postgres_user: str = "ekip"
    # Local development credential for a loopback-only container; not a secret.
    postgres_password: SecretStr = SecretStr("ekip_dev_password")  # noqa: S105
    postgres_db: str = "ekip"
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5433
    database_url: str | None = None

    # --- embeddings (local, CPU) ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Must equal the width of document_chunks.embedding (vector(384)); checked at startup.
    embedding_dimension: int = Field(default=384, ge=1)
    embedding_batch_size: int = Field(default=16, ge=1, le=256)
    embedding_cache_dir: Path = Field(default=REPO_ROOT / "models")
    embedding_threads: int = Field(default=2, ge=1, le=64)  # torch CPU threads
    embed_on_ingest: bool = False

    # --- hybrid retrieval ---
    retrieval_lexical_depth: int = Field(default=20, ge=1, le=200)
    retrieval_vector_depth: int = Field(default=20, ge=1, le=200)
    retrieval_top_k: int = Field(default=8, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1)
    rrf_lexical_weight: float = Field(default=1.0, ge=0)
    rrf_vector_weight: float = Field(default=1.0, ge=0)
    retrieval_max_query_chars: int = Field(default=1000, ge=10, le=10000)
    # Table-aware context: add a table/field-list chunk next to a retrieved prose chunk.
    retrieval_context_max: int = Field(default=4, ge=0, le=20)  # 0 disables

    # --- local generation (llama.cpp, CPU only, quantized GGUF) ---
    generation_model_repo: str = "Qwen/Qwen3-1.7B-GGUF"  # official, Apache-2.0, ungated
    generation_model_file: str = "Qwen3-1.7B-Q8_0.gguf"
    # Pinned so a re-download cannot silently change the model. Empty = latest main.
    generation_model_revision: str = "90862c4b9d2787eaed51d12237eafdfe7c5f6077"
    generation_context_tokens: int = Field(default=4096, ge=512, le=16384)  # hard prompt+output cap
    generation_max_new_tokens: int = Field(default=450, ge=16, le=2048)
    generation_threads: int = Field(default=4, ge=1, le=64)
    generation_timeout_seconds: float = Field(default=240.0, gt=0, le=3600)
    generation_temperature: float = Field(default=0.0, ge=0, le=2)
    generation_seed: int = 7
    # Evidence budget: chunks sent to the model, and characters kept per chunk.
    answer_max_evidence_chunks: int = Field(default=6, ge=1, le=20)
    answer_max_chunk_chars: int = Field(default=1400, ge=100, le=6000)

    def sqlalchemy_url(self, database: str | None = None) -> URL:
        """Database URL; `database` overrides the database name (used for the test database)."""
        if self.database_url:
            url = make_url(self.database_url)
        else:
            url = URL.create(
                "postgresql+psycopg",
                username=self.postgres_user,
                password=self.postgres_password.get_secret_value(),
                host=self.postgres_host,
                port=self.postgres_port,
                database=self.postgres_db,
            )
        return url.set(database=database) if database else url


def get_settings() -> Settings:
    return Settings()
