"""Application configuration, loaded from environment / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

ALLOWED_EXTENSIONS = ("pdf", "docx", "txt", "md")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "RagBot"

    # Storage
    data_dir: Path = BASE_DIR / "data"

    # Uploads / limits
    max_upload_mb: int = 25
    max_query_chars: int = 2000
    max_answer_chars: int = 8000

    # Chunking
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 150

    # Embeddings (Granite English R2: 8192-token context, 768 dims, ~300 MB)
    embedding_model: str = "ibm-granite/granite-embedding-english-r2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 8
    embedding_trust_remote_code: bool = False

    # Vector store
    chroma_collection: str = "sources"

    # Reranker
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_device: str = "cpu"
    retrieve_top_k: int = 20
    rerank_top_k: int = 5

    # OpenRouter LLM
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_main_model: str = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_utility_model: str = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_app_url: str = "http://localhost:8000"
    openrouter_app_title: str = "RagBot"
    llm_timeout_seconds: float = 60.0
    llm_utility_max_tokens: int = 400
    llm_answer_max_tokens: int = 1500

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.upload_dir, self.chroma_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
