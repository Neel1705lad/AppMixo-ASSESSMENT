"""Application configuration powered by Pydantic Settings."""

from pathlib import Path
from typing import Optional
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    """Runtime configuration settings loaded from environment or .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General Application
    app_name: str = Field(default="Kubernetes Documentation RAG", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    debug: bool = Field(default=True, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Google Gemini Embeddings
    google_api_key: Optional[SecretStr] = Field(default=None, alias="GOOGLE_API_KEY")
    google_embedding_model: str = Field(
        default="gemini-embedding-2-preview",
        alias="GOOGLE_EMBEDDING_MODEL",
    )
    google_embedding_dimension: int = Field(default=3072, alias="GOOGLE_EMBEDDING_DIMENSION")
    google_embedding_query_task: str = Field(
        default="QUESTION_ANSWERING",
        alias="GOOGLE_EMBEDDING_QUERY_TASK",
    )
    google_embedding_max_retries: int = Field(
        default=3,
        alias="GOOGLE_EMBEDDING_MAX_RETRIES",
    )

    # Pinecone vector database
    pinecone_api_key: Optional[SecretStr] = Field(default=None, alias="PINECONE_API_KEY")
    pinecone_index_name: str = Field(default="kubernetes-docs", alias="PINECONE_INDEX_NAME")
    pinecone_namespace: str = Field(default="kubernetes-v1-33", alias="PINECONE_NAMESPACE")
    pinecone_cloud: str = Field(default="aws", alias="PINECONE_CLOUD")
    pinecone_region: str = Field(default="us-east-1", alias="PINECONE_REGION")
    pinecone_manifest_path: Path = Field(
        default=PROJECT_ROOT / "data" / "pinecone_manifest.json",
        alias="PINECONE_MANIFEST_PATH",
    )
    pinecone_batch_size: int = Field(default=100, alias="PINECONE_BATCH_SIZE")

    # Groq LLM Configuration
    groq_api_key: Optional[SecretStr] = Field(default=None, alias="GROQ_API_KEY")
    llm_model: str = Field(default="qwen/qwen3.8-27b", alias="GROQ_MODEL")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_timeout: int = Field(default=30, alias="LLM_TIMEOUT")

    # Chunking & Retrieval Parameters
    chunk_size: int = Field(default=1400, alias="CHUNK_SIZE")
    top_k: int = Field(default=5, alias="TOP_K")
    min_score: float = Field(default=0.70, alias="MIN_SCORE")

    # Scraper & Network Parameters
    request_timeout: int = Field(default=20, alias="REQUEST_TIMEOUT")
    scraper_delay: float = Field(default=1.5, alias="SCRAPER_DELAY")
    max_retries: int = Field(default=3, alias="MAX_RETRIES")
    user_agent: str = Field(
        default="KubernetesDocsRAG-Bot/1.0 (Assessment; +https://github.com/Neel1705lad/AppMixo-ASSESSMENT)",
        alias="USER_AGENT",
    )

    # Paths anchored to project root
    raw_data_dir: Path = Field(default=PROJECT_ROOT / "data" / "raw")
    parsed_data_dir: Path = Field(default=PROJECT_ROOT / "data" / "parsed")
    urls_file: Path = Field(default=PROJECT_ROOT / "urls.txt")

    @field_validator("google_embedding_dimension")
    @classmethod
    def validate_embedding_dimension(cls, value: int) -> int:
        if value not in {768, 1536, 3072}:
            raise ValueError("Google Gemini Embedding 2 dimensions must be 768, 1536, or 3072")
        return value

    @field_validator("pinecone_namespace")
    @classmethod
    def validate_pinecone_namespace(cls, value: str) -> str:
        if not value or len(value) > 64:
            raise ValueError("PINECONE_NAMESPACE must contain 1 to 64 characters")
        return value


# Singleton instance helper
_settings_instance: Optional[Settings] = None


def get_settings() -> Settings:
    """Retrieve or initialize the global application settings."""
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
    return _settings_instance
