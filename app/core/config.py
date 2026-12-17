"""Uygulama ayarları: ortam değişkenleri veya .env dosyasından okunur (önek: RAG_)."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    data_dir: Path = Path("data")
    table_name: str = "chunks"

    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    chunk_size: int = Field(default=800, gt=0, description="Bir parçadaki en fazla karakter")
    chunk_overlap: int = Field(default=120, ge=0)
    top_k: int = Field(default=4, ge=1, le=20)
    max_upload_mb: int = Field(default=20, gt=0)

    # Boş bırakılırsa LLM yerine extractive (kaynaktan alıntı) mod kullanılır.
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None  # OpenAI uyumlu herhangi bir uç nokta (Groq, Ollama vb.)
    llm_model: str = "gpt-4o-mini"

    api_url: str = "http://localhost:8000"  # Streamlit arayüzünün bağlandığı backend

    @model_validator(mode="after")
    def _check_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap, chunk_size değerinden küçük olmalı")
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
