from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "LLM Evaluation & Guardrails Lab"
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    gemini_api_key: Optional[str] = None
    langchain_api_key: Optional[str] = None
    langchain_tracing_v2: bool = True
    langchain_project: str = "llm-evaluation-guardrails-lab"
    database_url: str = "sqlite:///./llm_eval_lab.db"
    pinecone_api_key: Optional[str] = None
    pinecone_index_name: Optional[str] = None
    pinecone_namespace: Optional[str] = None
    embedding_model: str = "text-embedding-3-small"
    azure_openai_endpoint: Optional[str] = None
    azure_openai_api_version: str = "2025-04-01-preview"
    datasets_dir: Path = Path("datasets")
    reports_dir: Path = Path("reports")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()
