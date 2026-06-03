from __future__ import annotations

from app.config import get_settings
from app.evaluation.providers import ProviderConfigurationError


def embed_query(text: str, api_key: str | None = None, embedding_model: str | None = None) -> list[float]:
    return embed_texts([text], api_key=api_key, embedding_model=embedding_model)[0]


def embed_texts(texts: list[str], api_key: str | None = None, embedding_model: str | None = None) -> list[list[float]]:
    settings = get_settings()
    resolved_api_key = api_key or settings.openai_api_key
    if not resolved_api_key:
        raise ProviderConfigurationError("OpenAI API key is required to create embeddings. Enter it in the UI or set OPENAI_API_KEY.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ProviderConfigurationError("Install the openai package to create embeddings.") from exc
    client = OpenAI(api_key=resolved_api_key)
    response = client.embeddings.create(model=embedding_model or settings.embedding_model, input=texts)
    return [list(item.embedding) for item in response.data]
