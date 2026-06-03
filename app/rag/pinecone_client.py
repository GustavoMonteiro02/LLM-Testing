from __future__ import annotations

from app.config import get_settings
from app.evaluation.providers import ProviderConfigurationError


class PineconeClient:
    """Thin wrapper around the current Pinecone Python SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        namespace: str | None = None,
    ) -> None:
        settings = get_settings()
        resolved_api_key = api_key or settings.pinecone_api_key
        resolved_index_name = index_name or settings.pinecone_index_name
        if not resolved_api_key or not resolved_index_name:
            raise ProviderConfigurationError(
                "Pinecone API key and index name are required for vector retrieval. Enter them in the UI or set PINECONE_API_KEY and PINECONE_INDEX_NAME."
            )
        try:
            from pinecone import Pinecone
        except ImportError as exc:
            raise ProviderConfigurationError("Install the pinecone package to use retrieval_mode=vector.") from exc
        self.namespace = namespace or settings.pinecone_namespace
        self.index_name = resolved_index_name
        self.client = Pinecone(api_key=resolved_api_key)
        self.index = self.client.Index(resolved_index_name)

    @property
    def configured(self) -> bool:
        return True

    def query(self, vector: list[float], top_k: int) -> list[dict]:
        response = self.index.query(
            vector=vector,
            top_k=top_k,
            namespace=self.namespace,
            include_metadata=True,
        )
        matches = response.get("matches", []) if isinstance(response, dict) else getattr(response, "matches", [])
        contexts = []
        for match in matches:
            metadata = match.get("metadata", {}) if isinstance(match, dict) else getattr(match, "metadata", {}) or {}
            match_id = match.get("id") if isinstance(match, dict) else getattr(match, "id", "")
            score = match.get("score") if isinstance(match, dict) else getattr(match, "score", 0.0)
            contexts.append(
                {
                    "id": metadata.get("context_id") or metadata.get("id") or match_id,
                    "title": metadata.get("title", ""),
                    "text": metadata.get("text") or metadata.get("chunk_text") or "",
                    "score": score,
                    "metadata": metadata,
                }
            )
        return contexts

    def upsert(self, vectors: list[dict]) -> int:
        if not vectors:
            return 0
        response = self.index.upsert(vectors=vectors, namespace=self.namespace)
        return response.get("upserted_count", len(vectors)) if isinstance(response, dict) else getattr(response, "upserted_count", len(vectors))
