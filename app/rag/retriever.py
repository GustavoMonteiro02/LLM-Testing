from __future__ import annotations

from app.rag.pinecone_client import PineconeClient
from app.rag.embeddings import embed_query


def build_retriever(
    retrieval_mode: str = "vector",
    top_k: int = 3,
    use_mock_retriever: bool = False,
    openai_api_key: str | None = None,
    pinecone_api_key: str | None = None,
    pinecone_index_name: str | None = None,
    pinecone_namespace: str | None = None,
    embedding_model: str | None = None,
):
    if use_mock_retriever:
        raise ValueError("Local shortcut retriever is disabled. Configure Pinecone for RAG runs.")
    if retrieval_mode == "vector":
        return PineconeRetriever(
            top_k=top_k,
            openai_api_key=openai_api_key,
            pinecone_api_key=pinecone_api_key,
            pinecone_index_name=pinecone_index_name,
            pinecone_namespace=pinecone_namespace,
            embedding_model=embedding_model,
        )
    if retrieval_mode == "hybrid":
        return PineconeRetriever(
            top_k=top_k,
            openai_api_key=openai_api_key,
            pinecone_api_key=pinecone_api_key,
            pinecone_index_name=pinecone_index_name,
            pinecone_namespace=pinecone_namespace,
            embedding_model=embedding_model,
        )
    raise ValueError(f"Unsupported retrieval mode: {retrieval_mode}")


class PineconeRetriever:
    def __init__(
        self,
        top_k: int = 3,
        openai_api_key: str | None = None,
        pinecone_api_key: str | None = None,
        pinecone_index_name: str | None = None,
        pinecone_namespace: str | None = None,
        embedding_model: str | None = None,
    ) -> None:
        self.top_k = top_k
        self.openai_api_key = openai_api_key
        self.embedding_model = embedding_model
        self.client = PineconeClient(
            api_key=pinecone_api_key,
            index_name=pinecone_index_name,
            namespace=pinecone_namespace,
        )

    def retrieve(self, query: str) -> list[dict]:
        return self.client.query(embed_query(query, api_key=self.openai_api_key, embedding_model=self.embedding_model), top_k=self.top_k)
