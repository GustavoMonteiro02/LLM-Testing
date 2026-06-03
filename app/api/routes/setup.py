from __future__ import annotations

import uuid
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.evaluation.providers import ProviderConfigurationError
from app.evaluation.schemas import (
    EvaluationRunRequest,
    PreflightCheck,
    PreflightResponse,
    RagDocumentSaveRequest,
    RagIngestRequest,
    RagIngestResponse,
    RagRetrievalPreviewRequest,
)
from app.rag.embeddings import embed_texts
from app.rag.ingest import chunk_document
from app.rag.pinecone_client import PineconeClient

router = APIRouter()


@router.post("/setup/preflight", response_model=PreflightResponse)
def preflight(request: EvaluationRunRequest) -> PreflightResponse:
    checks = [
        _provider_check(request),
        _retrieval_check(request),
        _langsmith_check(request),
        _sandbox_check(request),
    ]
    next_steps = [check.detail for check in checks if check.status == "blocked"]
    return PreflightResponse(
        ready=not any(check.status == "blocked" for check in checks),
        checks=checks,
        next_steps=next_steps,
    )


@router.post("/rag/ingest", response_model=RagIngestResponse)
def ingest_rag_documents(request: RagIngestRequest) -> RagIngestResponse:
    if not request.documents:
        raise HTTPException(status_code=400, detail="At least one document is required.")
    try:
        chunks = []
        for document in request.documents:
            for index, chunk in enumerate(chunk_document(document.text, request.chunk_size, request.chunk_overlap)):
                chunks.append(
                    {
                        "id": f"{document.source}-{uuid.uuid4()}",
                        "title": document.title,
                        "text": chunk,
                        "source": document.source,
                        "chunk_index": index,
                    }
                )
        vectors = embed_texts(
            [chunk["text"] for chunk in chunks],
            api_key=request.provider_api_key,
            embedding_model=request.embedding_model,
        )
        pinecone = PineconeClient(
            api_key=request.pinecone_api_key,
            index_name=request.pinecone_index_name,
            namespace=request.pinecone_namespace,
        )
        upserted = pinecone.upsert(
            [
                {
                    "id": chunk["id"],
                    "values": vector,
                    "metadata": {
                        "context_id": chunk["id"],
                        "title": chunk["title"],
                        "text": chunk["text"],
                        "source": chunk["source"],
                        "chunk_index": chunk["chunk_index"],
                    },
                }
                for chunk, vector in zip(chunks, vectors)
            ]
        )
    except ProviderConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return RagIngestResponse(
        documents=len(request.documents),
        chunks=upserted,
        index_name=request.pinecone_index_name or get_settings().pinecone_index_name or "",
        namespace=request.pinecone_namespace or get_settings().pinecone_namespace,
    )


@router.get("/rag/documents")
def list_rag_documents() -> dict:
    docs_dir = _rag_docs_dir()
    documents = []
    for path in sorted(docs_dir.glob("*.md")) + sorted(docs_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        documents.append(
            {
                "title": path.stem,
                "source": str(path),
                "characters": len(text),
                "chunks": len(chunk_document(text)),
                "preview": text[:240],
                "text": text,
            }
        )
    return {"documents": documents}


@router.post("/rag/documents")
def save_rag_document(request: RagDocumentSaveRequest) -> dict:
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Document text is required.")
    docs_dir = _rag_docs_dir()
    safe_title = _safe_file_stem(request.title or "rag_document")
    path = docs_dir / f"{safe_title}.md"
    path.write_text(request.text, encoding="utf-8")
    return {
        "title": safe_title,
        "source": request.source,
        "path": str(path),
        "characters": len(request.text),
        "chunks": len(chunk_document(request.text)),
    }


@router.post("/rag/retrieval-preview")
def preview_rag_retrieval(request: RagRetrievalPreviewRequest) -> dict:
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query is required.")
    contexts = []
    query_terms = set(re.findall(r"[a-zA-Z0-9]+", request.query.lower()))
    for path in sorted(_rag_docs_dir().glob("*.*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8")
        for index, chunk in enumerate(chunk_document(text)):
            chunk_terms = set(re.findall(r"[a-zA-Z0-9]+", chunk.lower()))
            overlap = len(query_terms & chunk_terms)
            if overlap:
                contexts.append(
                    {
                        "id": f"{path.stem}-{index}",
                        "title": path.stem,
                        "source": str(path),
                        "chunk_index": index,
                        "score": round(overlap / max(1, len(query_terms)), 3),
                        "text": chunk,
                    }
                )
    contexts.sort(key=lambda item: item["score"], reverse=True)
    return {"query": request.query, "contexts": contexts[: request.top_k]}


def _rag_docs_dir() -> Path:
    docs_dir = get_settings().reports_dir / "rag_documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    return docs_dir


def _safe_file_stem(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_") or "rag_document"


def _provider_check(request: EvaluationRunRequest) -> PreflightCheck:
    if request.evaluation_type == "guardrails":
        return PreflightCheck(
            name="Provider",
            status="ready",
            detail="Guardrails evaluation uses local policy checks; no provider key is required.",
        )
    if request.evaluation_type == "agent_tool_use" and request.use_mock_tools:
        return PreflightCheck(
            name="Provider",
            status="warning",
            detail="Mock tool answers are enabled; provider calls are skipped for this run.",
        )

    settings = get_settings()
    has_key = bool(request.provider_api_key)
    if request.model_provider == "openai":
        has_key = has_key or bool(settings.openai_api_key)
        detail = "OpenAI key found." if has_key else "Enter an OpenAI API key in the UI or set OPENAI_API_KEY."
    elif request.model_provider == "anthropic":
        has_key = has_key or bool(settings.anthropic_api_key)
        detail = "Anthropic key found." if has_key else "Enter an Anthropic API key in the UI or set ANTHROPIC_API_KEY."
    else:
        has_key = has_key or bool(settings.openai_api_key)
        has_endpoint = bool(request.azure_openai_endpoint or settings.azure_openai_endpoint)
        detail = (
            "Azure OpenAI key and endpoint found."
            if has_key and has_endpoint
            else "Enter Azure OpenAI key and endpoint in the UI or configure OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT."
        )
        has_key = has_key and has_endpoint
    return PreflightCheck(name="Provider", status="ready" if has_key else "blocked", detail=detail)


def _retrieval_check(request: EvaluationRunRequest) -> PreflightCheck:
    settings = get_settings()
    if request.evaluation_type != "rag":
        return PreflightCheck(name="Retrieval", status="ready", detail="Not needed for this evaluation type.")
    if request.use_mock_retriever:
        return PreflightCheck(name="Retrieval", status="warning", detail="Mock retriever enabled; Pinecone is not required for this run.")
    has_pinecone = bool((request.pinecone_api_key or settings.pinecone_api_key) and (request.pinecone_index_name or settings.pinecone_index_name))
    detail = "Pinecone key and index found." if has_pinecone else "Enter Pinecone key and index, or enable mock retriever."
    return PreflightCheck(name="Retrieval", status="ready" if has_pinecone else "blocked", detail=detail)


def _langsmith_check(request: EvaluationRunRequest) -> PreflightCheck:
    settings = get_settings()
    if request.langsmith_api_key or settings.langchain_api_key:
        return PreflightCheck(name="Tracing", status="ready", detail="LangSmith tracing can be enabled for this run.")
    return PreflightCheck(name="Tracing", status="warning", detail="LangSmith is optional; add a key to trace runs and cases.")


def _sandbox_check(request: EvaluationRunRequest) -> PreflightCheck:
    if request.use_mock_retriever or request.use_mock_tools:
        return PreflightCheck(name="Sandbox", status="warning", detail="One or more mock sandbox options are enabled.")
    return PreflightCheck(name="Sandbox", status="ready", detail="No mock sandbox options enabled.")
