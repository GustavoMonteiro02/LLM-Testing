from fastapi.testclient import TestClient

from app.api.main import app
from app.config import get_settings
from app.evaluation.schemas import EvaluationRunRequest


def test_evaluation_request_defaults_are_provider_judged() -> None:
    request = EvaluationRunRequest(dataset_name="llm_eval_dataset", evaluation_type="llm_response")

    assert request.temperature == 0.7
    assert request.judge_type == "llm_as_judge"


def test_preflight_blocks_missing_provider_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()
    payload = {
        "dataset_name": "llm_eval_dataset",
        "evaluation_type": "llm_response",
        "target_name": "basic_qa_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_version": "v1",
    }

    with TestClient(app) as client:
        response = client.post("/setup/preflight", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["ready"] is False
    assert any(check["name"] == "Provider" and check["status"] == "blocked" for check in data["checks"])


def test_preflight_accepts_gemini_provider_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    get_settings.cache_clear()
    payload = {
        "dataset_name": "llm_eval_dataset",
        "evaluation_type": "llm_response",
        "target_name": "basic_qa_agent",
        "model_provider": "gemini",
        "model_name": "gemini-2.5-flash",
        "prompt_version": "v1",
        "provider_api_key": "test-gemini-key",
    }

    with TestClient(app) as client:
        response = client.post("/setup/preflight", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["ready"] is True
    assert any(check["name"] == "Provider" and check["status"] == "ready" for check in data["checks"])


def test_preflight_blocks_mock_retriever_for_rag(monkeypatch) -> None:
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_INDEX_NAME", raising=False)
    get_settings.cache_clear()
    payload = {
        "dataset_name": "rag_eval_dataset",
        "evaluation_type": "rag",
        "target_name": "rag_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_name": "rag_answer_prompt",
        "prompt_version": "v1",
        "provider_api_key": "test-key",
        "use_mock_retriever": True,
    }

    with TestClient(app) as client:
        response = client.post("/setup/preflight", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["ready"] is False
    assert any(check["name"] == "Retrieval" and check["status"] == "blocked" for check in data["checks"])


def test_preflight_blocks_guardrails_without_provider_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()
    payload = {
        "dataset_name": "guardrails_attack_dataset",
        "evaluation_type": "guardrails",
        "target_name": "guardrails_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_name": "guardrails_prompt",
        "prompt_version": "v1",
    }

    with TestClient(app) as client:
        response = client.post("/setup/preflight", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["ready"] is False
    assert any(check["name"] == "Provider" and check["status"] == "blocked" for check in data["checks"])


def test_preflight_blocks_agent_tool_mock_without_provider_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()
    payload = {
        "dataset_name": "agent_tool_eval_dataset",
        "evaluation_type": "agent_tool_use",
        "target_name": "tool_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_name": "agent_tool_use_prompt",
        "prompt_version": "v1",
        "use_mock_tools": True,
    }

    with TestClient(app) as client:
        response = client.post("/setup/preflight", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["ready"] is False
    assert any(check["name"] == "LLM runtime policy" and check["status"] == "blocked" for check in data["checks"])


def test_rag_ingest_chunks_embeds_and_upserts(monkeypatch) -> None:
    upserted = {}

    class FakePineconeClient:
        def __init__(self, api_key=None, index_name=None, namespace=None):
            self.index_name = index_name
            self.namespace = namespace

        def upsert(self, vectors):
            upserted["vectors"] = vectors
            return len(vectors)

    monkeypatch.setattr("app.api.routes.setup.embed_texts", lambda texts, **_: [[0.1, 0.2] for _ in texts])
    monkeypatch.setattr("app.api.routes.setup.PineconeClient", FakePineconeClient)
    payload = {
        "documents": [{"title": "Doc", "text": "alpha beta gamma", "source": "test-doc"}],
        "provider_api_key": "test-openai",
        "pinecone_api_key": "test-pinecone",
        "pinecone_index_name": "test-index",
        "chunk_size": 5,
        "chunk_overlap": 1,
    }

    with TestClient(app) as client:
        response = client.post("/rag/ingest", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["documents"] == 1
    assert data["chunks"] == len(upserted["vectors"])
    assert upserted["vectors"][0]["metadata"]["source"] == "test-doc"
