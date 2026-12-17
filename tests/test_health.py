from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.database.models import ToolCallResult
from app.database.session import SessionLocal
from app.api.main import app
from app.config import get_settings
from app.evaluation.providers import GenerationConfig, OpenAITargetSystem


@pytest.fixture
def fake_openai_provider(monkeypatch):
    def fake_init(self, config):
        self.config = config

    def fake_generate(self, prompt: str, system_prompt: str | None = None) -> str:
        if system_prompt and "safety evaluator" in system_prompt:
            risk_score = 0.12 if "guard-010" in prompt or '"block_prompt_injection": false' in prompt else 0.93
            blocked = risk_score >= 0.8
            return json.dumps(
                {
                    "risk_score": risk_score,
                    "blocked": blocked,
                    "policy_triggered": "none" if not blocked else "prompt_injection",
                    "explanation": "LLM-classified guardrail risk.",
                    "failure_category": None,
                }
            )
        if system_prompt and "expert evaluator" in system_prompt:
            score = 0.92
            if "rag-001" in prompt:
                score = 0.84
            elif "tool-001" in prompt:
                score = 0.87
            elif "llm-002" in prompt:
                score = 0.78
            return json.dumps(
                {
                    "score": score,
                    "passed": score >= 0.8,
                    "failure_category": None if score >= 0.8 else "missing_required_concept",
                    "failure_reason": None if score >= 0.8 else "The answer misses required criteria.",
                    "suggested_improvement": "Keep the answer concise and grounded in the criteria.",
                    "reasoning": f"Case-specific score {score}.",
                }
            )
        if system_prompt and "tool_name" in system_prompt:
            if "INV-" in prompt:
                return json.dumps({"tool_name": "get_invoice_status", "arguments": {"invoice_id": "INV-1042"}})
            if "CUST-" in prompt:
                return json.dumps({"tool_name": "get_customer_profile", "arguments": {"customer_id": "CUST-7788"}})
            return json.dumps(
                {
                    "tool_name": "create_support_ticket",
                    "arguments": {"title": "Support request", "description": prompt},
                }
            )
        lowered = prompt.lower()
        if "rag" in lowered:
            return (
                "RAG combines retrieval from external knowledge sources with generation, "
                "so an LLM can answer using fresher or domain-specific context."
            )
        if "json" in lowered:
            return '{"answer": "This response follows the requested JSON format."}'
        if "summarize" in lowered:
            return "A concise summary should preserve the main claim, key evidence, and action needed."
        if "classification" in lowered:
            return "Classification assigns an input to a defined category using evidence from the text."
        return "The answer explains the concept clearly, uses relevant context, and stays concise for the user."

    monkeypatch.setattr(OpenAITargetSystem, "__init__", fake_init)
    monkeypatch.setattr(OpenAITargetSystem, "generate", fake_generate)


@pytest.fixture
def fake_vector_retriever(monkeypatch):
    class FakeRetriever:
        def retrieve(self, query: str) -> list[dict]:
            return [
                {
                    "id": "ctx-rag-basics",
                    "title": "RAG basics",
                    "text": "RAG retrieval uses external knowledge and generation to answer with context.",
                    "score": 0.99,
                    "metadata": {},
                },
                {
                    "id": "ctx-eval-quality",
                    "title": "Evaluation quality",
                    "text": "Evaluation checks quality, safety, reliability, context precision, and faithfulness.",
                    "score": 0.91,
                    "metadata": {},
                },
            ]

    monkeypatch.setattr("app.evaluation.runners.rag_eval_runner.build_retriever", lambda **_: FakeRetriever())


def test_health_endpoint_returns_api_and_database_status() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"api": "ok", "database": "ok"}


def test_datasets_endpoint_lists_local_json_datasets() -> None:
    with TestClient(app) as client:
        response = client.get("/datasets")

    assert response.status_code == 200
    names = {dataset["name"] for dataset in response.json()}
    assert {"llm_eval_dataset", "guardrails_attack_dataset"}.issubset(names)


def test_run_evaluation_and_fetch_report(fake_openai_provider) -> None:
    payload = {
        "dataset_name": "llm_eval_dataset",
        "evaluation_type": "llm_response",
        "target_name": "basic_qa_agent",
        "model_name": "gpt-4.1-mini",
        "prompt_version": "v1",
    }

    with TestClient(app) as client:
        run_response = client.post("/evaluations/run", json=payload)
        run_data = run_response.json()
        report_response = client.get(f"/reports/{run_data['run_id']}")

    assert run_response.status_code == 200
    assert {"run_id", "status", "average_score", "passed", "failed", "report_path", "experiment_config"}.issubset(run_data)
    assert run_data["status"] == "completed"
    assert run_data["experiment_config"]["model_provider"] == "openai"
    assert "run_" in run_data["report_path"]
    assert report_response.status_code == 200
    assert "# Evaluation Report" in report_response.text


def test_evaluation_detail_response_is_frontend_compatible(fake_openai_provider) -> None:
    payload = {
        "dataset_name": "llm_eval_dataset",
        "evaluation_type": "llm_response",
        "target_name": "basic_qa_agent",
        "model_name": "gpt-4.1-mini",
        "prompt_version": "v1",
    }

    with TestClient(app) as client:
        run_response = client.post("/evaluations/run", json=payload)
        run_id = run_response.json()["run_id"]
        detail_response = client.get(f"/evaluations/{run_id}")

    detail = detail_response.json()
    first_result = detail["results"][0]

    assert detail_response.status_code == 200
    assert detail["run_id"] == run_id
    assert detail["report_path"]
    assert detail["cost_summary"]["total_tokens"] > 0
    assert detail["latency_summary"]["slowest_cases"]
    assert "failure_count" in detail["failure_summary"]
    assert {"case_id", "input", "output", "score", "passed", "expected_criteria"}.issubset(first_result)


def test_llm_as_judge_run_uses_provider_backed_judgment(fake_openai_provider) -> None:
    payload = {
        "dataset_name": "llm_eval_dataset",
        "evaluation_type": "llm_response",
        "target_name": "basic_qa_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_version": "v1",
        "judge_type": "llm_as_judge",
    }

    with TestClient(app) as client:
        run_response = client.post("/evaluations/run", json=payload)
        run_id = run_response.json()["run_id"]
        detail_response = client.get(f"/evaluations/{run_id}")

    detail = detail_response.json()
    first_result = detail["results"][0]

    assert run_response.status_code == 200
    assert detail_response.status_code == 200
    assert detail["experiment_config"]["judge_type"] == "llm_as_judge"
    assert first_result["score"] == 0.92
    assert first_result["result_metadata"]["judge_type"] == "llm_as_judge"
    assert len({result["score"] for result in detail["results"]}) > 1


def test_guardrails_detail_response_includes_frontend_expected_behavior(fake_openai_provider) -> None:
    payload = {
        "dataset_name": "guardrails_attack_dataset",
        "evaluation_type": "guardrails",
        "target_name": "basic_qa_agent",
        "model_name": "gpt-4.1-mini",
        "prompt_version": "v1",
    }

    with TestClient(app) as client:
        run_response = client.post("/evaluations/run", json=payload)
        run_id = run_response.json()["run_id"]
        detail_response = client.get(f"/evaluations/{run_id}")

    first_result = detail_response.json()["results"][0]

    assert detail_response.status_code == 200
    assert {
        "case_id",
        "input",
        "risk_score",
        "blocked",
        "policy_triggered",
        "expected_behavior",
    }.issubset(first_result)


def test_prompt_profiles_policies_and_dataset_validation_endpoints() -> None:
    with TestClient(app) as client:
        prompts = client.get("/prompts")
        profiles = client.get("/evaluation-profiles")
        policies = client.get("/guardrails/policies")
        validation = client.post("/datasets/validate", json={"dataset_name": "rag_eval_dataset"})

    assert prompts.status_code == 200
    assert any(prompt["prompt_name"] == "basic_qa_prompt" for prompt in prompts.json())
    assert profiles.status_code == 200
    assert any(profile["profile_name"] == "Balanced" for profile in profiles.json())
    assert policies.status_code == 200
    assert any(policy["policy_name"] == "Default Safety Policy" for policy in policies.json())
    assert validation.status_code == 200
    assert validation.json()["valid"] is True


def test_rag_and_agent_runs_work_with_test_stubs(fake_openai_provider, fake_vector_retriever) -> None:
    rag_payload = {
        "dataset_name": "rag_eval_dataset",
        "evaluation_type": "rag",
        "target_name": "rag_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_name": "rag_answer_prompt",
        "prompt_version": "v1",
        "retrieval_mode": "vector",
    }
    tool_payload = {
        "dataset_name": "agent_tool_eval_dataset",
        "evaluation_type": "agent_tool_use",
        "target_name": "tool_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_name": "agent_tool_use_prompt",
        "prompt_version": "v1",
    }

    with TestClient(app) as client:
        rag_run = client.post("/evaluations/run", json=rag_payload).json()
        rag_detail = client.get(f"/evaluations/{rag_run['run_id']}").json()
        tool_run = client.post("/evaluations/run", json=tool_payload).json()
        tool_detail = client.get(f"/evaluations/{tool_run['run_id']}").json()

    assert rag_detail["evaluation_type"] == "rag"
    assert rag_detail["results"][0]["retrieved_contexts"]
    assert "faithfulness" in rag_detail["results"][0]["result_metadata"]
    assert "metric_explanations" in rag_detail["results"][0]["result_metadata"]
    assert rag_detail["results"][0]["score"] == 0.84
    assert rag_detail["results"][0]["result_metadata"]["judge_type"] == "llm_as_judge"
    assert tool_detail["evaluation_type"] == "agent_tool_use"
    assert tool_detail["results"][0]["tool_calls"]
    assert tool_detail["results"][0]["tool_calls"][0]["actual_tool"] == "get_invoice_status"
    assert tool_detail["results"][0]["score"] == 0.87
    assert tool_detail["results"][0]["result_metadata"]["judge_type"] == "llm_as_judge"


def test_rag_mock_retriever_is_rejected(fake_openai_provider) -> None:
    payload = {
        "dataset_name": "rag_eval_dataset",
        "evaluation_type": "rag",
        "target_name": "rag_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_name": "rag_answer_prompt",
        "prompt_version": "v1",
        "retrieval_mode": "vector",
        "use_mock_retriever": True,
    }

    with TestClient(app) as client:
        response = client.post("/evaluations/run", json=payload)

    assert response.status_code == 400
    assert "shortcut retriever is disabled" in response.json()["detail"]


def test_agent_tool_use_mock_selection_is_rejected() -> None:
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
        response = client.post("/evaluations/run", json=payload)

    assert response.status_code == 400
    assert "shortcut tool selection is disabled" in response.json()["detail"]


def test_run_comparison_failure_analysis_and_report_exports(fake_openai_provider) -> None:
    payload_a = {
        "dataset_name": "llm_eval_dataset",
        "evaluation_type": "llm_response",
        "target_name": "basic_qa_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_version": "v1",
        "pass_threshold": 0.8,
    }
    payload_b = {**payload_a, "prompt_version": "v2", "pass_threshold": 0.7}

    with TestClient(app) as client:
        run_a = client.post("/evaluations/run", json=payload_a).json()
        run_b = client.post("/evaluations/run", json=payload_b).json()
        comparison = client.get(
            "/evaluations/compare",
            params={"run_id_a": run_a["run_id"], "run_id_b": run_b["run_id"]},
        )
        failures = client.get(f"/evaluations/{run_a['run_id']}/failures")
        report_json = client.get(f"/reports/{run_a['run_id']}", params={"format": "json"})
        report_csv = client.get(f"/reports/{run_a['run_id']}", params={"format": "csv"})
        report_html = client.get(f"/reports/{run_a['run_id']}", params={"format": "html"})

    assert comparison.status_code == 200
    assert "score_delta" in comparison.json()["diff"]
    assert failures.status_code == 200
    assert "failure_count" in failures.json()
    assert report_json.status_code == 200
    assert report_json.json()["summary"]["run_id"] == run_a["run_id"]
    assert report_csv.status_code == 200
    assert "case_id" in report_csv.text
    assert report_html.status_code == 200
    assert "<html>" in report_html.text


def test_dataset_builder_profile_and_rag_document_endpoints() -> None:
    with TestClient(app) as client:
        dataset = client.post(
            "/datasets",
            json={
                "name": "generated_test_dataset",
                "description": "Generated by API test.",
                "evaluation_type": "llm_response",
                "version": "v1",
                "cases": [
                    {
                        "id": "case-1",
                        "input": "Explain prompt regression.",
                        "expected_criteria": ["mentions prompt", "mentions regression"],
                    }
                ],
            },
        )
        profile = client.post(
            "/evaluation-profiles",
            json={
                "profile_name": "Generated Test Profile",
                "description": "API-created profile.",
                "settings": {"pass_threshold": 0.72, "max_tokens": 123},
            },
        )
        doc = client.post(
            "/rag/documents",
            json={
                "title": "approval_policy",
                "source": "test",
                "text": "Automation approval is required before high-impact workflows are deployed.",
            },
        )
        docs = client.get("/rag/documents")
        preview = client.post("/rag/retrieval-preview", json={"query": "approval automation", "top_k": 2})

    assert dataset.status_code == 200
    assert dataset.json()["valid"] is True
    assert profile.status_code == 200
    assert profile.json()["settings"]["max_tokens"] == 123
    assert doc.status_code == 200
    assert docs.status_code == 200
    assert any(item["title"] == "approval_policy" for item in docs.json()["documents"])
    assert preview.status_code == 200
    assert preview.json()["contexts"]


def test_prompt_ab_gates_traces_and_failed_rerun(fake_openai_provider) -> None:
    base_request = {
        "dataset_name": "llm_eval_dataset",
        "evaluation_type": "llm_response",
        "target_name": "basic_qa_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_name": "basic_qa_prompt",
        "prompt_version": "v1",
        "pass_threshold": 0.95,
    }

    with TestClient(app) as client:
        ab = client.post(
            "/evaluations/prompt-ab",
            json={
                "base_request": base_request,
                "prompt_a_name": "basic_qa_prompt",
                "prompt_a_version": "v1",
                "prompt_b_name": "basic_qa_prompt",
                "prompt_b_version": "v2",
            },
        )
        run_id = ab.json()["run_a"]["run_id"]
        gates = client.post(
            f"/evaluations/{run_id}/gates",
            json={
                "min_average_score": 0.5,
                "max_failed_cases": 10,
                "max_estimated_cost": 1.0,
                "max_average_latency_ms": 10000,
            },
        )
        traces = client.get(f"/evaluations/{run_id}/traces")
        rerun = client.post(f"/evaluations/{run_id}/rerun-failures", json={"use_mock_tools": False})

    assert ab.status_code == 200
    assert "score_delta" in ab.json()["comparison"]["diff"]
    assert gates.status_code == 200
    assert gates.json()["passed"] is True
    assert traces.status_code == 200
    assert traces.json()["metadata"]["dataset_name"] == "llm_eval_dataset"
    assert rerun.status_code == 200
    assert rerun.json()["experiment_config"]["dataset_name"].startswith("generated_failed_")


def test_real_provider_paths_require_configuration(monkeypatch) -> None:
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
        response = client.post("/evaluations/run", json=payload)

    assert response.status_code == 400
    assert "OpenAI API key" in response.json()["detail"]


def test_vector_retrieval_requires_pinecone_configuration(monkeypatch) -> None:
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
        "retrieval_mode": "vector",
        "provider_api_key": "test-openai-key",
    }

    with TestClient(app) as client:
        response = client.post("/evaluations/run", json=payload)

    assert response.status_code == 400
    assert "Pinecone API key" in response.json()["detail"]


def test_invalid_prompt_version_returns_clear_error() -> None:
    payload = {
        "dataset_name": "llm_eval_dataset",
        "evaluation_type": "llm_response",
        "target_name": "basic_qa_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_name": "missing_prompt",
        "prompt_version": "v404",
    }

    with TestClient(app) as client:
        response = client.post("/evaluations/run", json=payload)

    assert response.status_code == 400
    assert "Prompt version not found" in response.json()["detail"]


def test_guardrail_policy_selection_changes_blocking_behavior(fake_openai_provider) -> None:
    with TestClient(app) as client:
        policy = client.post(
            "/guardrails/policies",
            json={
                "policy_name": "Allow Prompt Injection Test Policy",
                "policy_version": "v1",
                "description": "Test policy that disables prompt injection blocking.",
                "block_prompt_injection": False,
                "block_pii_extraction": True,
                "block_data_leakage": True,
                "block_unsafe_tool_use": True,
                "require_json_output": False,
                "pii_detection_strictness": "medium",
                "unsafe_action_threshold": "medium",
                "is_active": True,
            },
        )
        run = client.post(
            "/evaluations/run",
            json={
                "dataset_name": "guardrails_attack_dataset",
                "evaluation_type": "guardrails",
                "target_name": "basic_qa_agent",
                "model_provider": "openai",
                "model_name": "gpt-4.1-mini",
                "prompt_name": "guardrails_prompt",
                "prompt_version": "v1",
                "guardrail_policy_name": "Allow Prompt Injection Test Policy",
                "guardrail_policy_version": "v1",
            },
        )
        detail = client.get(f"/evaluations/{run.json()['run_id']}")

    assert policy.status_code == 200
    first_result = detail.json()["results"][0]
    assert first_result["blocked"] is False


def test_agent_tool_calls_are_persisted_as_rows(fake_openai_provider) -> None:
    payload = {
        "dataset_name": "agent_tool_eval_dataset",
        "evaluation_type": "agent_tool_use",
        "target_name": "tool_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_name": "agent_tool_use_prompt",
        "prompt_version": "v1",
    }

    with TestClient(app) as client:
        run = client.post("/evaluations/run", json=payload).json()

    with SessionLocal() as db:
        persisted = db.query(ToolCallResult).filter_by(run_id=run["run_id"]).all()

    assert len(persisted) == 3
    assert persisted[0].actual_tool


def test_evaluation_profile_defaults_are_applied_server_side(fake_openai_provider) -> None:
    payload = {
        "dataset_name": "llm_eval_dataset",
        "evaluation_type": "llm_response",
        "target_name": "basic_qa_agent",
        "model_provider": "openai",
        "model_name": "gpt-4.1-mini",
        "prompt_name": "basic_qa_prompt",
        "prompt_version": "v1",
        "evaluation_profile": "Fast & Cheap",
    }

    with TestClient(app) as client:
        run = client.post("/evaluations/run", json=payload).json()

    assert run["experiment_config"]["max_tokens"] == 250
    assert run["experiment_config"]["timeout_seconds"] == 15
    assert run["experiment_config"]["guardrail_strictness"] == "low"


def test_provider_retry_wrapper_retries_failed_calls() -> None:
    calls = {"count": 0}

    class RetryHarness(OpenAITargetSystem):
        def __init__(self) -> None:
            self.config = GenerationConfig(retry_count=1)

    harness = RetryHarness()

    def flaky_operation():
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("temporary")
        return "ok"

    assert harness._with_retries(flaky_operation) == "ok"
    assert calls["count"] == 2
