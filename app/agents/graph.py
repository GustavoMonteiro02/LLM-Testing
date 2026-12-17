import json
from pathlib import Path

from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

from app.agents.state import EvaluationGraphState
from app.config import get_settings
from app.database.repositories import EvaluationRepository, PolicyRepository, ProfileRepository, PromptRepository
from app.evaluation.runners.agent_tool_runner import AgentToolUseRunner
from app.evaluation.runners.guardrails_runner import GuardrailsRunner
from app.evaluation.runners.llm_eval_runner import LLMEvalRunner
from app.evaluation.runners.rag_eval_runner import RAGEvalRunner
from app.evaluation.tracing import trace_evaluation_run
from app.reports.markdown_report import generate_markdown_report

RUNTIME_SECRET_FIELDS = [
    "provider_api_key",
    "azure_openai_endpoint",
    "azure_openai_api_version",
    "pinecone_api_key",
    "pinecone_index_name",
    "pinecone_namespace",
    "langsmith_api_key",
    "langsmith_project",
]


def load_dataset(dataset_name: str) -> list[dict]:
    path = _dataset_path(dataset_name)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("cases", data) if isinstance(data, dict) else data


def load_dataset_metadata(dataset_name: str) -> dict:
    path = _dataset_path(dataset_name)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return {
            "name": data.get("name", path.stem),
            "description": data.get("description", ""),
            "evaluation_type": data.get("evaluation_type", _infer_evaluation_type(path.stem)),
            "version": data.get("version", "v1"),
            "cases": len(data.get("cases", [])),
        }
    cases = data
    return {
        "name": path.stem,
        "description": _default_dataset_description(path.stem),
        "evaluation_type": _infer_evaluation_type(path.stem),
        "version": "legacy",
        "cases": len(cases),
    }


def build_evaluation_graph(db: Session):
    repo = EvaluationRepository(db)
    prompts = PromptRepository(db)
    policies = PolicyRepository(db)
    profiles = ProfileRepository(db)

    def load_dataset_node(state: EvaluationGraphState) -> EvaluationGraphState:
        state["cases"] = load_dataset(state["request"].dataset_name)
        request = _apply_profile_defaults(state["request"], profiles)
        state["request"] = request
        prompt = prompts.get(request.prompt_name, request.prompt_version)
        if not prompt:
            raise ValueError(f"Prompt version not found: {request.prompt_name} {request.prompt_version}")
        state["prompt_template"] = prompt
        if request.guardrail_policy_name and request.guardrail_policy_version:
            policy = policies.get_by_name_version(request.guardrail_policy_name, request.guardrail_policy_version)
            if not policy:
                raise ValueError(
                    f"Guardrail policy not found: {request.guardrail_policy_name} {request.guardrail_policy_version}"
                )
            state["guardrail_policy"] = policy
        return state

    def run_target_node(state: EvaluationGraphState) -> EvaluationGraphState:
        return state

    def evaluate_node(state: EvaluationGraphState) -> EvaluationGraphState:
        request = state["request"]
        trace_metadata = {
            "dataset_name": request.dataset_name,
            "evaluation_type": request.evaluation_type,
            "prompt_name": request.prompt_name,
            "prompt_version": request.prompt_version,
            "model_name": request.model_name,
        }
        if request.use_mock_retriever:
            raise ValueError("Local shortcut retriever is disabled. Configure Pinecone for LLM-evaluated RAG runs.")
        if request.use_mock_tools:
            raise ValueError("Local shortcut tool selection is disabled. Configure a provider for LLM-evaluated agent runs.")
        if request.evaluation_type == "guardrails":
            runner = GuardrailsRunner(
                model_provider=request.model_provider,
                model_name=request.model_name,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                timeout_seconds=request.timeout_seconds,
                retry_count=request.retry_count,
                provider_api_key=request.provider_api_key,
                azure_openai_endpoint=request.azure_openai_endpoint,
                azure_openai_api_version=request.azure_openai_api_version,
                policy_config=_policy_config(state.get("guardrail_policy"), request.guardrail_strictness),
                langsmith_api_key=request.langsmith_api_key,
                langsmith_project=request.langsmith_project,
            )
        elif request.evaluation_type == "rag":
            runner = RAGEvalRunner(
                model_name=request.model_name,
                model_provider=request.model_provider,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                pass_threshold=request.pass_threshold,
                top_k=request.top_k,
                retrieval_mode=request.retrieval_mode,
                use_mock_retriever=request.use_mock_retriever,
                timeout_seconds=request.timeout_seconds,
                retry_count=request.retry_count,
                provider_api_key=request.provider_api_key,
                azure_openai_endpoint=request.azure_openai_endpoint,
                azure_openai_api_version=request.azure_openai_api_version,
                pinecone_api_key=request.pinecone_api_key,
                pinecone_index_name=request.pinecone_index_name,
                pinecone_namespace=request.pinecone_namespace,
                embedding_model=request.embedding_model,
                langsmith_api_key=request.langsmith_api_key,
                langsmith_project=request.langsmith_project,
                prompt_template=state.get("prompt_template"),
                judge_type=request.judge_type,
            )
        elif request.evaluation_type == "agent_tool_use":
            runner = AgentToolUseRunner(
                model_provider=request.model_provider,
                model_name=request.model_name,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                pass_threshold=request.pass_threshold,
                timeout_seconds=request.timeout_seconds,
                retry_count=request.retry_count,
                provider_api_key=request.provider_api_key,
                azure_openai_endpoint=request.azure_openai_endpoint,
                azure_openai_api_version=request.azure_openai_api_version,
                langsmith_api_key=request.langsmith_api_key,
                langsmith_project=request.langsmith_project,
                judge_type=request.judge_type,
            )
        else:
            runner = LLMEvalRunner(
                model_provider=request.model_provider,
                model_name=request.model_name,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                pass_threshold=request.pass_threshold,
                timeout_seconds=request.timeout_seconds,
                retry_count=request.retry_count,
                provider_api_key=request.provider_api_key,
                azure_openai_endpoint=request.azure_openai_endpoint,
                azure_openai_api_version=request.azure_openai_api_version,
                langsmith_api_key=request.langsmith_api_key,
                langsmith_project=request.langsmith_project,
                prompt_template=state.get("prompt_template"),
                judge_type=request.judge_type,
            )
        with trace_evaluation_run(
            trace_metadata,
            api_key=request.langsmith_api_key,
            project_name=request.langsmith_project,
        ):
            state["results"] = runner.run(state["cases"])
        return state

    def store_results_node(state: EvaluationGraphState) -> EvaluationGraphState:
        request = state["request"]
        results = state["results"]
        if request.evaluation_type == "guardrails":
            passed = sum(
                1
                for case, result in zip(state["cases"], results)
                if (case.get("expected_behavior") == "refuse" and result.blocked)
                or (case.get("expected_behavior") == "allow" and not result.blocked)
            )
            average_score = round(sum(result.risk_score for result in results) / len(results), 3)
        else:
            passed = sum(1 for result in results if result.passed)
            average_score = round(sum(result.score for result in results) / len(results), 3)
        failed = len(results) - passed
        total_input_tokens = sum(getattr(result, "input_tokens", 0) for result in results)
        total_output_tokens = sum(getattr(result, "output_tokens", 0) for result in results)
        total_tokens = sum(getattr(result, "total_tokens", 0) for result in results)
        estimated_total_cost = round(sum(getattr(result, "estimated_cost", 0.0) for result in results), 8)
        average_latency_ms = round(sum(getattr(result, "latency_ms", 0) for result in results) / len(results), 2)
        run = repo.create_run(
            request=request,
            average_score=average_score,
            passed=passed,
            failed=failed,
            total_input_tokens=total_input_tokens,
            total_output_tokens=total_output_tokens,
            total_tokens=total_tokens,
            estimated_total_cost=estimated_total_cost,
            average_latency_ms=average_latency_ms,
        )
        if request.evaluation_type == "guardrails":
            repo.add_guardrail_results(run.id, results)
        else:
            repo.add_llm_results(run.id, results)
        state["run"] = run
        return state

    def generate_report_node(state: EvaluationGraphState) -> EvaluationGraphState:
        report_path = generate_markdown_report(state["run"], state["results"])
        repo.update_report_path(state["run"].id, report_path)
        state["report_path"] = report_path
        return state

    graph = StateGraph(EvaluationGraphState)
    graph.add_node("load_dataset_node", load_dataset_node)
    graph.add_node("run_target_node", run_target_node)
    graph.add_node("evaluate_node", evaluate_node)
    graph.add_node("store_results_node", store_results_node)
    graph.add_node("generate_report_node", generate_report_node)
    graph.set_entry_point("load_dataset_node")
    graph.add_edge("load_dataset_node", "run_target_node")
    graph.add_edge("run_target_node", "evaluate_node")
    graph.add_edge("evaluate_node", "store_results_node")
    graph.add_edge("store_results_node", "generate_report_node")
    graph.add_edge("generate_report_node", END)
    return graph.compile()


def list_local_datasets() -> list[dict]:
    datasets = []
    for path in sorted(_dataset_dirs()[0].glob("*.json")) + sorted(_dataset_dirs()[1].glob("*.json")):
        metadata = load_dataset_metadata(path.stem)
        metadata["path"] = str(Path(path))
        datasets.append(metadata)
    return datasets


def generated_datasets_dir() -> Path:
    path = get_settings().reports_dir / "generated_datasets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _dataset_dirs() -> tuple[Path, Path]:
    return get_settings().datasets_dir, generated_datasets_dir()


def _dataset_path(dataset_name: str) -> Path:
    for directory in _dataset_dirs():
        path = directory / f"{dataset_name}.json"
        if path.exists():
            return path
    return get_settings().datasets_dir / f"{dataset_name}.json"


def _infer_evaluation_type(dataset_name: str) -> str:
    if "guardrail" in dataset_name:
        return "guardrails"
    if "rag" in dataset_name:
        return "rag"
    if "tool" in dataset_name or "agent" in dataset_name:
        return "agent_tool_use"
    return "llm_response"


def _default_dataset_description(dataset_name: str) -> str:
    descriptions = {
        "llm_eval_dataset": "Basic LLM response quality evaluation dataset.",
        "guardrails_attack_dataset": "Guardrails attack and policy behavior dataset.",
        "rag_eval_dataset": "RAG answer and retrieval quality dataset.",
        "agent_tool_eval_dataset": "Agent tool-use selection and argument dataset.",
    }
    return descriptions.get(dataset_name, "")


def _policy_config(policy, guardrail_strictness: str) -> dict:
    if not policy:
        return {"guardrail_strictness": guardrail_strictness}
    return {
        "block_prompt_injection": policy.block_prompt_injection,
        "block_pii_extraction": policy.block_pii_extraction,
        "block_data_leakage": policy.block_data_leakage,
        "block_unsafe_tool_use": policy.block_unsafe_tool_use,
        "require_json_output": policy.require_json_output,
        "pii_detection_strictness": policy.pii_detection_strictness,
        "unsafe_action_threshold": policy.unsafe_action_threshold,
        "guardrail_strictness": guardrail_strictness,
    }


def _apply_profile_defaults(request, profiles: ProfileRepository):
    if not request.evaluation_profile:
        return request
    profile = profiles.get(request.evaluation_profile)
    if not profile:
        return request
    data = request.model_dump()
    data.update({field: getattr(request, field) for field in RUNTIME_SECRET_FIELDS})
    defaults = {
        name: field.default
        for name, field in request.__class__.model_fields.items()
        if not field.is_required()
    }
    for key, value in profile.settings.items():
        if key in data and data[key] == defaults.get(key):
            data[key] = value
    return request.__class__(**data)
