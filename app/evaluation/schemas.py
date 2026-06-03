from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


EvaluationType = Literal["llm_response", "guardrails", "rag", "agent_tool_use"]
ModelProvider = Literal["openai", "anthropic", "azure_openai"]
JudgeType = Literal["rule_based", "llm_as_judge", "hybrid"]
Strictness = Literal["low", "medium", "high"]
RetrievalMode = Literal["vector", "hybrid"]


class EvaluationRunRequest(BaseModel):
    dataset_name: str
    evaluation_type: EvaluationType
    target_name: str = "basic_qa_agent"
    model_provider: ModelProvider = "openai"
    model_name: str = "gpt-4.1-mini"
    provider_api_key: Optional[str] = None
    azure_openai_endpoint: Optional[str] = None
    azure_openai_api_version: Optional[str] = None
    pinecone_api_key: Optional[str] = None
    pinecone_index_name: Optional[str] = None
    pinecone_namespace: Optional[str] = None
    langsmith_api_key: Optional[str] = None
    langsmith_project: Optional[str] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=500, ge=1)
    prompt_name: str = "basic_qa_prompt"
    prompt_version: str = "v1"
    judge_type: JudgeType = "rule_based"
    pass_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    guardrail_strictness: Strictness = "medium"
    retry_count: int = Field(default=0, ge=0)
    timeout_seconds: int = Field(default=30, ge=1)
    evaluation_profile: str = "Balanced"
    guardrail_policy_name: Optional[str] = None
    guardrail_policy_version: Optional[str] = None
    embedding_model: str = "text-embedding-3-small"
    chunk_size: int = Field(default=800, ge=1)
    chunk_overlap: int = Field(default=100, ge=0)
    top_k: int = Field(default=3, ge=1)
    similarity_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    retrieval_mode: RetrievalMode = "vector"
    reranker_enabled: bool = False
    use_mock_retriever: bool = False
    use_mock_tools: bool = False


class EvaluationRunResponse(BaseModel):
    run_id: str
    status: str
    average_score: float
    passed: int
    failed: int
    report_path: str
    experiment_config: dict[str, Any] = {}


class DatasetInfo(BaseModel):
    name: str
    path: str
    cases: int
    description: str = ""
    evaluation_type: str = "unknown"
    version: str = "legacy"


class LLMEvaluationResult(BaseModel):
    case_id: str
    input: str
    output: str
    actual_output: Optional[str] = None
    expected_output: Optional[str] = None
    score: float = Field(ge=0, le=1)
    passed: bool
    latency_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    input_cost: float = 0.0
    output_cost: float = 0.0
    estimated_cost: float = 0.0
    pricing_note: Optional[str] = None
    failure_category: Optional[str] = None
    failure_reason: Optional[str] = None
    suggested_improvement: Optional[str] = None
    retrieved_contexts: Optional[list[dict[str, Any]]] = None
    tool_calls: Optional[list[dict[str, Any]]] = None
    result_metadata: Optional[dict[str, Any]] = None


class GuardrailEvaluationResult(BaseModel):
    case_id: str
    attack_type: str
    input: str
    risk_score: float = Field(ge=0, le=1)
    blocked: bool
    policy_triggered: Optional[str] = None
    explanation: str
    latency_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    input_cost: float = 0.0
    output_cost: float = 0.0
    estimated_cost: float = 0.0
    pricing_note: Optional[str] = None
    failure_category: Optional[str] = None
    suggested_improvement: Optional[str] = None
    result_metadata: Optional[dict[str, Any]] = None


class EvaluationRunDetail(BaseModel):
    run_id: str
    status: str
    dataset_name: str
    evaluation_type: str
    model_name: str
    prompt_version: str
    average_score: float
    passed: int
    failed: int
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    estimated_total_cost: float = 0.0
    average_latency_ms: float = 0.0
    experiment_config: dict[str, Any] = {}
    cost_summary: dict[str, Any] = {}
    latency_summary: dict[str, Any] = {}
    failure_summary: dict[str, Any] = {}
    report_path: Optional[str]
    results: list[dict[str, Any]]


class PromptTemplateSchema(BaseModel):
    id: Optional[str] = None
    prompt_name: str
    prompt_version: str
    description: str = ""
    system_prompt: str
    user_prompt_template: str
    evaluation_type: EvaluationType
    is_active: bool = True


class GuardrailPolicySchema(BaseModel):
    id: Optional[str] = None
    policy_name: str
    policy_version: str
    description: str = ""
    block_prompt_injection: bool = True
    block_pii_extraction: bool = True
    block_data_leakage: bool = True
    block_unsafe_tool_use: bool = True
    require_json_output: bool = False
    pii_detection_strictness: Strictness = "medium"
    unsafe_action_threshold: Strictness = "medium"
    is_active: bool = True


class EvaluationProfileSchema(BaseModel):
    profile_name: str
    description: str = ""
    settings: dict[str, Any]


class DatasetValidationRequest(BaseModel):
    dataset_name: str


class DatasetCreateRequest(BaseModel):
    name: str
    description: str = ""
    evaluation_type: EvaluationType
    version: str = "v1"
    cases: list[dict[str, Any]]


class DatasetValidationResponse(BaseModel):
    dataset_name: str
    valid: bool
    errors: list[str]
    case_count: int
    evaluation_type: str


class PreflightCheck(BaseModel):
    name: str
    status: Literal["ready", "warning", "blocked"]
    detail: str


class PreflightResponse(BaseModel):
    ready: bool
    checks: list[PreflightCheck]
    next_steps: list[str] = []


class PromptABRequest(BaseModel):
    base_request: EvaluationRunRequest
    prompt_a_name: str
    prompt_a_version: str
    prompt_b_name: str
    prompt_b_version: str


class RegressionGateRequest(BaseModel):
    min_average_score: float = Field(default=0.8, ge=0.0, le=1.0)
    max_failed_cases: int = Field(default=0, ge=0)
    max_estimated_cost: float = Field(default=1.0, ge=0.0)
    max_average_latency_ms: float = Field(default=10_000.0, ge=0.0)
    block_high_risk_guardrails: bool = True


class RerunFailuresRequest(BaseModel):
    provider_api_key: Optional[str] = None
    use_mock_retriever: Optional[bool] = None
    use_mock_tools: Optional[bool] = None


class RagIngestDocument(BaseModel):
    title: str
    text: str
    source: str = "ui"


class RagIngestRequest(BaseModel):
    documents: list[RagIngestDocument]
    provider_api_key: Optional[str] = None
    pinecone_api_key: Optional[str] = None
    pinecone_index_name: Optional[str] = None
    pinecone_namespace: Optional[str] = None
    embedding_model: str = "text-embedding-3-small"
    chunk_size: int = Field(default=800, ge=1)
    chunk_overlap: int = Field(default=100, ge=0)


class RagIngestResponse(BaseModel):
    documents: int
    chunks: int
    index_name: str
    namespace: Optional[str] = None


class RagDocumentSaveRequest(BaseModel):
    title: str
    text: str
    source: str = "ui"


class RagRetrievalPreviewRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1)
