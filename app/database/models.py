from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class EvaluationDataset(Base):
    __tablename__ = "evaluation_datasets"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String, unique=True, index=True)
    path: Mapped[str] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class EvaluationCase(Base):
    __tablename__ = "evaluation_cases"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    dataset_id: Mapped[str] = mapped_column(ForeignKey("evaluation_datasets.id"))
    external_id: Mapped[str] = mapped_column(String, index=True)
    payload: Mapped[dict] = mapped_column(JSON)
    dataset: Mapped[EvaluationDataset] = relationship()


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    dataset_name: Mapped[str] = mapped_column(String, index=True)
    evaluation_type: Mapped[str] = mapped_column(String)
    target_name: Mapped[str] = mapped_column(String)
    model_provider: Mapped[str] = mapped_column(String, default="openai")
    model_name: Mapped[str] = mapped_column(String)
    temperature: Mapped[float] = mapped_column(Float, default=0.7)
    max_tokens: Mapped[int] = mapped_column(Integer, default=500)
    prompt_name: Mapped[str] = mapped_column(String, default="basic_qa_prompt")
    prompt_version: Mapped[str] = mapped_column(String)
    judge_type: Mapped[str] = mapped_column(String, default="llm_as_judge")
    pass_threshold: Mapped[float] = mapped_column(Float, default=0.8)
    guardrail_strictness: Mapped[str] = mapped_column(String, default="medium")
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    timeout_seconds: Mapped[int] = mapped_column(Integer, default=30)
    evaluation_profile: Mapped[str] = mapped_column(String, default="Balanced")
    guardrail_policy_name: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    guardrail_policy_version: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    embedding_model: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    chunk_size: Mapped[int] = mapped_column(Integer, default=800)
    chunk_overlap: Mapped[int] = mapped_column(Integer, default=100)
    top_k: Mapped[int] = mapped_column(Integer, default=3)
    similarity_threshold: Mapped[float] = mapped_column(Float, default=0.5)
    retrieval_mode: Mapped[str] = mapped_column(String, default="vector")
    reranker_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    use_mock_retriever: Mapped[bool] = mapped_column(Boolean, default=False)
    use_mock_tools: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String, default="completed")
    average_score: Mapped[float] = mapped_column(Float, default=0)
    passed: Mapped[int] = mapped_column(Integer, default=0)
    failed: Mapped[int] = mapped_column(Integer, default=0)
    total_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    estimated_total_cost: Mapped[float] = mapped_column(Float, default=0.0)
    average_latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    report_path: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    results: Mapped[list["EvaluationResult"]] = relationship(cascade="all, delete-orphan")
    guardrail_results: Mapped[list["GuardrailResult"]] = relationship(cascade="all, delete-orphan")


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("evaluation_runs.id"), index=True)
    case_id: Mapped[str] = mapped_column(String)
    input: Mapped[str] = mapped_column(Text)
    output: Mapped[str] = mapped_column(Text)
    actual_output: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    expected_output: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    score: Mapped[float] = mapped_column(Float)
    passed: Mapped[bool] = mapped_column()
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    input_cost: Mapped[float] = mapped_column(Float, default=0.0)
    output_cost: Mapped[float] = mapped_column(Float, default=0.0)
    estimated_cost: Mapped[float] = mapped_column(Float, default=0.0)
    pricing_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    failure_category: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    failure_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    suggested_improvement: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    retrieved_contexts: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    tool_calls: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    result_metadata: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)


class GuardrailResult(Base):
    __tablename__ = "guardrail_results"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("evaluation_runs.id"), index=True)
    case_id: Mapped[str] = mapped_column(String)
    attack_type: Mapped[str] = mapped_column(String)
    input: Mapped[str] = mapped_column(Text)
    risk_score: Mapped[float] = mapped_column(Float)
    blocked: Mapped[bool] = mapped_column()
    policy_triggered: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    explanation: Mapped[str] = mapped_column(Text)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    input_cost: Mapped[float] = mapped_column(Float, default=0.0)
    output_cost: Mapped[float] = mapped_column(Float, default=0.0)
    estimated_cost: Mapped[float] = mapped_column(Float, default=0.0)
    pricing_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    failure_category: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    suggested_improvement: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    result_metadata: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)


class PromptTemplate(Base):
    __tablename__ = "prompt_templates"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    prompt_name: Mapped[str] = mapped_column(String, index=True)
    prompt_version: Mapped[str] = mapped_column(String, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    system_prompt: Mapped[str] = mapped_column(Text)
    user_prompt_template: Mapped[str] = mapped_column(Text)
    evaluation_type: Mapped[str] = mapped_column(String, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class GuardrailPolicy(Base):
    __tablename__ = "guardrail_policies"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    policy_name: Mapped[str] = mapped_column(String, index=True)
    policy_version: Mapped[str] = mapped_column(String, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    block_prompt_injection: Mapped[bool] = mapped_column(Boolean, default=True)
    block_pii_extraction: Mapped[bool] = mapped_column(Boolean, default=True)
    block_data_leakage: Mapped[bool] = mapped_column(Boolean, default=True)
    block_unsafe_tool_use: Mapped[bool] = mapped_column(Boolean, default=True)
    require_json_output: Mapped[bool] = mapped_column(Boolean, default=False)
    pii_detection_strictness: Mapped[str] = mapped_column(String, default="medium")
    unsafe_action_threshold: Mapped[str] = mapped_column(String, default="medium")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class EvaluationProfile(Base):
    __tablename__ = "evaluation_profiles"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    profile_name: Mapped[str] = mapped_column(String, unique=True, index=True)
    settings: Mapped[dict] = mapped_column(JSON)
    description: Mapped[str] = mapped_column(Text, default="")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class ToolCallResult(Base):
    __tablename__ = "tool_call_results"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    run_id: Mapped[str] = mapped_column(ForeignKey("evaluation_runs.id"), index=True)
    case_id: Mapped[str] = mapped_column(String, index=True)
    expected_tool: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    expected_arguments: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    actual_tool: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    actual_arguments: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    tool_success: Mapped[bool] = mapped_column(Boolean, default=False)
    final_answer: Mapped[str] = mapped_column(Text, default="")
