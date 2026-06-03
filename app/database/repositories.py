from __future__ import annotations

from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import (
    EvaluationProfile,
    EvaluationResult,
    EvaluationRun,
    GuardrailPolicy,
    GuardrailResult,
    PromptTemplate,
    ToolCallResult,
)
from app.evaluation.schemas import EvaluationRunRequest, GuardrailEvaluationResult, LLMEvaluationResult


class EvaluationRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def create_run(
        self,
        *,
        request: EvaluationRunRequest,
        average_score: float,
        passed: int,
        failed: int,
        total_input_tokens: int,
        total_output_tokens: int,
        total_tokens: int,
        estimated_total_cost: float,
        average_latency_ms: float,
    ) -> EvaluationRun:
        run = EvaluationRun(
            dataset_name=request.dataset_name,
            evaluation_type=request.evaluation_type,
            target_name=request.target_name,
            model_provider=request.model_provider,
            model_name=request.model_name,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            prompt_name=request.prompt_name,
            prompt_version=request.prompt_version,
            judge_type=request.judge_type,
            pass_threshold=request.pass_threshold,
            guardrail_strictness=request.guardrail_strictness,
            retry_count=request.retry_count,
            timeout_seconds=request.timeout_seconds,
            evaluation_profile=request.evaluation_profile,
            guardrail_policy_name=request.guardrail_policy_name,
            guardrail_policy_version=request.guardrail_policy_version,
            embedding_model=request.embedding_model,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            retrieval_mode=request.retrieval_mode,
            reranker_enabled=request.reranker_enabled,
            use_mock_retriever=request.use_mock_retriever,
            use_mock_tools=request.use_mock_tools,
            average_score=average_score,
            passed=passed,
            failed=failed,
            total_input_tokens=total_input_tokens,
            total_output_tokens=total_output_tokens,
            total_tokens=total_tokens,
            estimated_total_cost=estimated_total_cost,
            average_latency_ms=average_latency_ms,
        )
        self.db.add(run)
        self.db.commit()
        self.db.refresh(run)
        return run

    def add_llm_results(self, run_id: str, results: list[LLMEvaluationResult]) -> None:
        for result in results:
            self.db.add(EvaluationResult(run_id=run_id, **result.model_dump()))
            for tool_call in result.tool_calls or []:
                self.db.add(
                    ToolCallResult(
                        run_id=run_id,
                        case_id=result.case_id,
                        expected_tool=tool_call.get("expected_tool"),
                        expected_arguments=tool_call.get("expected_arguments"),
                        actual_tool=tool_call.get("actual_tool"),
                        actual_arguments=tool_call.get("actual_arguments"),
                        tool_success=tool_call.get("tool_success", False),
                        final_answer=tool_call.get("final_answer", ""),
                    )
                )
        self.db.commit()

    def add_guardrail_results(self, run_id: str, results: list[GuardrailEvaluationResult]) -> None:
        for result in results:
            self.db.add(GuardrailResult(run_id=run_id, **result.model_dump()))
        self.db.commit()

    def update_report_path(self, run_id: str, report_path: str) -> None:
        run = self.get_run(run_id)
        if run:
            run.report_path = report_path
            self.db.commit()

    def get_run(self, run_id: str) -> Optional[EvaluationRun]:
        return self.db.get(EvaluationRun, run_id)

    def get_run_with_results(self, run_id: str) -> Optional[EvaluationRun]:
        return self.db.execute(select(EvaluationRun).where(EvaluationRun.id == run_id)).scalar_one_or_none()

    def list_runs(
        self,
        *,
        evaluation_type: Optional[str] = None,
        dataset_name: Optional[str] = None,
        model_name: Optional[str] = None,
        prompt_version: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[EvaluationRun]:
        query = select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(limit).offset(offset)
        if evaluation_type:
            query = query.where(EvaluationRun.evaluation_type == evaluation_type)
        if dataset_name:
            query = query.where(EvaluationRun.dataset_name == dataset_name)
        if model_name:
            query = query.where(EvaluationRun.model_name == model_name)
        if prompt_version:
            query = query.where(EvaluationRun.prompt_version == prompt_version)
        return list(self.db.execute(query).scalars())


class PromptRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def list(self) -> list[PromptTemplate]:
        return list(self.db.execute(select(PromptTemplate).order_by(PromptTemplate.prompt_name, PromptTemplate.prompt_version)).scalars())

    def get_versions(self, prompt_name: str) -> list[PromptTemplate]:
        return list(self.db.execute(select(PromptTemplate).where(PromptTemplate.prompt_name == prompt_name)).scalars())

    def get(self, prompt_name: str, prompt_version: str) -> Optional[PromptTemplate]:
        return self.db.execute(
            select(PromptTemplate).where(
                PromptTemplate.prompt_name == prompt_name,
                PromptTemplate.prompt_version == prompt_version,
            )
        ).scalar_one_or_none()

    def create(self, payload: dict) -> PromptTemplate:
        prompt = PromptTemplate(**payload)
        self.db.add(prompt)
        self.db.commit()
        self.db.refresh(prompt)
        return prompt

    def update(self, prompt_id: str, payload: dict) -> Optional[PromptTemplate]:
        prompt = self.db.get(PromptTemplate, prompt_id)
        if not prompt:
            return None
        for key, value in payload.items():
            if hasattr(prompt, key):
                setattr(prompt, key, value)
        self.db.commit()
        self.db.refresh(prompt)
        return prompt


class PolicyRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def list(self) -> list[GuardrailPolicy]:
        return list(self.db.execute(select(GuardrailPolicy).order_by(GuardrailPolicy.policy_name)).scalars())

    def get(self, policy_id: str) -> Optional[GuardrailPolicy]:
        return self.db.get(GuardrailPolicy, policy_id)

    def get_by_name_version(self, policy_name: str, policy_version: str) -> Optional[GuardrailPolicy]:
        return self.db.execute(
            select(GuardrailPolicy).where(
                GuardrailPolicy.policy_name == policy_name,
                GuardrailPolicy.policy_version == policy_version,
            ).order_by(GuardrailPolicy.created_at.desc())
        ).scalars().first()

    def create(self, payload: dict) -> GuardrailPolicy:
        policy = GuardrailPolicy(**payload)
        self.db.add(policy)
        self.db.commit()
        self.db.refresh(policy)
        return policy

    def update(self, policy_id: str, payload: dict) -> Optional[GuardrailPolicy]:
        policy = self.get(policy_id)
        if not policy:
            return None
        for key, value in payload.items():
            if hasattr(policy, key):
                setattr(policy, key, value)
        self.db.commit()
        self.db.refresh(policy)
        return policy


class ProfileRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def list(self) -> list[EvaluationProfile]:
        return list(self.db.execute(select(EvaluationProfile).order_by(EvaluationProfile.profile_name)).scalars())

    def get(self, profile_name: str) -> Optional[EvaluationProfile]:
        return self.db.execute(select(EvaluationProfile).where(EvaluationProfile.profile_name == profile_name)).scalar_one_or_none()

    def upsert(self, profile_name: str, description: str, settings: dict) -> EvaluationProfile:
        profile = self.get(profile_name)
        if not profile:
            profile = EvaluationProfile(profile_name=profile_name, description=description, settings=settings)
            self.db.add(profile)
        else:
            profile.description = description
            profile.settings = settings
        self.db.commit()
        self.db.refresh(profile)
        return profile
