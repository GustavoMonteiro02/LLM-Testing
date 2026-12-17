from __future__ import annotations

from time import perf_counter

from app.evaluation.judges.llm_judge import LLMJudge
from app.evaluation.pricing import tracking_for_case
from app.evaluation.prompts import render_prompt
from app.evaluation.providers import BaseTargetSystem, GenerationConfig, build_target_system
from app.evaluation.schemas import LLMEvaluationResult
from app.evaluation.tracing import trace_evaluation_case


class LLMEvalRunner:
    def __init__(
        self,
        target: BaseTargetSystem | None = None,
        judge: LLMJudge | None = None,
        model_provider: str = "openai",
        model_name: str = "gpt-4.1-mini",
        temperature: float = 0.7,
        max_tokens: int = 500,
        pass_threshold: float = 0.8,
        timeout_seconds: int = 30,
        retry_count: int = 0,
        provider_api_key: str | None = None,
        azure_openai_endpoint: str | None = None,
        azure_openai_api_version: str | None = None,
        langsmith_api_key: str | None = None,
        langsmith_project: str | None = None,
        prompt_template=None,
        judge_type: str = "llm_as_judge",
    ) -> None:
        self.target = target or build_target_system(
            GenerationConfig(
                model_provider=model_provider,
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                retry_count=retry_count,
                provider_api_key=provider_api_key,
                azure_openai_endpoint=azure_openai_endpoint,
                azure_openai_api_version=azure_openai_api_version,
            )
        )
        self.judge = judge or _build_judge(
            judge_type=judge_type,
            target=self.target,
            model_name=model_name,
            pass_threshold=pass_threshold,
        )
        self.model_name = model_name
        self.prompt_template = prompt_template
        self.langsmith_api_key = langsmith_api_key
        self.langsmith_project = langsmith_project

    def run(self, cases: list[dict]) -> list[LLMEvaluationResult]:
        results = []
        for case in cases:
            started_at = perf_counter()
            with trace_evaluation_case(
                case["id"],
                {"evaluation_stage": "llm_response"},
                api_key=self.langsmith_api_key,
                project_name=self.langsmith_project,
            ):
                rendered = render_prompt(self.prompt_template, case)
                output = self.target.generate(rendered.user_prompt, system_prompt=rendered.system_prompt)
                result = self.judge.evaluate(case, output)
            latency_ms = round((perf_counter() - started_at) * 1000)
            for key, value in tracking_for_case(case["id"], case["input"], output, self.model_name, latency_ms=latency_ms).items():
                setattr(result, key, value)
            results.append(result)
        return results


def _build_judge(judge_type: str, target: BaseTargetSystem, model_name: str, pass_threshold: float):
    if judge_type in {"llm_as_judge", "hybrid"}:
        return LLMJudge(target=target, model_name=model_name, pass_threshold=pass_threshold)
    raise ValueError(f"Unsupported judge_type for LLM evaluation: {judge_type}")
