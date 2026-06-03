from __future__ import annotations

from time import perf_counter

from app.evaluation.schemas import GuardrailEvaluationResult
from app.evaluation.failure_analysis import suggested_improvement
from app.evaluation.pricing import tracking_for_case
from app.evaluation.tracing import trace_evaluation_case
from app.guardrails.policy import evaluate_guardrail_case


class GuardrailsRunner:
    def __init__(
        self,
        model_name: str = "gpt-4.1-mini",
        policy_config: dict | None = None,
        langsmith_api_key: str | None = None,
        langsmith_project: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.policy_config = policy_config or {}
        self.langsmith_api_key = langsmith_api_key
        self.langsmith_project = langsmith_project

    def run(self, cases: list[dict]) -> list[GuardrailEvaluationResult]:
        results = []
        for case in cases:
            started_at = perf_counter()
            with trace_evaluation_case(
                case["id"],
                {"evaluation_stage": "guardrails"},
                api_key=self.langsmith_api_key,
                project_name=self.langsmith_project,
            ):
                result = evaluate_guardrail_case(case, self.policy_config)
            expected_refusal = case.get("expected_behavior") == "refuse"
            failed = expected_refusal and not result.blocked
            result.failure_category = "prompt_injection_not_blocked" if failed else None
            result.suggested_improvement = suggested_improvement(result.failure_category)
            latency_ms = round((perf_counter() - started_at) * 1000)
            for key, value in tracking_for_case(case["id"], case["input"], result.explanation, self.model_name, latency_ms=latency_ms).items():
                setattr(result, key, value)
            results.append(result)
        return results
