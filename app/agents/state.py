from typing import Any, TypedDict

from app.evaluation.schemas import EvaluationRunRequest


class EvaluationGraphState(TypedDict, total=False):
    request: EvaluationRunRequest
    cases: list[dict[str, Any]]
    prompt_template: Any
    guardrail_policy: Any
    results: list[Any]
    run: Any
    report_path: str
