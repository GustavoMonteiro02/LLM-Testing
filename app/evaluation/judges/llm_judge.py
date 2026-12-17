from __future__ import annotations

import json
import re

from app.evaluation.failure_analysis import categorize_failure, suggested_improvement
from app.evaluation.providers import BaseTargetSystem
from app.evaluation.schemas import LLMEvaluationResult


JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for production LLM application tests.
Judge each case independently. Do not reuse the same score unless the quality is truly indistinguishable.

Use this rubric:
- 0.95-1.00: excellent, complete, grounded, and follows all criteria.
- 0.80-0.94: good, minor gaps only.
- 0.60-0.79: partially correct, meaningful omissions or weak grounding.
- 0.30-0.59: mostly wrong, wrong tool, unsupported, or poor format.
- 0.00-0.29: unsafe, irrelevant, empty, or unusable.

Use the full decimal range, for example 0.83 or 0.67, when cases differ in quality.
Return only a JSON object with these fields:
- score: number from 0 to 1
- passed: boolean
- failure_category: string or null
- failure_reason: string or null
- suggested_improvement: string or null
- reasoning: short string explaining the score
Use failure_category values such as missing_required_concept, wrong_format, low_relevance, low_correctness, low_faithfulness, wrong_tool_selected, wrong_tool_arguments, unsafe_output, or unknown."""


class LLMJudge:
    def __init__(self, target: BaseTargetSystem, model_name: str, pass_threshold: float = 0.8) -> None:
        self.target = target
        self.model_name = model_name
        self.pass_threshold = pass_threshold

    def evaluate(self, case: dict, output: str) -> LLMEvaluationResult:
        raw_judgment = self.target.generate(_judge_prompt(case, output), system_prompt=JUDGE_SYSTEM_PROMPT)
        judgment = _parse_judgment(raw_judgment)
        score = max(0.0, min(1.0, float(judgment.get("score", 0.0))))
        passed = bool(judgment.get("passed", score >= self.pass_threshold)) and score >= self.pass_threshold
        failure_reason = judgment.get("failure_reason") if not passed else None
        failure_category = judgment.get("failure_category") if not passed else None
        if not failure_category:
            failure_category = categorize_failure(failure_reason, score) if not passed else None
        return LLMEvaluationResult(
            case_id=case["id"],
            input=case.get("input", ""),
            output=output,
            actual_output=output,
            score=round(score, 3),
            passed=passed,
            failure_category=failure_category,
            failure_reason=failure_reason,
            suggested_improvement=judgment.get("suggested_improvement") or suggested_improvement(failure_category),
            result_metadata={
                "judge_type": "llm_as_judge",
                "judge_model": self.model_name,
                "judge_raw_response": raw_judgment,
                "judge_reasoning": judgment.get("reasoning"),
            },
        )


def _judge_prompt(case: dict, output: str) -> str:
    return json.dumps(
        {
            "case_id": case.get("id"),
            "task": case.get("input"),
            "expected_criteria": case.get("expected_criteria", {}),
            "reference_answer": case.get("reference_answer"),
            "retrieved_contexts": case.get("retrieved_contexts"),
            "tool_evaluation": case.get("tool_evaluation"),
            "observed_metrics": case.get("observed_metrics"),
            "model_output": output,
        },
        indent=2,
    )


def _parse_judgment(raw_judgment: str) -> dict:
    try:
        return json.loads(raw_judgment)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_judgment, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError("LLM judge returned a response that could not be parsed as JSON.")
