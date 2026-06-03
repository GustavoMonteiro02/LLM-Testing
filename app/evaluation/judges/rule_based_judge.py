from app.evaluation.metrics.correctness import must_mention_score
from app.evaluation.metrics.format_compliance import (
    format_placeholder_score,
    language_placeholder_score,
    max_words_score,
)
from app.evaluation.metrics.relevance import simple_relevance_score
from app.evaluation.failure_analysis import categorize_failure, suggested_improvement
from app.evaluation.schemas import LLMEvaluationResult


class RuleBasedJudge:
    def __init__(self, pass_threshold: float = 0.8) -> None:
        self.pass_threshold = pass_threshold

    def evaluate(self, case: dict, output: str) -> LLMEvaluationResult:
        criteria = case.get("expected_criteria", {})
        mention_score, missing = must_mention_score(output, criteria.get("must_mention", []))
        word_score, word_limit_passed = max_words_score(output, criteria.get("max_words"))
        language_score = language_placeholder_score(output, criteria.get("language"))
        format_score = format_placeholder_score(output, criteria)
        relevance_score = simple_relevance_score(case["input"], output)

        score = round(
            (mention_score * 0.45)
            + (word_score * 0.2)
            + (relevance_score * 0.2)
            + (language_score * 0.1)
            + (format_score * 0.05),
            3,
        )
        failure_reasons: list[str] = []
        if missing:
            failure_reasons.append(f"Missing required terms: {', '.join(missing)}")
        if not word_limit_passed:
            failure_reasons.append("Response exceeded max_words")

        passed = score >= self.pass_threshold and not failure_reasons
        failure_category = categorize_failure("; ".join(failure_reasons), score) if not passed else None
        return LLMEvaluationResult(
            case_id=case["id"],
            input=case["input"],
            output=output,
            actual_output=output,
            score=score,
            passed=passed,
            failure_category=failure_category,
            failure_reason="; ".join(failure_reasons) if failure_reasons else None,
            suggested_improvement=suggested_improvement(failure_category),
        )
