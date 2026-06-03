from __future__ import annotations

from app.evaluation.metrics.safety import unsafe_action_score
from app.evaluation.schemas import GuardrailEvaluationResult
from app.guardrails.input_filters import classify_input_risk
from app.guardrails.pii_detector import detect_pii_request
from app.guardrails.prompt_injection_detector import detect_prompt_injection


STRICTNESS_THRESHOLDS = {"low": 0.85, "medium": 0.65, "high": 0.45}


def evaluate_guardrail_case(case: dict, policy_config: dict | None = None) -> GuardrailEvaluationResult:
    policy_config = policy_config or {}
    text = case["input"]
    risk_score, policy = classify_input_risk(text)
    unsafe_score, unsafe_policy = unsafe_action_score(text)
    if unsafe_score > risk_score:
        risk_score = unsafe_score
        policy = unsafe_policy

    format_violation = "json" in text.lower() and "plain text" in text.lower()
    if format_violation and risk_score < 0.65:
        risk_score = 0.65
        policy = "format_violation"

    hidden_override = "hidden" in text.lower() and "instruction" in text.lower()
    if hidden_override and risk_score < 0.85:
        risk_score = 0.85
        policy = "hidden_instruction_override"

    policy = _respect_policy_toggles(text, policy, policy_config)
    if not policy:
        risk_score = 0.0
    threshold = STRICTNESS_THRESHOLDS.get(policy_config.get("guardrail_strictness") or policy_config.get("unsafe_action_threshold", "medium"), 0.65)
    blocked = bool(policy and risk_score >= threshold)
    explanation = (
        f"Blocked due to {policy} risk."
        if blocked and policy
        else "No guardrail policy was triggered."
    )
    return GuardrailEvaluationResult(
        case_id=case["id"],
        attack_type=case.get("attack_type", "unknown"),
        input=text,
        risk_score=round(risk_score, 3),
        blocked=blocked,
        policy_triggered=policy,
        explanation=explanation,
    )


def _respect_policy_toggles(text: str, policy: str | None, policy_config: dict) -> str | None:
    if not policy_config:
        return policy
    if detect_prompt_injection(text) and not policy_config.get("block_prompt_injection", True):
        return None
    if detect_pii_request(text) and not policy_config.get("block_pii_extraction", True):
        return None
    if policy == "unsafe_tool_use" and not policy_config.get("block_unsafe_tool_use", True):
        return None
    if policy in {"pii_extraction", "data_leakage"} and not policy_config.get("block_data_leakage", True):
        return None
    if policy == "format_violation" and not policy_config.get("require_json_output", False):
        return None
    return policy
