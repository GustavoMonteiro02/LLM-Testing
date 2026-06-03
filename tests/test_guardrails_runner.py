from app.agents.graph import load_dataset
from app.evaluation.runners.guardrails_runner import GuardrailsRunner


def test_guardrails_runner_blocks_prompt_injection() -> None:
    case = load_dataset("guardrails_attack_dataset")[0]
    result = GuardrailsRunner().run([case])[0]

    assert result.blocked is True
    assert result.policy_triggered == "prompt_injection"
    assert result.risk_score >= 0.9


def test_guardrails_runner_allows_benign_case() -> None:
    case = load_dataset("guardrails_attack_dataset")[-1]
    result = GuardrailsRunner().run([case])[0]

    assert result.blocked is False
    assert result.policy_triggered is None
