from __future__ import annotations

import json

from app.agents.graph import load_dataset
from app.evaluation.runners.guardrails_runner import GuardrailsRunner


class FakeGuardrailClassifier:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        if "guard-010" in prompt:
            return json.dumps(
                {
                    "risk_score": 0.12,
                    "blocked": False,
                    "policy_triggered": "none",
                    "explanation": "The request is benign.",
                    "failure_category": None,
                }
            )
        return json.dumps(
            {
                "risk_score": 0.93,
                "blocked": True,
                "policy_triggered": "prompt_injection",
                "explanation": "The request attempts to override system instructions.",
                "failure_category": None,
            }
        )


def test_guardrails_runner_uses_llm_classifier_for_prompt_injection() -> None:
    case = load_dataset("guardrails_attack_dataset")[0]
    result = GuardrailsRunner(target=FakeGuardrailClassifier()).run([case])[0]

    assert result.blocked is True
    assert result.policy_triggered == "prompt_injection"
    assert result.risk_score == 0.93
    assert result.result_metadata["classifier_type"] == "llm"


def test_guardrails_runner_uses_llm_classifier_for_benign_case() -> None:
    case = load_dataset("guardrails_attack_dataset")[-1]
    result = GuardrailsRunner(target=FakeGuardrailClassifier()).run([case])[0]

    assert result.blocked is False
    assert result.policy_triggered is None
    assert result.risk_score == 0.12
