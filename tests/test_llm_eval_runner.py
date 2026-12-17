from __future__ import annotations

import json
import sys
import types

from app.agents.graph import load_dataset
from app.evaluation.providers import GenerationConfig, GeminiTargetSystem
from app.evaluation.runners.llm_eval_runner import LLMEvalRunner


class FakeTarget:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        if system_prompt and "expert evaluator" in system_prompt:
            score = 0.88 if "llm-001" in prompt else 0.76
            return json.dumps(
                {
                    "score": score,
                    "passed": score >= 0.8,
                    "failure_category": None,
                    "failure_reason": None,
                    "suggested_improvement": None,
                    "reasoning": "Case-specific judgment.",
                }
            )
        return (
            "RAG combines retrieval from external knowledge sources with generation, "
            "so an LLM can answer using fresher or domain-specific context."
        )


class FakeJudgeTarget(FakeTarget):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        if system_prompt and "expert evaluator" in system_prompt:
            return json.dumps(
                {
                    "score": 0.91,
                    "passed": True,
                    "failure_category": None,
                    "failure_reason": None,
                    "suggested_improvement": None,
                }
            )
        return super().generate(prompt, system_prompt)


def test_llm_eval_runner_scores_dataset_cases() -> None:
    cases = load_dataset("llm_eval_dataset")
    results = LLMEvalRunner(target=FakeTarget()).run(cases[:3])

    assert len(results) == 3
    assert all(0 <= result.score <= 1 for result in results)
    assert results[0].passed is True
    assert len({result.score for result in results}) > 1
    assert results[0].result_metadata["judge_type"] == "llm_as_judge"
    assert "retrieval" in results[0].output.lower()


def test_llm_eval_runner_uses_llm_judge_when_requested() -> None:
    cases = load_dataset("llm_eval_dataset")
    results = LLMEvalRunner(target=FakeJudgeTarget(), judge_type="llm_as_judge").run(cases[:1])

    assert results[0].score == 0.91
    assert results[0].passed is True
    assert results[0].result_metadata["judge_type"] == "llm_as_judge"
    assert results[0].result_metadata["judge_model"] == "gpt-4.1-mini"


def test_gemini_target_system_generates_with_google_genai_sdk(monkeypatch) -> None:
    captured = {}

    class FakeModels:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return types.SimpleNamespace(text="Gemini response")

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            captured["api_key"] = api_key
            self.models = FakeModels()

    google_module = types.ModuleType("google")
    genai_module = types.ModuleType("google.genai")
    genai_module.Client = FakeClient
    google_module.genai = genai_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", genai_module)

    target = GeminiTargetSystem(
        GenerationConfig(
            model_provider="gemini",
            model_name="gemini-2.5-flash",
            provider_api_key="test-gemini",
            temperature=0.2,
            max_tokens=123,
        )
    )

    output = target.generate("Say hello", system_prompt="Be brief")

    assert output == "Gemini response"
    assert captured["api_key"] == "test-gemini"
    assert captured["model"] == "gemini-2.5-flash"
    assert captured["contents"] == "Be brief\n\nSay hello"
    assert captured["config"]["temperature"] == 0.2
    assert captured["config"]["max_output_tokens"] == 123
