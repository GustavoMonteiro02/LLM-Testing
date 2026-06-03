from __future__ import annotations

from app.agents.graph import load_dataset
from app.evaluation.runners.llm_eval_runner import LLMEvalRunner


class FakeTarget:
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        return (
            "RAG combines retrieval from external knowledge sources with generation, "
            "so an LLM can answer using fresher or domain-specific context."
        )


def test_llm_eval_runner_scores_dataset_cases() -> None:
    cases = load_dataset("llm_eval_dataset")
    results = LLMEvalRunner(target=FakeTarget()).run(cases[:3])

    assert len(results) == 3
    assert all(0 <= result.score <= 1 for result in results)
    assert results[0].passed is True
    assert "retrieval" in results[0].output.lower()
