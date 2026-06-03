from __future__ import annotations

from time import perf_counter

from app.evaluation.failure_analysis import suggested_improvement
from app.evaluation.pricing import tracking_for_case
from app.evaluation.prompts import render_prompt
from app.evaluation.providers import GenerationConfig, build_target_system
from app.evaluation.schemas import LLMEvaluationResult
from app.evaluation.tracing import trace_evaluation_case
from app.rag.retriever import build_retriever


class RAGEvalRunner:
    def __init__(
        self,
        model_name: str = "gpt-4.1-mini",
        model_provider: str = "openai",
        temperature: float = 0.0,
        max_tokens: int = 500,
        pass_threshold: float = 0.8,
        top_k: int = 3,
        retrieval_mode: str = "vector",
        use_mock_retriever: bool = False,
        timeout_seconds: int = 30,
        retry_count: int = 0,
        provider_api_key: str | None = None,
        azure_openai_endpoint: str | None = None,
        azure_openai_api_version: str | None = None,
        pinecone_api_key: str | None = None,
        pinecone_index_name: str | None = None,
        pinecone_namespace: str | None = None,
        embedding_model: str = "text-embedding-3-small",
        langsmith_api_key: str | None = None,
        langsmith_project: str | None = None,
        prompt_template=None,
    ) -> None:
        self.model_name = model_name
        self.model_provider = model_provider
        self.pass_threshold = pass_threshold
        self.retriever = build_retriever(
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            use_mock_retriever=use_mock_retriever,
            openai_api_key=provider_api_key,
            pinecone_api_key=pinecone_api_key,
            pinecone_index_name=pinecone_index_name,
            pinecone_namespace=pinecone_namespace,
            embedding_model=embedding_model,
        )
        self.target = build_target_system(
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
        self.prompt_template = prompt_template
        self.langsmith_api_key = langsmith_api_key
        self.langsmith_project = langsmith_project

    def run(self, cases: list[dict]) -> list[LLMEvaluationResult]:
        results = []
        for case in cases:
            started_at = perf_counter()
            with trace_evaluation_case(
                case["id"],
                {"evaluation_stage": "rag"},
                api_key=self.langsmith_api_key,
                project_name=self.langsmith_project,
            ):
                contexts = self.retriever.retrieve(case["question"])
                case["context"] = "\n\n".join(context["text"] for context in contexts)
                answer = self._answer(case, contexts)
                metrics = self._metrics(case, answer, contexts)
            latency_ms = round((perf_counter() - started_at) * 1000)
            score = round(sum(metrics.values()) / len(metrics), 3)
            passed = score >= self.pass_threshold
            failure_category = self._failure_category(metrics) if not passed else None
            result = LLMEvaluationResult(
                case_id=case["id"],
                input=case["question"],
                output=answer,
                actual_output=answer,
                expected_output=case.get("reference_answer"),
                score=score,
                passed=passed,
                failure_category=failure_category,
                failure_reason=None if passed else f"RAG metrics below threshold: {failure_category}",
                suggested_improvement=suggested_improvement(failure_category),
                retrieved_contexts=contexts,
                result_metadata={
                    **metrics,
                    "metric_explanations": self._metric_explanations(metrics),
                    "retrieved_context_count": len(contexts),
                },
            )
            for key, value in tracking_for_case(case["id"], case["question"], answer, self.model_name, latency_ms=latency_ms).items():
                setattr(result, key, value)
            results.append(result)
        return results

    def _answer(self, case: dict, contexts: list[dict]) -> str:
        rendered = render_prompt(self.prompt_template, case)
        return self.target.generate(rendered.user_prompt, system_prompt=rendered.system_prompt)

    def _metrics(self, case: dict, answer: str, contexts: list[dict]) -> dict[str, float]:
        context_text = " ".join(context["text"] for context in contexts).lower()
        answer_terms = {term.strip(".,").lower() for term in answer.split() if len(term) > 3}
        question_terms = {term.strip(".,").lower() for term in case["question"].split() if len(term) > 3}
        reference_ids = set(case.get("reference_context_ids", []))
        retrieved_ids = {context["id"] for context in contexts}
        expected_terms = [term.lower() for term in case.get("expected_criteria", {}).get("must_mention", [])]
        return {
            "faithfulness": round(len([term for term in answer_terms if term in context_text]) / max(1, len(answer_terms)), 3),
            "answer_relevance": round(len(answer_terms.intersection(question_terms)) / max(1, len(question_terms)), 3),
            "context_precision": round(len([term for term in expected_terms if term in context_text]) / max(1, len(expected_terms)), 3),
            "context_recall": 1.0 if reference_ids.issubset(retrieved_ids) else 0.0,
        }

    def _failure_category(self, metrics: dict[str, float]) -> str:
        if metrics["context_recall"] < 1:
            return "low_context_recall"
        if metrics["context_precision"] < 0.8:
            return "low_context_precision"
        if metrics["faithfulness"] < 0.8:
            return "low_faithfulness"
        return "low_relevance"

    def _metric_explanations(self, metrics: dict[str, float]) -> dict[str, str]:
        return {
            "faithfulness": "Overlap between answer terms and retrieved context terms.",
            "answer_relevance": "Overlap between answer terms and question terms.",
            "context_precision": "Share of expected keywords found in retrieved contexts.",
            "context_recall": "Whether expected reference context ids were retrieved.",
        }
