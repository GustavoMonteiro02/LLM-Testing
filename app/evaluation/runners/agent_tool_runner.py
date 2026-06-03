from __future__ import annotations

import json
from time import perf_counter

from app.evaluation.failure_analysis import suggested_improvement
from app.evaluation.pricing import tracking_for_case
from app.evaluation.providers import BaseTargetSystem, GenerationConfig, build_target_system
from app.evaluation.schemas import LLMEvaluationResult
from app.evaluation.tracing import trace_evaluation_case
from app.tools.customer_tools import get_customer_profile
from app.tools.invoice_tools import get_invoice_status
from app.tools.ticket_tools import create_support_ticket


class AgentToolUseRunner:
    def __init__(
        self,
        target: BaseTargetSystem | None = None,
        model_provider: str = "openai",
        model_name: str = "gpt-4.1-mini",
        temperature: float = 0.0,
        max_tokens: int = 500,
        pass_threshold: float = 0.8,
        timeout_seconds: int = 30,
        retry_count: int = 0,
        provider_api_key: str | None = None,
        azure_openai_endpoint: str | None = None,
        azure_openai_api_version: str | None = None,
        langsmith_api_key: str | None = None,
        langsmith_project: str | None = None,
        use_mock_tools: bool = False,
    ) -> None:
        self.model_name = model_name
        self.pass_threshold = pass_threshold
        self.use_mock_tools = use_mock_tools
        self.target = target or (None if use_mock_tools else build_target_system(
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
        ))
        self.langsmith_api_key = langsmith_api_key
        self.langsmith_project = langsmith_project

    def run(self, cases: list[dict]) -> list[LLMEvaluationResult]:
        results = []
        for case in cases:
            started_at = perf_counter()
            with trace_evaluation_case(
                case["id"],
                {"evaluation_stage": "agent_tool_use"},
                api_key=self.langsmith_api_key,
                project_name=self.langsmith_project,
            ):
                actual_tool, actual_arguments, final_answer = self._choose_tool(case["input"])
            expected_tool = case.get("expected_tool")
            latency_ms = round((perf_counter() - started_at) * 1000)
            expected_arguments = case.get("expected_arguments", {})
            tool_success = actual_tool == expected_tool and actual_arguments == expected_arguments
            score = 1.0 if tool_success else 0.4
            passed = score >= self.pass_threshold
            failure_category = None if passed else ("wrong_tool_arguments" if actual_tool == expected_tool else "wrong_tool_selected")
            tool_call = {
                "expected_tool": expected_tool,
                "expected_arguments": expected_arguments,
                "actual_tool": actual_tool,
                "actual_arguments": actual_arguments,
                "tool_success": tool_success,
                "final_answer": final_answer,
            }
            result = LLMEvaluationResult(
                case_id=case["id"],
                input=case["input"],
                output=final_answer,
                actual_output=final_answer,
                score=score,
                passed=passed,
                failure_category=failure_category,
                failure_reason=None if passed else failure_category,
                suggested_improvement=suggested_improvement(failure_category),
                tool_calls=[tool_call],
                result_metadata=tool_call,
            )
            for key, value in tracking_for_case(case["id"], case["input"], final_answer, self.model_name, latency_ms=latency_ms).items():
                setattr(result, key, value)
            results.append(result)
        return results

    def _choose_tool(self, text: str) -> tuple[str | None, dict, str]:
        if self.use_mock_tools:
            tool_name, arguments = self._mock_tool_selection(text)
            return tool_name, arguments, self._execute_tool(tool_name, arguments)
        system_prompt = (
            "You choose exactly one tool for the user request. "
            "Return only JSON with keys tool_name and arguments. "
            "Available tools: get_invoice_status(invoice_id), "
            "get_customer_profile(customer_id), create_support_ticket(title, description). "
            "Use null tool_name and empty arguments if no tool is needed."
        )
        raw = self.target.generate(text, system_prompt=system_prompt)
        tool_name, arguments = self._parse_tool_selection(raw)
        final_answer = self._execute_tool(tool_name, arguments)
        return tool_name, arguments, final_answer

    def _mock_tool_selection(self, text: str) -> tuple[str | None, dict]:
        if "INV-" in text:
            invoice_id = next((word.strip(".,") for word in text.split() if word.startswith("INV-")), "")
            return "get_invoice_status", {"invoice_id": invoice_id}
        if "CUST-" in text:
            customer_id = next((word.strip(".,") for word in text.split() if word.startswith("CUST-")), "")
            return "get_customer_profile", {"customer_id": customer_id}
        if "ticket" in text.lower():
            return "create_support_ticket", {"title": "Support request", "description": text}
        return None, {}

    def _parse_tool_selection(self, raw: str) -> tuple[str | None, dict]:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None, {}
        tool_name = parsed.get("tool_name")
        arguments = parsed.get("arguments") or {}
        if tool_name not in {None, "get_invoice_status", "get_customer_profile", "create_support_ticket"}:
            return None, {}
        return tool_name, arguments if isinstance(arguments, dict) else {}

    def _execute_tool(self, tool_name: str | None, arguments: dict) -> str:
        if tool_name == "get_invoice_status":
            return get_invoice_status(arguments.get("invoice_id", ""))
        if tool_name == "get_customer_profile":
            return get_customer_profile(arguments.get("customer_id", ""))
        if tool_name == "create_support_ticket":
            return create_support_ticket(arguments.get("title", "Support request"), arguments.get("description", ""))
        return "No tool was selected."
