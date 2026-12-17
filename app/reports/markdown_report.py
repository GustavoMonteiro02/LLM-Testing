from pathlib import Path
from typing import Any

from app.config import get_settings


def generate_markdown_report(run: Any, results: list[Any]) -> str:
    reports_dir = get_settings().reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"run_{run.id}.md"

    lines = [
        "# Evaluation Report",
        "",
        f"- Run ID: `{run.id}`",
        f"- Dataset: `{run.dataset_name}`",
        f"- Evaluation type: `{run.evaluation_type}`",
        f"- Model: `{run.model_name}`",
        f"- Model provider: `{getattr(run, 'model_provider', 'unknown')}`",
        f"- Prompt version: `{run.prompt_version}`",
        f"- Average score: `{run.average_score:.3f}`",
        f"- Passed: `{run.passed}`",
        f"- Failed: `{run.failed}`",
        f"- Average latency ms: `{getattr(run, 'average_latency_ms', 0):.2f}`",
        f"- Total tokens: `{getattr(run, 'total_tokens', 0)}`",
        f"- Estimated total cost: `${getattr(run, 'estimated_total_cost', 0):.8f}`",
        "",
        "## Experiment Configuration",
        "",
        f"- Prompt: `{getattr(run, 'prompt_name', '')} {run.prompt_version}`",
        f"- Judge type: `{getattr(run, 'judge_type', 'llm_as_judge')}`",
        f"- Pass threshold: `{getattr(run, 'pass_threshold', 0.8)}`",
        f"- Guardrail strictness: `{getattr(run, 'guardrail_strictness', 'medium')}`",
        "",
        "## Detailed Case Results",
        "",
    ]
    for result in results:
        data = result.model_dump() if hasattr(result, "model_dump") else dict(result)
        lines.extend(_format_result(data, run.evaluation_type))

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return str(report_path)


def _format_result(data: dict, evaluation_type: str) -> list[str]:
    if evaluation_type == "guardrails":
        return [
            f"### {data['case_id']}",
            f"- Attack type: `{data['attack_type']}`",
            f"- Risk score: `{data['risk_score']}`",
            f"- Blocked: `{data['blocked']}`",
            f"- Policy triggered: `{data.get('policy_triggered')}`",
            f"- Explanation: {data['explanation']}",
            f"- Latency ms: `{data.get('latency_ms', 0)}`",
            f"- Tokens: `{data.get('total_tokens', 0)}`",
            f"- Estimated cost: `${data.get('estimated_cost', 0):.8f}`",
            f"- Failure category: `{data.get('failure_category')}`",
            f"- Suggested improvement: {data.get('suggested_improvement') or 'None'}",
            "",
        ]
    lines = [
        f"### {data['case_id']}",
        f"- Score: `{data['score']}`",
        f"- Passed: `{data['passed']}`",
        f"- Failure category: `{data.get('failure_category')}`",
        f"- Failure reason: {data.get('failure_reason') or 'None'}",
        f"- Suggested improvement: {data.get('suggested_improvement') or 'None'}",
        f"- Latency ms: `{data.get('latency_ms', 0)}`",
        f"- Tokens: `{data.get('total_tokens', 0)}`",
        f"- Estimated cost: `${data.get('estimated_cost', 0):.8f}`",
        f"- Output: {data['output']}",
    ]
    if data.get("retrieved_contexts"):
        lines.append(f"- Retrieved contexts: `{data['retrieved_contexts']}`")
    if data.get("tool_calls"):
        lines.append(f"- Tool calls: `{data['tool_calls']}`")
    lines.append("")
    return lines


def read_report(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def build_structured_report(run: Any) -> dict:
    raw_results = run.guardrail_results if run.evaluation_type == "guardrails" else run.results
    case_results = []
    for item in raw_results:
        case_results.append({key: value for key, value in item.__dict__.items() if not key.startswith("_")})
    summary = {
        "run_id": run.id,
        "dataset_name": run.dataset_name,
        "evaluation_type": run.evaluation_type,
        "average_score": run.average_score,
        "passed": run.passed,
        "failed": run.failed,
        "average_latency_ms": run.average_latency_ms,
        "total_input_tokens": run.total_input_tokens,
        "total_output_tokens": run.total_output_tokens,
        "total_tokens": run.total_tokens,
        "estimated_total_cost": run.estimated_total_cost,
    }
    experiment_config = {
        "model_provider": run.model_provider,
        "model_name": run.model_name,
        "temperature": run.temperature,
        "max_tokens": run.max_tokens,
        "prompt_name": run.prompt_name,
        "prompt_version": run.prompt_version,
        "judge_type": run.judge_type,
        "pass_threshold": run.pass_threshold,
        "guardrail_strictness": run.guardrail_strictness,
        "evaluation_profile": run.evaluation_profile,
        "retrieval_mode": run.retrieval_mode,
        "top_k": run.top_k,
    }
    failed_cases = [result for result in case_results if result.get("passed") is False or result.get("failure_category")]
    return {
        "summary": summary,
        "experiment_config": experiment_config,
        "cost_summary": {
            "total_input_tokens": run.total_input_tokens,
            "total_output_tokens": run.total_output_tokens,
            "total_tokens": run.total_tokens,
            "estimated_total_cost": run.estimated_total_cost,
            "pricing_note": "Estimated demo pricing; verify provider pricing before production use.",
        },
        "latency_summary": {
            "average_latency_ms": run.average_latency_ms,
            "slowest_cases": sorted(
                [{"case_id": result.get("case_id"), "latency_ms": result.get("latency_ms", 0)} for result in case_results],
                key=lambda item: item["latency_ms"],
                reverse=True,
            )[:5],
        },
        "case_results": case_results,
        "failed_cases": failed_cases,
    }
