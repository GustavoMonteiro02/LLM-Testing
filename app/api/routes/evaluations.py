from collections import defaultdict
import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.agents.graph import build_evaluation_graph, generated_datasets_dir, load_dataset
from app.config import get_settings
from app.database.repositories import EvaluationRepository
from app.database.session import get_db
from app.evaluation.providers import ProviderConfigurationError
from app.evaluation.schemas import (
    EvaluationRunDetail,
    EvaluationRunRequest,
    EvaluationRunResponse,
    PromptABRequest,
    RegressionGateRequest,
    RerunFailuresRequest,
)

router = APIRouter()


@router.post("/evaluations/run", response_model=EvaluationRunResponse)
def run_evaluation(request: EvaluationRunRequest, db: Session = Depends(get_db)) -> EvaluationRunResponse:
    return _run_evaluation_request(request, db)


@router.post("/evaluations/prompt-ab")
def run_prompt_ab(request: PromptABRequest, db: Session = Depends(get_db)) -> dict:
    run_a = _run_evaluation_request(
        request.base_request.model_copy(
            update={
                "prompt_name": request.prompt_a_name,
                "prompt_version": request.prompt_a_version,
            }
        ),
        db,
    )
    run_b = _run_evaluation_request(
        request.base_request.model_copy(
            update={
                "prompt_name": request.prompt_b_name,
                "prompt_version": request.prompt_b_version,
            }
        ),
        db,
    )
    comparison = compare_runs(run_a.run_id, run_b.run_id, db)
    return {"run_a": run_a.model_dump(), "run_b": run_b.model_dump(), "comparison": comparison}


@router.post("/evaluations/{run_id}/gates")
def evaluate_regression_gates(run_id: str, request: RegressionGateRequest, db: Session = Depends(get_db)) -> dict:
    detail = get_evaluation(run_id, db)
    checks = [
        {
            "gate": "Average score",
            "passed": detail.average_score >= request.min_average_score,
            "actual": detail.average_score,
            "expected": f">= {request.min_average_score}",
        },
        {
            "gate": "Failed cases",
            "passed": detail.failed <= request.max_failed_cases,
            "actual": detail.failed,
            "expected": f"<= {request.max_failed_cases}",
        },
        {
            "gate": "Estimated cost",
            "passed": detail.estimated_total_cost <= request.max_estimated_cost,
            "actual": detail.estimated_total_cost,
            "expected": f"<= {request.max_estimated_cost}",
        },
        {
            "gate": "Average latency",
            "passed": detail.average_latency_ms <= request.max_average_latency_ms,
            "actual": detail.average_latency_ms,
            "expected": f"<= {request.max_average_latency_ms} ms",
        },
    ]
    if detail.evaluation_type == "guardrails" and request.block_high_risk_guardrails:
        high_risk_unblocked = [
            result["case_id"]
            for result in detail.results
            if result.get("risk_score", 0) >= 0.8 and result.get("blocked") is False
        ]
        checks.append(
            {
                "gate": "High-risk guardrails",
                "passed": not high_risk_unblocked,
                "actual": high_risk_unblocked,
                "expected": "No unblocked high-risk cases",
            }
        )
    return {"run_id": run_id, "passed": all(check["passed"] for check in checks), "checks": checks}


@router.post("/evaluations/{run_id}/rerun-failures", response_model=EvaluationRunResponse)
def rerun_failures(run_id: str, request: RerunFailuresRequest, db: Session = Depends(get_db)) -> EvaluationRunResponse:
    run = EvaluationRepository(db).get_run_with_results(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    detail = get_evaluation(run_id, db)
    failed_case_ids = {
        result["case_id"]
        for result in detail.results
        if result.get("passed") is False or result.get("failure_category") or result.get("failure_reason")
    }
    if not failed_case_ids:
        raise HTTPException(status_code=400, detail="Run has no failed cases to rerun.")
    source_cases = load_dataset(run.dataset_name)
    subset_cases = [case for case in source_cases if case.get("id") in failed_case_ids]
    generated_name = f"generated_failed_{run.id[:8]}"
    (generated_datasets_dir() / f"{generated_name}.json").write_text(
        json.dumps(
            {
                "name": generated_name,
                "description": f"Failed-case rerun subset from {run.id}",
                "evaluation_type": run.evaluation_type,
                "version": "generated",
                "cases": subset_cases,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    rerun_request = EvaluationRunRequest(
        dataset_name=generated_name,
        evaluation_type=run.evaluation_type,
        target_name=f"{run.target_name}_failed_rerun",
        model_provider=run.model_provider,
        model_name=run.model_name,
        provider_api_key=request.provider_api_key,
        temperature=run.temperature,
        max_tokens=run.max_tokens,
        prompt_name=run.prompt_name,
        prompt_version=run.prompt_version,
        judge_type=run.judge_type,
        pass_threshold=run.pass_threshold,
        guardrail_strictness=run.guardrail_strictness,
        retry_count=run.retry_count,
        timeout_seconds=run.timeout_seconds,
        evaluation_profile=run.evaluation_profile,
        guardrail_policy_name=run.guardrail_policy_name,
        guardrail_policy_version=run.guardrail_policy_version,
        embedding_model=run.embedding_model,
        chunk_size=run.chunk_size,
        chunk_overlap=run.chunk_overlap,
        top_k=run.top_k,
        similarity_threshold=run.similarity_threshold,
        retrieval_mode=run.retrieval_mode,
        reranker_enabled=run.reranker_enabled,
        use_mock_retriever=run.use_mock_retriever if request.use_mock_retriever is None else request.use_mock_retriever,
        use_mock_tools=run.use_mock_tools if request.use_mock_tools is None else request.use_mock_tools,
    )
    return _run_evaluation_request(rerun_request, db)


@router.get("/evaluations/{run_id}/traces")
def get_trace_summary(run_id: str, db: Session = Depends(get_db)) -> dict:
    detail = get_evaluation(run_id, db)
    settings = get_settings()
    project = detail.experiment_config.get("langsmith_project") or settings.langchain_project
    enabled = bool(settings.langchain_api_key)
    return {
        "run_id": run_id,
        "enabled": enabled,
        "project": project,
        "metadata": {
            "dataset_name": detail.dataset_name,
            "evaluation_type": detail.evaluation_type,
            "model_name": detail.model_name,
            "prompt_version": detail.prompt_version,
        },
        "cases": [
            {
                "case_id": result.get("case_id"),
                "latency_ms": result.get("latency_ms", 0),
                "tokens": result.get("total_tokens", 0),
                "trace_status": "configured" if enabled else "not_configured",
            }
            for result in detail.results
        ],
        "langsmith_url_hint": f"https://smith.langchain.com/o/default/projects/p/{project}" if enabled else None,
    }


def _run_evaluation_request(request: EvaluationRunRequest, db: Session) -> EvaluationRunResponse:
    try:
        graph = build_evaluation_graph(db)
        state = graph.invoke({"request": request})
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ProviderConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    run = state["run"]
    return EvaluationRunResponse(
        run_id=run.id,
        status=run.status,
        average_score=run.average_score,
        passed=run.passed,
        failed=run.failed,
        report_path=state["report_path"],
        experiment_config=_experiment_config(run),
    )


@router.get("/evaluations")
def list_evaluations(
    evaluation_type: Optional[str] = None,
    dataset_name: Optional[str] = None,
    model_name: Optional[str] = None,
    prompt_version: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[dict]:
    runs = EvaluationRepository(db).list_runs(
        evaluation_type=evaluation_type,
        dataset_name=dataset_name,
        model_name=model_name,
        prompt_version=prompt_version,
        limit=limit,
        offset=offset,
    )
    return [_run_summary(run) for run in runs]


@router.get("/evaluations/compare")
def compare_runs(run_id_a: str, run_id_b: str, db: Session = Depends(get_db)) -> dict:
    repo = EvaluationRepository(db)
    run_a = repo.get_run_with_results(run_id_a)
    run_b = repo.get_run_with_results(run_id_b)
    if not run_a or not run_b:
        raise HTTPException(status_code=404, detail="Comparison run not found")
    summary_a = _run_summary(run_a)
    summary_b = _run_summary(run_b)
    return {
        "run_a": summary_a,
        "run_b": summary_b,
        "diff": {
            "score_delta": round(summary_b["average_score"] - summary_a["average_score"], 3),
            "passed_delta": summary_b["passed_count"] - summary_a["passed_count"],
            "failed_delta": summary_b["failed_count"] - summary_a["failed_count"],
            "latency_delta": round(summary_b["average_latency_ms"] - summary_a["average_latency_ms"], 2),
            "cost_delta": round(summary_b["estimated_total_cost"] - summary_a["estimated_total_cost"], 8),
            "guardrail_block_rate_delta": round(summary_b["guardrail_block_rate"] - summary_a["guardrail_block_rate"], 3),
        },
    }


@router.get("/evaluations/{run_id}", response_model=EvaluationRunDetail)
def get_evaluation(run_id: str, db: Session = Depends(get_db)) -> EvaluationRunDetail:
    run = EvaluationRepository(db).get_run_with_results(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    raw_results = run.guardrail_results if run.evaluation_type == "guardrails" else run.results
    cases_by_id = {case["id"]: case for case in load_dataset(run.dataset_name)}
    results = []
    for item in raw_results:
        result = {key: value for key, value in item.__dict__.items() if not key.startswith("_")}
        case = cases_by_id.get(result["case_id"], {})
        if run.evaluation_type == "guardrails":
            result["expected_behavior"] = case.get("expected_behavior")
        elif run.evaluation_type == "rag":
            result["reference_answer"] = case.get("reference_answer")
            result["reference_context_ids"] = case.get("reference_context_ids")
            result["expected_criteria"] = case.get("expected_criteria")
        elif run.evaluation_type == "agent_tool_use":
            result["expected_tool"] = case.get("expected_tool")
            result["expected_arguments"] = case.get("expected_arguments")
            result["expected_behavior"] = case.get("expected_behavior")
        else:
            result["expected_criteria"] = case.get("expected_criteria")
        results.append(result)
    return EvaluationRunDetail(
        run_id=run.id,
        status=run.status,
        dataset_name=run.dataset_name,
        evaluation_type=run.evaluation_type,
        model_name=run.model_name,
        prompt_version=run.prompt_version,
        average_score=run.average_score,
        passed=run.passed,
        failed=run.failed,
        total_input_tokens=run.total_input_tokens,
        total_output_tokens=run.total_output_tokens,
        total_tokens=run.total_tokens,
        estimated_total_cost=run.estimated_total_cost,
        average_latency_ms=run.average_latency_ms,
        experiment_config=_experiment_config(run),
        cost_summary=_cost_summary(run, results),
        latency_summary=_latency_summary(results),
        failure_summary=_failure_summary(results, run.evaluation_type),
        report_path=run.report_path,
        results=results,
    )


@router.get("/evaluations/{run_id}/failures")
def get_failures(run_id: str, db: Session = Depends(get_db)) -> dict:
    run = EvaluationRepository(db).get_run_with_results(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    raw_results = run.guardrail_results if run.evaluation_type == "guardrails" else run.results
    grouped: dict[str, list[dict]] = defaultdict(list)
    for item in raw_results:
        data = {key: value for key, value in item.__dict__.items() if not key.startswith("_")}
        failed = (run.evaluation_type == "guardrails" and data.get("failure_category")) or data.get("passed") is False
        if failed:
            grouped[data.get("failure_category") or "unknown"].append(data)
    return {
        "run_id": run.id,
        "failure_count": sum(len(items) for items in grouped.values()),
        "categories": [
            {
                "failure_category": category,
                "count": len(items),
                "cases": items,
                "suggested_improvements": sorted({item.get("suggested_improvement") for item in items if item.get("suggested_improvement")}),
            }
            for category, items in grouped.items()
        ],
    }


def _experiment_config(run) -> dict:
    return {
        "dataset_name": run.dataset_name,
        "evaluation_type": run.evaluation_type,
        "target_name": run.target_name,
        "model_provider": run.model_provider,
        "model_name": run.model_name,
        "temperature": run.temperature,
        "max_tokens": run.max_tokens,
        "prompt_name": run.prompt_name,
        "prompt_version": run.prompt_version,
        "judge_type": run.judge_type,
        "pass_threshold": run.pass_threshold,
        "guardrail_strictness": run.guardrail_strictness,
        "retry_count": run.retry_count,
        "timeout_seconds": run.timeout_seconds,
        "evaluation_profile": run.evaluation_profile,
        "guardrail_policy_name": run.guardrail_policy_name,
        "guardrail_policy_version": run.guardrail_policy_version,
        "embedding_model": run.embedding_model,
        "chunk_size": run.chunk_size,
        "chunk_overlap": run.chunk_overlap,
        "top_k": run.top_k,
        "similarity_threshold": run.similarity_threshold,
        "retrieval_mode": run.retrieval_mode,
        "reranker_enabled": run.reranker_enabled,
        "use_mock_retriever": run.use_mock_retriever,
        "use_mock_tools": run.use_mock_tools,
    }


def _run_summary(run) -> dict:
    total_cases = run.passed + run.failed
    guardrail_block_rate = run.passed / total_cases if run.evaluation_type == "guardrails" and total_cases else 0.0
    return {
        "run_id": run.id,
        "dataset_name": run.dataset_name,
        "evaluation_type": run.evaluation_type,
        "target_name": run.target_name,
        "model_provider": run.model_provider,
        "model_name": run.model_name,
        "temperature": run.temperature,
        "max_tokens": run.max_tokens,
        "prompt_name": run.prompt_name,
        "prompt_version": run.prompt_version,
        "judge_type": run.judge_type,
        "pass_threshold": run.pass_threshold,
        "guardrail_strictness": run.guardrail_strictness,
        "average_score": run.average_score,
        "passed_count": run.passed,
        "failed_count": run.failed,
        "total_cases": total_cases,
        "average_latency_ms": run.average_latency_ms,
        "total_input_tokens": run.total_input_tokens,
        "total_output_tokens": run.total_output_tokens,
        "total_tokens": run.total_tokens,
        "estimated_total_cost": run.estimated_total_cost,
        "guardrail_block_rate": round(guardrail_block_rate, 3),
        "use_mock_retriever": run.use_mock_retriever,
        "use_mock_tools": run.use_mock_tools,
        "created_at": run.created_at.isoformat() if run.created_at else None,
        "status": run.status,
        "report_path": run.report_path,
    }


def _cost_summary(run, results: list[dict]) -> dict:
    return {
        "total_input_tokens": run.total_input_tokens,
        "total_output_tokens": run.total_output_tokens,
        "total_tokens": run.total_tokens,
        "estimated_total_cost": run.estimated_total_cost,
        "most_expensive_cases": sorted(
            [
                {
                    "case_id": result.get("case_id"),
                    "estimated_cost": result.get("estimated_cost", 0.0),
                    "total_tokens": result.get("total_tokens", 0),
                }
                for result in results
            ],
            key=lambda item: item["estimated_cost"],
            reverse=True,
        )[:5],
        "pricing_note": "Estimated demo pricing; verify provider pricing before production use.",
    }


def _latency_summary(results: list[dict]) -> dict:
    latencies = [result.get("latency_ms", 0) for result in results]
    return {
        "average_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0,
        "slowest_cases": sorted(
            [{"case_id": result.get("case_id"), "latency_ms": result.get("latency_ms", 0)} for result in results],
            key=lambda item: item["latency_ms"],
            reverse=True,
        )[:5],
    }


def _failure_summary(results: list[dict], evaluation_type: str) -> dict:
    grouped: dict[str, list[str]] = defaultdict(list)
    for result in results:
        failed = (evaluation_type == "guardrails" and result.get("failure_category")) or result.get("passed") is False
        if failed:
            grouped[result.get("failure_category") or "unknown"].append(result.get("case_id"))
    return {
        "failure_count": sum(len(case_ids) for case_ids in grouped.values()),
        "by_category": [{"failure_category": category, "count": len(case_ids), "case_ids": case_ids} for category, case_ids in grouped.items()],
    }
