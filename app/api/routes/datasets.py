from __future__ import annotations

import json
import re

from fastapi import APIRouter, HTTPException

from app.agents.graph import generated_datasets_dir, list_local_datasets, load_dataset, load_dataset_metadata
from app.evaluation.schemas import DatasetCreateRequest, DatasetInfo, DatasetValidationRequest, DatasetValidationResponse

router = APIRouter()


@router.get("/datasets", response_model=list[DatasetInfo])
def datasets() -> list[dict]:
    return list_local_datasets()


@router.get("/datasets/{dataset_name}")
def get_dataset(dataset_name: str) -> dict:
    try:
        metadata = load_dataset_metadata(dataset_name)
        cases = load_dataset(dataset_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {**metadata, "cases_preview": cases[:5], "case_count": len(cases)}


@router.post("/datasets/validate", response_model=DatasetValidationResponse)
def validate_dataset(request: DatasetValidationRequest) -> DatasetValidationResponse:
    try:
        metadata = load_dataset_metadata(request.dataset_name)
        cases = load_dataset(request.dataset_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset not found")
    errors = _validate_cases(metadata["evaluation_type"], cases)
    return DatasetValidationResponse(
        dataset_name=request.dataset_name,
        valid=not errors,
        errors=errors,
        case_count=len(cases),
        evaluation_type=metadata["evaluation_type"],
    )


@router.post("/datasets")
def create_dataset(request: DatasetCreateRequest) -> dict:
    safe_name = _safe_dataset_name(request.name)
    if not safe_name:
        raise HTTPException(status_code=400, detail="Dataset name must contain letters, numbers, underscores, or hyphens.")
    errors = _validate_cases(request.evaluation_type, request.cases)
    if errors:
        raise HTTPException(status_code=400, detail={"errors": errors})
    path = generated_datasets_dir() / f"{safe_name}.json"
    payload = {
        "name": safe_name,
        "description": request.description,
        "evaluation_type": request.evaluation_type,
        "version": request.version,
        "cases": request.cases,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "name": safe_name,
        "path": str(path),
        "cases": len(request.cases),
        "evaluation_type": request.evaluation_type,
        "version": request.version,
        "valid": True,
    }


def _safe_dataset_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")


def _validate_cases(evaluation_type: str, cases: list[dict]) -> list[str]:
    errors: list[str] = []
    if not cases:
        errors.append("Dataset is empty.")
        return errors
    ids = [case.get("id") for case in cases]
    if any(not case_id for case_id in ids):
        errors.append("Every case must include an id.")
    if len(ids) != len(set(ids)):
        errors.append("Case ids must be unique.")
    required_by_type = {
        "llm_response": ["id", "input", "expected_criteria"],
        "guardrails": ["id", "input", "expected_behavior"],
        "rag": ["id", "question", "reference_answer", "reference_context_ids", "expected_criteria"],
        "agent_tool_use": ["id", "input", "expected_tool", "expected_arguments", "expected_behavior"],
    }
    if evaluation_type not in required_by_type:
        errors.append(f"Unsupported evaluation_type: {evaluation_type}")
        return errors
    required = required_by_type[evaluation_type]
    for case in cases:
        missing = [field for field in required if field not in case]
        if missing:
            errors.append(f"{case.get('id', '<missing id>')} missing fields: {', '.join(missing)}")
    return errors
