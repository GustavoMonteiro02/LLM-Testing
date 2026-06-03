from fastapi import APIRouter, HTTPException

from app.agents.graph import list_local_datasets, load_dataset, load_dataset_metadata
from app.evaluation.schemas import DatasetInfo, DatasetValidationRequest, DatasetValidationResponse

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
