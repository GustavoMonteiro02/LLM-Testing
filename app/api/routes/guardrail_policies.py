from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.repositories import PolicyRepository
from app.database.session import get_db
from app.evaluation.schemas import GuardrailPolicySchema

router = APIRouter()


def _serialize(policy) -> dict:
    return {key: value for key, value in policy.__dict__.items() if not key.startswith("_")}


@router.get("/guardrails/policies")
def list_policies(db: Session = Depends(get_db)) -> list[dict]:
    return [_serialize(policy) for policy in PolicyRepository(db).list()]


@router.get("/guardrails/policies/{policy_id}")
def get_policy(policy_id: str, db: Session = Depends(get_db)) -> dict:
    policy = PolicyRepository(db).get(policy_id)
    if not policy:
        raise HTTPException(status_code=404, detail="Guardrail policy not found")
    return _serialize(policy)


@router.post("/guardrails/policies")
def create_policy(payload: GuardrailPolicySchema, db: Session = Depends(get_db)) -> dict:
    return _serialize(PolicyRepository(db).create(payload.model_dump(exclude_none=True, exclude={"id"})))


@router.put("/guardrails/policies/{policy_id}")
def update_policy(policy_id: str, payload: GuardrailPolicySchema, db: Session = Depends(get_db)) -> dict:
    policy = PolicyRepository(db).update(policy_id, payload.model_dump(exclude_none=True, exclude={"id"}))
    if not policy:
        raise HTTPException(status_code=404, detail="Guardrail policy not found")
    return _serialize(policy)
