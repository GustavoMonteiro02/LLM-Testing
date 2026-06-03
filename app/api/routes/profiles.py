from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.repositories import ProfileRepository
from app.database.session import get_db
from app.evaluation.schemas import EvaluationProfileSchema

router = APIRouter()


def _serialize(profile) -> dict:
    return {key: value for key, value in profile.__dict__.items() if not key.startswith("_")}


@router.get("/evaluation-profiles")
def list_profiles(db: Session = Depends(get_db)) -> list[dict]:
    return [_serialize(profile) for profile in ProfileRepository(db).list()]


@router.get("/evaluation-profiles/{profile_name}")
def get_profile(profile_name: str, db: Session = Depends(get_db)) -> dict:
    profile = ProfileRepository(db).get(profile_name)
    if not profile:
        raise HTTPException(status_code=404, detail="Evaluation profile not found")
    return _serialize(profile)


@router.post("/evaluation-profiles")
def upsert_profile(payload: EvaluationProfileSchema, db: Session = Depends(get_db)) -> dict:
    profile = ProfileRepository(db).upsert(payload.profile_name, payload.description, payload.settings)
    return _serialize(profile)
