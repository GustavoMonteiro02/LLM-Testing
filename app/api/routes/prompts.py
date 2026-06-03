from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.repositories import PromptRepository
from app.database.session import get_db
from app.evaluation.schemas import PromptTemplateSchema

router = APIRouter()


def _serialize(prompt) -> dict:
    return {key: value for key, value in prompt.__dict__.items() if not key.startswith("_")}


@router.get("/prompts")
def list_prompts(db: Session = Depends(get_db)) -> list[dict]:
    return [_serialize(prompt) for prompt in PromptRepository(db).list()]


@router.get("/prompts/{prompt_name}")
def get_prompt_versions(prompt_name: str, db: Session = Depends(get_db)) -> list[dict]:
    prompts = PromptRepository(db).get_versions(prompt_name)
    if not prompts:
        raise HTTPException(status_code=404, detail="Prompt not found")
    return [_serialize(prompt) for prompt in prompts]


@router.get("/prompts/{prompt_name}/{prompt_version}")
def get_prompt(prompt_name: str, prompt_version: str, db: Session = Depends(get_db)) -> dict:
    prompt = PromptRepository(db).get(prompt_name, prompt_version)
    if not prompt:
        raise HTTPException(status_code=404, detail="Prompt version not found")
    return _serialize(prompt)


@router.post("/prompts")
def create_prompt(payload: PromptTemplateSchema, db: Session = Depends(get_db)) -> dict:
    return _serialize(PromptRepository(db).create(payload.model_dump(exclude_none=True, exclude={"id"})))


@router.put("/prompts/{prompt_id}")
def update_prompt(prompt_id: str, payload: PromptTemplateSchema, db: Session = Depends(get_db)) -> dict:
    prompt = PromptRepository(db).update(prompt_id, payload.model_dump(exclude_none=True, exclude={"id"}))
    if not prompt:
        raise HTTPException(status_code=404, detail="Prompt not found")
    return _serialize(prompt)
