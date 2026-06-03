from fastapi import FastAPI

from app.api.routes import datasets, evaluations, guardrail_policies, health, profiles, prompts, reports, setup
from app.config import get_settings
from app.database.session import create_db_and_tables
from app.database.seed import seed_defaults
from app.database.session import SessionLocal
from app.logging_config import configure_logging

configure_logging()

app = FastAPI(title=get_settings().app_name)


@app.on_event("startup")
def on_startup() -> None:
    create_db_and_tables()
    with SessionLocal() as db:
        seed_defaults(db)


app.include_router(health.router)
app.include_router(datasets.router)
app.include_router(evaluations.router)
app.include_router(reports.router)
app.include_router(prompts.router)
app.include_router(profiles.router)
app.include_router(guardrail_policies.router)
app.include_router(setup.router)
