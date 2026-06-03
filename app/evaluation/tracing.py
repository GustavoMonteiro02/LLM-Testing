from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from app.config import get_settings


@contextmanager
def trace_evaluation_run(metadata: dict, api_key: str | None = None, project_name: str | None = None) -> Iterator[None]:
    settings = get_settings()
    resolved_api_key = api_key or settings.langchain_api_key
    if not resolved_api_key:
        yield
        return
    try:
        from langsmith import Client
        from langsmith.run_helpers import trace
    except ImportError as exc:
        raise RuntimeError("Install the langsmith package to enable LangSmith tracing.") from exc

    client = Client(api_key=resolved_api_key)
    with trace(
        "evaluation_run",
        run_type="chain",
        inputs=metadata,
        metadata=metadata,
        project_name=project_name or settings.langchain_project,
        client=client,
    ):
        yield


@contextmanager
def trace_evaluation_case(
    case_id: str,
    metadata: dict,
    api_key: str | None = None,
    project_name: str | None = None,
) -> Iterator[None]:
    settings = get_settings()
    resolved_api_key = api_key or settings.langchain_api_key
    if not resolved_api_key:
        yield
        return
    try:
        from langsmith import Client
        from langsmith.run_helpers import trace
    except ImportError as exc:
        raise RuntimeError("Install the langsmith package to enable LangSmith tracing.") from exc

    case_metadata = {"case_id": case_id, **metadata}
    client = Client(api_key=resolved_api_key)
    with trace(
        "evaluation_case",
        run_type="chain",
        inputs={"case_id": case_id},
        metadata=case_metadata,
        project_name=project_name or settings.langchain_project,
        client=client,
    ):
        yield
