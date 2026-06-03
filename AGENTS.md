# AGENTS.md

## Project Purpose

LLM Evaluation & Guardrails Lab is a portfolio project for production-oriented AI engineering. It demonstrates automated evaluation, prompt versioning, guardrails testing, RAG quality measurement, agent tool-use validation, cost tracking, observability-ready configuration, and regression comparison.

## Architecture Overview

- `app/api/routes`: FastAPI endpoints.
- `app/agents/graph.py`: LangGraph orchestration for evaluation runs.
- `app/evaluation`: runners, metrics, pricing, failure analysis, schemas.
- `app/guardrails`: policy and detection logic.
- `app/rag`: local retrieval plus Pinecone-backed vector retrieval.
- `app/tools`: deterministic local tools for agent evaluation.
- `app/database`: SQLAlchemy models, repositories, seed data, sessions.
- `app/reports`: Markdown and structured report generation.
- `frontend/streamlit_app.py`: Streamlit UI.
- `datasets`: local evaluation datasets.

## Main Modules

Use runners under `app/evaluation/runners` for new evaluation types. Keep route handlers thin and push behavior into reusable modules.

## Coding Standards

- Use type hints.
- Use Pydantic schemas for request/response contracts.
- Use SQLAlchemy for persistence.
- Prefer deterministic mock behavior for tests.
- Keep implementations simple, modular, and easy to explain.

## Testing Commands

- `make test`
- `python3 -m pytest`
- `make lint`

Tests must pass before completing changes.

## Environment Variables

Important optional variables:

- `DATABASE_URL`
- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_VERSION`
- `LANGCHAIN_TRACING_V2`
- `LANGCHAIN_API_KEY`
- `LANGCHAIN_PROJECT`
- `PINECONE_API_KEY`
- `PINECONE_INDEX_NAME`
- `PINECONE_NAMESPACE`
- `EMBEDDING_MODEL`
- `API_BASE_URL`

The app must work with empty external API keys in `model_provider=mock` and `retrieval_mode=mock`. Non-mock providers should fail with clear configuration errors, not silently fall back.

## Rules for Adding New Evaluation Types

- Add the type to `EvaluationType`.
- Add a runner under `app/evaluation/runners`.
- Keep mock mode deterministic.
- Add dataset validation rules.
- Add report/UI handling for case-level metadata.
- Add tests.

## Rules for Adding New Metrics

- Keep metrics small and individually testable.
- Store case-level metrics in JSON metadata when the schema would otherwise become noisy.
- Update reports and Streamlit tables when metrics are user-facing.

## Rules for Adding New Guardrails

- Add detection logic in `app/guardrails`.
- Add policy controls if users need to configure behavior.
- Include a clear failure category and suggested improvement.
- Add tests for risky and benign cases.

## Rules for Preserving Backwards Compatibility

- Do not break existing endpoints.
- Support legacy list-style datasets.
- Keep mock mode as the default.
- Avoid requiring external provider keys for tests.
- Preserve runtime use of prompt templates and guardrail policies when changing runners.
- Preserve server-side evaluation profile defaults and provider retry behavior.
- Keep tracing optional; tests must not require LangSmith credentials.

## Feature Guidance

When adding features, prefer simple, testable implementations over complex abstractions. This is a portfolio project intended to demonstrate AI engineering maturity.
