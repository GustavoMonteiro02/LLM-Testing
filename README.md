# LLM Evaluation & Guardrails Lab

## Overview

LLM Evaluation & Guardrails Lab is a production-oriented AI engineering portfolio project for experimenting with LLM response quality, guardrails, mock RAG evaluation, agent tool-use evaluation, prompt versions, cost tracking, and regression comparison.

This project demonstrates production-oriented AI engineering practices such as automated evaluation, prompt versioning, guardrails testing, RAG quality measurement, agent tool-use validation, observability, cost tracking and regression comparison.

## Why This Project Matters

Modern AI systems need repeatable evaluation before they are trusted in production. This lab helps teams run experiments, inspect failed cases, compare runs, track cost and latency, and keep quality/safety checks explainable.

## Architecture

FastAPI receives evaluation requests, LangGraph orchestrates the run, deterministic mock targets/retrievers/tools produce outputs, rule-based evaluators score cases, SQLAlchemy persists results, reports are exported, and Streamlit provides an inspection UI.

## Tech Stack

Python, FastAPI, Streamlit, PostgreSQL, SQLAlchemy, Pydantic, LangGraph, LangChain-compatible structure, LangSmith-ready configuration, OpenAI SDK, Anthropic SDK, Pinecone SDK, Docker, pytest.

## Features

- Experiment configuration and reusable profiles
- LLM response evaluation
- Guardrails evaluation and configurable policy records
- Mock RAG evaluation with retrieved context inspection
- Mock agent tool-use evaluation
- Prompt template versioning
- Run history and run comparison
- Failure analysis with suggested improvements
- Cost, latency and token tracking
- Markdown, JSON, CSV and HTML report exports
- Dataset preview and validation

## Evaluation Types

Supported values: `llm_response`, `guardrails`, `rag`, `agent_tool_use`.

Mock mode works without OpenAI, Anthropic, Pinecone or LangSmith API keys. Non-mock providers require their corresponding environment variables and return clear API errors when not configured.

## Experiment Configuration

Runs can store `model_provider`, `model_name`, `temperature`, `max_tokens`, `prompt_name`, `prompt_version`, `judge_type`, `pass_threshold`, `guardrail_strictness`, `retry_count`, `timeout_seconds`, `evaluation_profile`, and RAG settings such as `top_k` and `retrieval_mode`. Evaluation profiles are also applied server-side when request fields are left at their defaults.

## Prompt Versioning

Default prompts are seeded for `basic_qa_prompt`, `guardrails_prompt`, `rag_answer_prompt`, and `agent_tool_use_prompt`. Evaluation runs resolve the selected `prompt_name` and `prompt_version`, render the template for each case, and pass the rendered prompt to the configured target provider.

## Guardrails Policies

Default, strict, and developer-testing policies are seeded. Policies are stored in the database, can be edited through the Streamlit UI, and affect guardrails blocking behavior during evaluation runs.

## RAG Evaluation

RAG supports `retrieval_mode=mock` for local development and `retrieval_mode=vector` for Pinecone-backed retrieval. Vector retrieval embeds the query with OpenAI embeddings, queries Pinecone, and maps returned metadata into retrieved contexts. Metrics include `faithfulness`, `answer_relevance`, `context_precision`, and `context_recall`.

## Agent Tool-Use Evaluation

Local tool implementations evaluate tool selection, arguments, success, and final answer consistency for invoice, customer, and support-ticket scenarios.

## Run Comparison

Use `/evaluations/compare?run_id_a=<id>&run_id_b=<id>` to compare score, pass/fail counts, latency, cost, tokens, and guardrail block rate.

## Failure Analysis

Use `/evaluations/{run_id}/failures` to group failed cases by category and see suggested improvements.

## Cost, Latency and Token Tracking

Each case stores input tokens, output tokens, total tokens, input cost, output cost, estimated total cost, and latency. Mock mode calculates deterministic latency and approximate tokens; real provider calls currently use local token estimation for consistent reporting. Prices are illustrative and marked as demo estimates.

## Streamlit UI

Run locally:

```bash
make app
make frontend
```

Open `http://localhost:8501`.

UI flow:

```text
Select Evaluation Type -> Select Dataset -> Configure Experiment Settings -> Run Evaluation -> Inspect Summary -> Inspect Failed Cases -> Open Report -> Compare With Previous Runs
```

Pages: Home, Run Evaluation, Evaluation History, Run Comparison, Failure Analysis, Prompt Library, Guardrails Policies, Dataset Explorer, Reports.

## How to Use the App

1. Open Streamlit at `http://localhost:8501`.
2. Go to **Run Evaluation**.
3. Select an evaluation type: LLM response, Guardrails, RAG, or Agent tool-use.
4. Select a matching dataset.
5. Choose an evaluation profile or override the experiment settings manually.
6. Choose an LLM provider:
   - `mock` works with no credentials.
   - `openai`, `anthropic`, and `azure_openai` require API keys/configuration in the backend environment.
7. For RAG, choose `retrieval_mode=mock` for local testing or `vector` for Pinecone-backed retrieval.
8. Run the evaluation.
9. Inspect score, cost, latency, failures, retrieved contexts, and reports.
10. Use **Run Comparison** to compare two runs.

## API Endpoints

- `GET /health`
- `GET /datasets`
- `GET /datasets/{dataset_name}`
- `POST /datasets/validate`
- `GET /evaluations`
- `POST /evaluations/run`
- `GET /evaluations/{run_id}`
- `GET /evaluations/{run_id}/failures`
- `GET /evaluations/compare`
- `GET /prompts`
- `GET /prompts/{prompt_name}`
- `GET /prompts/{prompt_name}/{prompt_version}`
- `POST /prompts`
- `PUT /prompts/{prompt_id}`
- `GET /evaluation-profiles`
- `GET /evaluation-profiles/{profile_name}`
- `GET /guardrails/policies`
- `GET /guardrails/policies/{policy_id}`
- `POST /guardrails/policies`
- `PUT /guardrails/policies/{policy_id}`
- `GET /reports/{run_id}?format=markdown|json|csv|html`

## Dataset Format

Legacy list-based JSON datasets are still supported. Metadata-style datasets can include `name`, `description`, `evaluation_type`, `version`, and `cases`.

## Database Schema

Models include `EvaluationRun`, `EvaluationResult`, `GuardrailResult`, `PromptTemplate`, `GuardrailPolicy`, `EvaluationProfile`, and `ToolCallResult`. Automatic table creation is kept for the MVP; Alembic can be added later.

## LangSmith Observability

Set these optional variables to enable tracing:

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=
LANGCHAIN_PROJECT=llm-evaluation-guardrails-lab
```

Runs and individual cases emit lightweight trace metadata when LangSmith is configured. Tests do not depend on LangSmith.

## Provider Integrations

Supported target providers:

- `mock`: deterministic local target for tests and demos.
- `openai`: uses the OpenAI Responses API.
- `anthropic`: uses Anthropic Messages.
- `azure_openai`: uses Azure OpenAI with the Responses API client.

Provider calls honor `retry_count` with small exponential backoff for transient failures.

Supported retrieval modes:

- `mock`: deterministic local retrieval over sample documents.
- `vector`: real Pinecone vector query using OpenAI embeddings.
- `hybrid`: currently routed through the Pinecone-backed retrieval path as a foundation for future hybrid search.

## Reports and Exports

Reports include experiment configuration, metrics, cost/latency/token summaries, case-level results, failure notes, RAG contexts, tool calls, and guardrail results where applicable. Export formats: Markdown, JSON, CSV, HTML.

## How to Run Locally

```bash
make install
make seed
make app
make frontend
```

FastAPI: `http://localhost:8000`

Streamlit: `http://localhost:8501`

## How to Run with Docker

```bash
docker compose up --build
```

Services: API, PostgreSQL, Streamlit frontend.

## How to Run Tests

```bash
make test
```

## Example Workflows

Workflow 1: Run prompt v1 vs prompt v2 and compare quality, latency and cost.

Workflow 2: Run guardrails attack dataset with default policy vs strict policy.

Workflow 3: Run RAG evaluation with `top_k=3` vs `top_k=10` and compare faithfulness.

Workflow 4: Run agent tool-use evaluation and inspect wrong tool calls.

## Example Reports

After running an evaluation, open the Reports page or call `/reports/{run_id}?format=json`.

## Roadmap

- Streaming provider responses
- Pinecone ingestion automation for larger corpora
- Alembic migrations
- PDF exports
- More robust LLM-as-judge and hybrid judge support
- Richer policy editing and regression dashboards
# LLM-Testing
