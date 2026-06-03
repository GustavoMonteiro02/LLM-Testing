# LLM Evaluation & Guardrails Lab

## Overview

LLM Evaluation & Guardrails Lab is a production-oriented AI engineering portfolio project for experimenting with LLM response quality, guardrails, RAG evaluation, agent tool-use evaluation, prompt versions, cost tracking, tracing, and regression comparison.

This project demonstrates production-oriented AI engineering practices such as automated evaluation, prompt versioning, guardrails testing, RAG quality measurement, agent tool-use validation, observability, cost tracking and regression comparison.

## Why This Project Matters

Modern AI systems need repeatable evaluation before they are trusted in production. This lab helps teams run experiments, inspect failed cases, compare runs, track cost and latency, and keep quality/safety checks explainable.

## Architecture

FastAPI receives evaluation requests, LangGraph orchestrates the run, configured LLM providers generate answers and tool decisions, Pinecone-backed retrieval supplies RAG context, rule-based evaluators score cases, SQLAlchemy persists results, LangSmith can trace runs/cases, reports are exported, and Streamlit provides an inspection UI.

## Tech Stack

Python, FastAPI, Streamlit, PostgreSQL, SQLAlchemy, Pydantic, LangGraph, LangChain-compatible structure, LangSmith-ready configuration, OpenAI SDK, Anthropic SDK, Pinecone SDK, Docker, pytest.

## Features

- Experiment configuration and reusable profiles
- LLM response evaluation
- Guardrails evaluation and configurable policy records
- RAG evaluation with retrieved context inspection
- Agent tool-use evaluation with LLM-selected tool calls
- Prompt template versioning
- Run history and run comparison
- Failure analysis with suggested improvements
- Cost, latency and token tracking
- Markdown, JSON, CSV and HTML report exports
- Dataset preview and validation

## Evaluation Types

Supported values: `llm_response`, `guardrails`, `rag`, `agent_tool_use`.

Evaluation runs use configured LLM providers. OpenAI, Anthropic, Azure OpenAI, Pinecone, and LangSmith keys can be entered in the Streamlit UI for a run or supplied through environment variables. Runtime keys are not stored in run metadata, reports, or the database. RAG retrievers and agent tool selection can be switched to explicit sandbox mode with UI checkboxes.

## Experiment Configuration

Runs can store `model_provider`, `model_name`, `temperature`, `max_tokens`, `prompt_name`, `prompt_version`, `judge_type`, `pass_threshold`, `guardrail_strictness`, `retry_count`, `timeout_seconds`, `evaluation_profile`, sandbox flags, and RAG settings such as `top_k` and `retrieval_mode`. Evaluation profiles are also applied server-side when request fields are left at their defaults.

## Prompt Versioning

Default prompts are seeded for `basic_qa_prompt`, `guardrails_prompt`, `rag_answer_prompt`, and `agent_tool_use_prompt`. Evaluation runs resolve the selected `prompt_name` and `prompt_version`, render the template for each case, and pass the rendered prompt to the configured target provider.

## Guardrails Policies

Default, strict, and developer-testing policies are seeded. Policies are stored in the database, can be edited through the Streamlit UI, and affect guardrails blocking behavior during evaluation runs.

## RAG Evaluation

RAG supports `retrieval_mode=vector` and `retrieval_mode=hybrid` through the Pinecone-backed retrieval path. Retrieval embeds the query with OpenAI embeddings, queries Pinecone, and maps returned metadata into retrieved contexts. For local testing before ingesting documents, enable **Use mock retriever** in the UI. That uses a small in-code context set aligned to `rag_eval_dataset` while still exercising the RAG UI, scoring, reports, retrieved-context display, and the configured LLM answer path. Metrics include `faithfulness`, `answer_relevance`, `context_precision`, and `context_recall`.

The Streamlit Run Evaluation page includes a RAG ingestion panel. Upload or paste Markdown/text documents, enter OpenAI and Pinecone settings, and ingest chunks into Pinecone before running vector RAG. The backend endpoint is `POST /rag/ingest`.

## Agent Tool-Use Evaluation

The LLM selects a tool call as structured JSON. Local tool implementations then execute invoice, customer, and support-ticket scenarios so the evaluator can compare selected tool, arguments, success, and final answer consistency. For local testing without a provider call, enable **Use mock tools** in the UI to use deterministic tool selection.

## Run Comparison

Use `/evaluations/compare?run_id_a=<id>&run_id_b=<id>` to compare score, pass/fail counts, latency, cost, tokens, and guardrail block rate.

## Failure Analysis

Use `/evaluations/{run_id}/failures` to group failed cases by category and see suggested improvements.

## Cost, Latency and Token Tracking

Each case stores input tokens, output tokens, total tokens, input cost, output cost, estimated total cost, and measured case latency. Token and cost numbers use local estimation for consistent reporting. Prices are illustrative and marked as demo estimates.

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
6. Choose an LLM provider: `openai`, `anthropic`, or `azure_openai`.
7. Enter the provider API key in the UI, or rely on backend environment variables.
8. For RAG, choose `vector` or `hybrid` and enter Pinecone index settings, or enable **Use mock retriever** before you have ingested documents.
9. For Agent tool-use, enable **Use mock tools** if you want to validate the app flow without asking the LLM to choose tools.
10. Use **Ingest documents into Pinecone** if you need to prepare RAG context.
11. Use **Check setup** to verify provider, retrieval, tracing, and sandbox readiness.
12. Optionally enter a LangSmith API key/project to trace the run and cases.
13. Run the evaluation.
14. Inspect score, cost, latency, failures, retrieved contexts, and reports.
15. Use **Run Comparison** to compare two runs.

## API Endpoints

- `GET /health`
- `GET /datasets`
- `GET /datasets/{dataset_name}`
- `POST /datasets/validate`
- `POST /setup/preflight`
- `POST /rag/ingest`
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

Runs and individual cases are wrapped in LangSmith trace spans when LangSmith is configured through the UI or environment. Tests do not depend on LangSmith.

## Provider Integrations

Supported target providers:

- `openai`: uses the OpenAI Responses API.
- `anthropic`: uses Anthropic Messages.
- `azure_openai`: uses Azure OpenAI with the Responses API client.

Provider calls honor `retry_count` with small exponential backoff for transient failures.

Supported retrieval modes:

- `vector`: real Pinecone vector query using OpenAI embeddings.
- `hybrid`: currently routed through the Pinecone-backed retrieval path as a foundation for future hybrid search.

Sandbox toggles:

- `use_mock_retriever`: local RAG contexts for testing before Pinecone ingestion.
- `use_mock_tools`: deterministic tool selection for testing agent tool-use screens and reports.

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
