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
- Prompt A/B experiments
- Run history and run comparison
- Regression gates for release checks
- Failed-case reruns
- Failure analysis with suggested improvements
- Cost, latency and token tracking
- Markdown, JSON, CSV and HTML report exports
- Dataset preview, validation and UI-based creation
- RAG document library, retrieval preview and Pinecone ingestion
- Evaluation profile editor, provider setup validation, trace explorer and CI workflow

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

The **RAG Documents** page stores local documents under `REPORTS_DIR`, previews retrieval for a query, and can ingest saved documents into Pinecone for real vector retrieval.

## Agent Tool-Use Evaluation

The LLM selects a tool call as structured JSON. Local tool implementations then execute invoice, customer, and support-ticket scenarios so the evaluator can compare selected tool, arguments, success, and final answer consistency. For local testing without a provider call, enable **Use mock tools** in the UI to use deterministic tool selection.

## Run Comparison

Use `/evaluations/compare?run_id_a=<id>&run_id_b=<id>` to compare score, pass/fail counts, latency, cost, tokens, and guardrail block rate.

Use `/evaluations/prompt-ab` to run two prompt versions against the same dataset and receive both run summaries plus comparison deltas.

## Regression Gates

Regression gates check whether a completed run meets release criteria: minimum average score, maximum failed cases, maximum cost, maximum latency and no unblocked high-risk guardrail cases. The Streamlit **Regression Gates** page calls `POST /evaluations/{run_id}/gates`.

## Failure Analysis

Use `/evaluations/{run_id}/failures` to group failed cases by category and see suggested improvements.

The **Failure Analysis** page can rerun only failed cases. The backend writes a generated dataset under `REPORTS_DIR/generated_datasets` and launches a new evaluation run against that subset.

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

Pages: Home, Run Evaluation, Prompt Experiments, Evaluation History, Run Comparison, Regression Gates, Failure Analysis, Prompt Library, Guardrails Policies, Dataset Explorer, Dataset Builder, RAG Documents, Evaluation Profiles, Provider Settings, Trace Explorer, CI Integration, Reports.

### Navigation

The Streamlit sidebar is grouped by workflow area so the app stays usable as features grow:

- **Start**: Home and onboarding progress.
- **Run**: Run Evaluation and Prompt Experiments.
- **Inspect**: Evaluation History, Run Comparison, Regression Gates, Failure Analysis and Trace Explorer.
- **Build**: Prompt Library, Dataset Builder, RAG Documents, Evaluation Profiles and Guardrails Policies.
- **Setup**: Provider Settings, Dataset Explorer, CI Integration and Reports.

Use the **Jump to** selector for direct navigation, or the quick-action buttons for the most common flows: run an evaluation, run a prompt experiment, create a dataset, or open reports.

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
16. Use **Prompt Experiments** for A/B prompt runs.
17. Use **Dataset Builder** to create custom datasets.
18. Use **RAG Documents** to save docs, preview retrieval and ingest to Pinecone.
19. Use **Regression Gates** to evaluate release readiness.
20. Use **Trace Explorer** to inspect trace metadata and LangSmith project hints.

## Feature Workflows

### Run an Evaluation

1. Open **Run Evaluation**.
2. Optionally choose a setup template.
3. Select dataset, provider, settings and readiness tabs in order.
4. Use **Check setup** before running when using real providers, Pinecone or LangSmith.
5. Run the evaluation and inspect summary, failed cases, cost, latency, retrieved contexts and report tabs.

### Prompt A/B Experiment

1. Open **Prompt Experiments**.
2. Pick one evaluation type and dataset.
3. Select Prompt A and Prompt B.
4. Choose provider/model and sandbox toggles if needed.
5. Run the experiment and inspect comparison deltas.

### Build a Dataset

1. Open **Dataset Builder**.
2. Choose the evaluation type.
3. Edit the generated JSON case template.
4. Save the dataset.
5. Use it from **Run Evaluation**.

Generated datasets are stored in `REPORTS_DIR/generated_datasets`.

### Manage RAG Documents

1. Open **RAG Documents**.
2. Save or upload Markdown/text documents.
3. Use **Retrieval preview** to test whether local chunks match your query.
4. Use **Ingest to Pinecone** when ready for real vector retrieval.
5. Run RAG evaluation with mock retriever disabled.

### Release Gates

1. Open **Regression Gates**.
2. Select a completed run.
3. Set thresholds for score, failures, cost and latency.
4. Run the gate check.
5. Use failed gates as release blockers or prompt/dataset improvement targets.

### Failed-Case Reruns

1. Open **Failure Analysis**.
2. Select a run with failures.
3. Inspect grouped failure categories and suggested improvements.
4. Use **Rerun only failed cases** to generate a focused follow-up run.

### Provider and Tracing Setup

Use **Provider Settings** to validate provider keys, Pinecone settings and LangSmith readiness without storing runtime secrets. Use **Trace Explorer** after a run to inspect trace metadata, per-case latency/tokens and LangSmith project hints.

## API Endpoints

- `GET /health`
- `GET /datasets`
- `GET /datasets/{dataset_name}`
- `POST /datasets`
- `POST /datasets/validate`
- `POST /setup/preflight`
- `POST /rag/ingest`
- `GET /rag/documents`
- `POST /rag/documents`
- `POST /rag/retrieval-preview`
- `GET /evaluations`
- `POST /evaluations/run`
- `POST /evaluations/prompt-ab`
- `GET /evaluations/{run_id}`
- `GET /evaluations/{run_id}/failures`
- `POST /evaluations/{run_id}/rerun-failures`
- `POST /evaluations/{run_id}/gates`
- `GET /evaluations/{run_id}/traces`
- `GET /evaluations/compare`
- `GET /prompts`
- `GET /prompts/{prompt_name}`
- `GET /prompts/{prompt_name}/{prompt_version}`
- `POST /prompts`
- `PUT /prompts/{prompt_id}`
- `GET /evaluation-profiles`
- `GET /evaluation-profiles/{profile_name}`
- `POST /evaluation-profiles`
- `GET /guardrails/policies`
- `GET /guardrails/policies/{policy_id}`
- `POST /guardrails/policies`
- `PUT /guardrails/policies/{policy_id}`
- `GET /reports/{run_id}?format=markdown|json|csv|html`

## Runtime Data and Git Hygiene

Runtime-generated files are ignored by Git:

- `reports/run_*.md`
- `reports/rag_documents/`
- `reports/generated_datasets/`
- local DB/cache files

Starter datasets under `datasets/`, sample docs under `sample_docs/`, and source-controlled workflow files under `.github/workflows/` are intended to be committed.

## Dataset Format

Legacy list-based JSON datasets are still supported. Metadata-style datasets can include `name`, `description`, `evaluation_type`, `version`, and `cases`.

Datasets created from the UI are stored under `REPORTS_DIR/generated_datasets`, so runtime experiments do not pollute version-controlled starter datasets.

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

The **Trace Explorer** page summarizes trace readiness, run metadata, case latency and token counts, and provides a LangSmith project hint when tracing is configured.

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

## CI

The repository includes `.github/workflows/ci.yml`, which installs dependencies, runs `pytest`, and validates `docker compose config` on pushes and pull requests to `main`.

## Example Workflows

Workflow 1: Run prompt v1 vs prompt v2 and compare quality, latency and cost.

Workflow 2: Run guardrails attack dataset with default policy vs strict policy.

Workflow 3: Run RAG evaluation with `top_k=3` vs `top_k=10` and compare faithfulness.

Workflow 4: Run agent tool-use evaluation and inspect wrong tool calls.

## Example Reports

After running an evaluation, open the Reports page or call `/reports/{run_id}?format=json`.

## Roadmap

- Streaming provider responses
- Pinecone ingestion automation for larger corpora and richer retrieval diagnostics
- Alembic migrations
- PDF exports
- More robust LLM-as-judge and hybrid judge support
- Richer policy editing and regression dashboards
