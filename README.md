# Multi-Agent Research Platform

An advanced multi-agent research workflow using **LangGraph + FastAPI + OpenAI**. A supervisor routes a research request through specialist agents: researcher, analyst, writer, and reviewer. The reviewer can request one revision cycle before the final report is returned.

## Architecture
```text
User question
    |
Supervisor / LangGraph state machine
    |
Researcher -> Analyst -> Writer -> Reviewer
                         ^           |
                         +-- revise -+
    |
Final report + review notes
```

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs. Configure `OPENAI_API_KEY`.

## API
POST `/research` with `{"question":"Compare approaches to reducing cloud infrastructure costs","max_revision_rounds":1}`.
GET `/health` reports service status.

## Learning objectives
- Explicit shared state and typed graph nodes.
- Supervisor/orchestration and specialist responsibilities.
- Conditional routing and bounded review loops.
- Structured outputs, traceable intermediate artifacts, and API boundaries.

## Production roadmap
Add persistent checkpointing (PostgreSQL), background jobs (Redis + Celery/ARQ), authentication and per-user quotas, streaming progress, citations from real search tools, MCP tool servers, human approval gates for external actions, LangSmith/Langfuse tracing, token/cost budgets, retries/timeouts, and evaluation datasets. The included researcher uses the LLM's pretrained knowledge only; it does **not** browse the live web.
