import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from .graph import build_graph

load_dotenv()
app = FastAPI(title="Multi-Agent Research Platform", version="1.0.0")
graph = None

class ResearchRequest(BaseModel):
    question: str = Field(min_length=10, max_length=4000)
    max_revision_rounds: int = Field(default=1, ge=0, le=2)

@app.on_event("startup")
def startup():
    global graph
    if os.getenv("OPENAI_API_KEY"):
        graph = build_graph()

@app.get("/health")
def health():
    return {"status": "ok", "agent_graph": "ready" if graph else "waiting_for_api_key"}

@app.post("/research")
def research(data: ResearchRequest):
    if graph is None:
        raise HTTPException(503, "Set OPENAI_API_KEY in .env and restart the server")
    try:
        result = graph.invoke({
            "question": data.question,
            "revision_round": 0,
            "max_revision_rounds": data.max_revision_rounds
        })
        return {
            "question": data.question,
            "report": result.get("final_report", result.get("draft", "")),
            "review": result.get("review", ""),
            "revision_rounds": result.get("revision_round", 0),
            "agents": ["researcher", "analyst", "writer", "reviewer"]
        }
    except Exception as exc:
        raise HTTPException(502, f"Agent workflow failed: {exc}") from exc
