import os
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

class ResearchState(TypedDict, total=False):
    question: str
    research: str
    analysis: str
    draft: str
    review: str
    final_report: str
    revision_round: int
    max_revision_rounds: int

def build_graph():
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2)

    def ask_agent(role: str, task: str) -> str:
        result = model.invoke([
            SystemMessage(content=role),
            HumanMessage(content=task)
        ])
        return str(result.content)

    def researcher(state: ResearchState):
        notes = ask_agent(
            "You are a research specialist. Identify key concepts, competing perspectives, assumptions, and facts that need verification. Never invent citations or claim to browse the web.",
            f"Prepare research notes for: {state['question']}"
        )
        return {"research": notes}

    def analyst(state: ResearchState):
        notes = ask_agent(
            "You are a critical analyst. Compare options, identify trade-offs, risks, missing evidence, and reasoned conclusions. Flag uncertainty.",
            f"Question: {state['question']}\nResearch notes:\n{state.get('research', '')}"
        )
        return {"analysis": notes}

    def writer(state: ResearchState):
        draft = ask_agent(
            "You write concise, structured research reports with an executive summary, findings, comparison, risks, recommendations, and limitations. Do not invent facts.",
            f"Question: {state['question']}\nResearch:\n{state.get('research', '')}\nAnalysis:\n{state.get('analysis', '')}\nReview feedback:\n{state.get('review', '')}"
        )
        return {"draft": draft}

    def reviewer(state: ResearchState):
        feedback = ask_agent(
            "You are an independent reviewer. Check relevance, clarity, unsupported claims, evidence limitations, and whether the report answers the question. Start with APPROVED if satisfactory; otherwise start with REVISE and list actionable corrections.",
            f"Question: {state['question']}\nDraft:\n{state.get('draft', '')}"
        )
        return {"review": feedback, "revision_round": state.get("revision_round", 0) + 1}

    def route(state: ResearchState):
        if state.get("review", "").strip().upper().startswith("APPROVED"):
            return "finish"
        if state.get("revision_round", 0) <= state.get("max_revision_rounds", 1):
            return "writer"
        return "finish"

    def finish(state: ResearchState):
        report = state.get("draft", "")
        note = "\n\n---\nReviewer: " + state.get("review", "No review available")
        return {"final_report": report + note}

    graph = StateGraph(ResearchState)
    graph.add_node("researcher", researcher)
    graph.add_node("analyst", analyst)
    graph.add_node("writer", writer)
    graph.add_node("reviewer", reviewer)
    graph.add_node("finish", finish)
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "writer")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges("reviewer", route, {"writer": "writer", "finish": "finish"})
    graph.add_edge("finish", END)
    return graph.compile()
