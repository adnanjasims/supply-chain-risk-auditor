"""LangGraph workflow: search -> rag -> analyst -> reporter."""

from __future__ import annotations

import os
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from rag_store import query_reports
from search_tool import run_supplier_search
from state import RiskAuditorState


class RiskItem(BaseModel):
    title: str = Field(description="short label for a risk")
    detail: str = Field(description="evidence and implications")


class RiskExtraction(BaseModel):
    financial: list[RiskItem] = Field(default_factory=list)
    geopolitical: list[RiskItem] = Field(default_factory=list)
    compliance: list[RiskItem] = Field(default_factory=list)


def _llm():
    provider = os.environ.get("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(model=model, temperature=0)

    from langchain_ollama import ChatOllama

    model = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(model=model, base_url=base_url, temperature=0)


def search_node(state: RiskAuditorState) -> dict[str, Any]:
    name = (state.get("supplier_name") or "").strip()
    if not name:
        return {"error": "supplier_name is required", "search_results": ""}
    return {"search_results": run_supplier_search(name)}


def rag_node(state: RiskAuditorState) -> dict[str, Any]:
    name = (state.get("supplier_name") or "").strip()
    q = (
        f"{name} third-party supplier risk sanctions export control "
        f"ESG compliance financial distress supply chain due diligence"
    )
    return {"rag_context": query_reports(q)}


def analyst_node(state: RiskAuditorState) -> dict[str, Any]:
    if state.get("error"):
        return {"found_risks": {"financial": [], "geopolitical": [], "compliance": []}}

    supplier = state.get("supplier_name", "")
    search = state.get("search_results", "")
    rag = state.get("rag_context", "")

    llm = _llm().with_structured_output(RiskExtraction)
    prompt = (
        "you are a supply chain risk analyst. using only the evidence in the sources below, "
        "extract concrete risks for the named supplier. "
        "categories:\n"
        "- financial: liquidity, debt, ratings, earnings warnings, bankruptcy, cost pressure\n"
        "- geopolitical: sanctions, war zones, trade restrictions, country risk, dependencies\n"
        "- compliance: legal actions, regulatory fines, bribery/corruption, export violations, "
        "data/privacy issues\n"
        "if a category has no supported evidence, return an empty list for it. "
        "do not invent court cases or numbers not implied by the text.\n\n"
        f"supplier: {supplier}\n\n"
        f"=== open-web search snippets ===\n{search}\n\n"
        f"=== internal report / whitepaper excerpts (rag) ===\n{rag}\n"
    )
    try:
        out: RiskExtraction = llm.invoke([HumanMessage(content=prompt)])
        return {"found_risks": out.model_dump()}
    except Exception as e:
        return {
            "found_risks": {"financial": [], "geopolitical": [], "compliance": []},
            "error": f"analyst llm failed: {e}",
        }


def _risks_to_text(found: dict[str, Any]) -> str:
    lines = []
    for cat in ("financial", "geopolitical", "compliance"):
        items = found.get(cat) or []
        lines.append(f"## {cat.title()}")
        if not items:
            lines.append("_no items extracted for this category._\n")
            continue
        for it in items:
            if isinstance(it, dict):
                t = it.get("title", "")
                d = it.get("detail", "")
                lines.append(f"- **{t}**: {d}")
            else:
                lines.append(f"- {it}")
        lines.append("")
    return "\n".join(lines)


def reporter_node(state: RiskAuditorState) -> dict[str, Any]:
    supplier = state.get("supplier_name", "unknown supplier")
    found = state.get("found_risks") or {
        "financial": [],
        "geopolitical": [],
        "compliance": [],
    }
    search = state.get("search_results", "")
    rag = state.get("rag_context", "")
    err = state.get("error", "")

    bullets = _risks_to_text(found)

    llm = _llm()
    prompt = (
        "write a professional **supply chain risk audit memo** in markdown for procurement "
        "and compliance leadership. tone: factual, cautious, suitable for a third-party risk "
        "platform. include these sections in order:\n"
        "1. executive summary (short paragraph)\n"
        "2. scope and sources (bullet list: open web, internal reports)\n"
        "3. risk register (use the structured bullets provided; expand slightly if needed)\n"
        "4. recommended next steps (due diligence, attestations, alternate sourcing, monitoring)\n"
        "5. limitations (incomplete data, need primary source verification)\n\n"
        f"supplier: **{supplier}**\n"
    )
    if err:
        prompt += f"\nsystem note: pipeline warning - {err}\n"
    prompt += (
        f"\nstructured extraction (ground truth for the register):\n\n{bullets}\n\n"
        f"optional context - web search excerpt (truncated):\n{search[:3500]}\n\n"
        f"optional context - rag excerpt (truncated):\n{rag[:2500]}\n"
    )

    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        text = resp.content.strip()
    except Exception as e:
        text = f"# audit report\n\n_generation failed: {e}_\n\n{bullets}"

    return {"final_summary": text}


def build_graph():
    g = StateGraph(RiskAuditorState)
    g.add_node("search", search_node)
    g.add_node("rag", rag_node)
    g.add_node("analyst", analyst_node)
    g.add_node("reporter", reporter_node)

    g.add_edge(START, "search")
    g.add_edge("search", "rag")
    g.add_edge("rag", "analyst")
    g.add_edge("analyst", "reporter")
    g.add_edge("reporter", END)
    return g.compile()


def run_audit(supplier_name: str) -> RiskAuditorState:
    """run the full graph and return the final state."""
    app = build_graph()
    initial: RiskAuditorState = {"supplier_name": supplier_name.strip()}
    return app.invoke(initial)
