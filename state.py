"""Typed state shared across the LangGraph nodes."""

from typing import Any, NotRequired, TypedDict


class RiskAuditorState(TypedDict, total=False):
    """State object passed between graph nodes."""

    supplier_name: str
    search_results: NotRequired[str]
    rag_context: NotRequired[str]
    found_risks: NotRequired[dict[str, Any]]
    final_summary: NotRequired[str]
    error: NotRequired[str]
