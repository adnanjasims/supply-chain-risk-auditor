"""Web search helper with Tavily first, DuckDuckGo fallback."""

from __future__ import annotations

import os


def run_supplier_search(supplier_name: str, max_results: int = 8) -> str:
    """
    Pull recent web snippets about the supplier: news, filings, legal, and supply chain.
    """
    query = (
        f"{supplier_name} company news financial results lawsuit "
        f"SEC filing supply chain sanctions compliance 2024 2025"
    )

    tavily_key = os.environ.get("TAVILY_API_KEY")
    if tavily_key:
        try:
            from langchain_community.tools.tavily_search import TavilySearchResults

            tool = TavilySearchResults(
                max_results=max_results,
                api_key=tavily_key,
                search_depth="advanced",
            )
            raw = tool.invoke({"query": query})
            if isinstance(raw, list):
                lines = []
                for item in raw:
                    if isinstance(item, dict):
                        title = item.get("title", "")
                        content = item.get("content", item.get("snippet", ""))
                        url = item.get("url", "")
                        lines.append(f"{title}\n{content}\nURL: {url}")
                    else:
                        lines.append(str(item))
                return "\n\n---\n\n".join(lines)
            return str(raw)
        except Exception as e:
            # if Tavily fails, keep going with DuckDuckGo
            tavily_err = str(e)
    else:
        tavily_err = None

    try:
        from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

        wrapper = DuckDuckGoSearchAPIWrapper(max_results=max_results)
        text = wrapper.run(query)
        out = text or "(DuckDuckGo returned no results.)"
        if tavily_err:
            out = f"(Tavily failed: {tavily_err})\n\n{out}"
        return out
    except Exception as e:
        msg = (
            f"Web search failed ({e}). Set TAVILY_API_KEY for Tavily and install "
            f"tavily-python, or install duckduckgo-search for DuckDuckGo."
        )
        if tavily_err:
            msg = f"Tavily error: {tavily_err}. DuckDuckGo error: {e}"
        return msg
