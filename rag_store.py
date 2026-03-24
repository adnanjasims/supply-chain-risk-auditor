"""Local PDF retrieval helper backed by ChromaDB."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter


REPORTS_DIR = Path(__file__).resolve().parent / "reports"
CHROMA_DIR = Path(__file__).resolve().parent / ".chroma_db"


def _load_pdf_documents() -> list:
    docs = []
    if not REPORTS_DIR.is_dir():
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        return docs
    for pdf in sorted(REPORTS_DIR.glob("*.pdf")):
        try:
            loader = PyPDFLoader(str(pdf))
            docs.extend(loader.load())
        except Exception:
            continue
    return docs


def get_vectorstore():
    """return a Chroma store built from PDFs in reports/."""
    provider = os.environ.get("EMBEDDING_PROVIDER", "ollama").strip().lower()
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            return None
        from langchain_openai import OpenAIEmbeddings

        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    else:
        from langchain_ollama import OllamaEmbeddings

        emb_model = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
        embeddings = OllamaEmbeddings(model=emb_model, base_url=base_url)

    raw_docs = _load_pdf_documents()
    if not raw_docs:
        return None

    if CHROMA_DIR.exists():
        try:
            vs = Chroma(
                persist_directory=str(CHROMA_DIR),
                embedding_function=embeddings,
                collection_name="supply_chain_reports",
            )
            _ = vs.similarity_search("supply chain risk", k=1)
            return vs
        except Exception:
            shutil.rmtree(CHROMA_DIR, ignore_errors=True)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    splits = splitter.split_documents(raw_docs)
    return Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
        collection_name="supply_chain_reports",
    )


def query_reports(query: str, k: int = 6) -> str:
    """fetch top-k matching chunks and return them as plain text."""
    vs = get_vectorstore()
    if vs is None:
        return (
            "(rag disabled: add pdfs to reports/ and configure embedding provider.)"
        )
    try:
        pairs = vs.similarity_search_with_score(query, k=k)
    except Exception as e:
        return f"(RAG retrieval error: {e})"
    if not pairs:
        return (
            "(No indexed chunks matched this query. Delete .chroma_db after adding "
            "PDFs to reports/ to rebuild the index.)"
        )
    parts = []
    for doc, _score in pairs:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        loc = ""
        if page is not None:
            try:
                loc = f" (page {int(page) + 1})"
            except (TypeError, ValueError):
                loc = ""
        parts.append(f"---\nSource: {Path(src).name}{loc}\n{doc.page_content.strip()}")
    return "\n\n".join(parts) if parts else "(No relevant chunks retrieved.)"
