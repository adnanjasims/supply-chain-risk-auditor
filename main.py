#!/usr/bin/env python3
"""
CLI entry point for running the risk-auditor graph.

Examples:
  python main.py --supplier "Acme Components Ltd"
  python main.py --supplier "Acme" --out report.md
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="run supply chain risk audit (search + rag + llm agents)."
    )
    parser.add_argument(
        "--supplier",
        required=True,
        help="supplier or company name to assess",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="write markdown report to this file (optional)",
    )
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent / ".env")
    except ImportError:
        pass

    provider = os.environ.get("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
        print(
            "error: OPENAI_API_KEY is not set. export it or add it to a .env file.",
            file=sys.stderr,
        )
        return 1

    from graph_app import run_audit

    supplier = args.supplier.strip()
    print(f"running audit for: {supplier}\n")

    state = run_audit(supplier)

    if state.get("error"):
        print(f"warning: {state['error']}\n", file=sys.stderr)

    report = state.get("final_summary") or "_No report generated._"
    print(report)

    if args.out:
        args.out.write_text(report, encoding="utf-8")
        print(f"\nwrote: {args.out.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
