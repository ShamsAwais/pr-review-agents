"""Pluggable retrieval for the context agent (e.g. self-correcting-rag plugs in here)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from subagent_orchestrator import Tool


@dataclass
class Document:
    text: str
    source: str = ""  # path, URL or id
    score: float | None = None


class Retriever(Protocol):
    """Anything that can answer a natural-language query with ranked snippets."""

    async def retrieve(self, query: str, k: int = 5) -> list[Document]: ...


def retriever_tool(name: str, description: str, retriever: Retriever, max_k: int = 10) -> Tool:
    """Expose a Retriever to the context agent as a `name(query, k)` tool."""

    async def run(query: str, k: int = 5) -> str:
        docs = await retriever.retrieve(query, k=max(1, min(int(k), max_k)))
        if not docs:
            return "no results"
        return "\n\n".join(
            f"[{i}] {d.source}"
            + (f" (score {d.score:.2f})" if d.score is not None else "")
            + f"\n{d.text}"
            for i, d in enumerate(docs, start=1)
        )

    return Tool(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
            "required": ["query"],
        },
        fn=run,
    )
