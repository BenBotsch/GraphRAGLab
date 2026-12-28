"""HTTP API: search with an explanation of the graph links, and cited answers."""

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from grl.agent import run_agent
from grl.data import Document
from grl.generate import GenerationError, OllamaChat, answer_question
from grl.search import METHODS, Method, Searcher


class HitOut(BaseModel):
    """One result."""

    id: str
    title: str
    score: float
    entities: list[str]


class AnswerOut(BaseModel):
    """A cited answer."""

    text: str
    cited: list[str]
    grounded: bool


def create_app(
    searcher: Searcher, corpus: dict[str, Document], chat: OllamaChat | None = None
) -> FastAPI:
    """Build the app around a searcher; ``chat`` is only needed for ``/ask``."""
    app = FastAPI(title="GraphRAGLab")

    def run(query: str, method: str, k: int) -> list[Document]:
        if method not in METHODS:
            raise HTTPException(422, f"method must be one of {', '.join(METHODS)}")
        typed: Method = method  # type: ignore[assignment]
        return [corpus[hit.id] for hit in searcher.search(query, typed, k)]

    @app.get("/health")
    def health() -> dict[str, int | str]:
        return {"status": "ok", "documents": len(corpus)}

    @app.get("/search")
    def search(
        q: str = Query(min_length=1),
        method: str = "hybrid+graph",
        k: int = Query(10, ge=1, le=100),
    ) -> list[HitOut]:
        typed: Method = method  # type: ignore[assignment]
        run(q, method, 1)  # validates the method
        hits = searcher.search(q, typed, k)
        return [
            HitOut(
                id=hit.id,
                title=corpus[hit.id].title,
                score=hit.score,
                entities=searcher.graph.entities_of(hit.id, 3),
            )
            for hit in hits
        ]

    @app.get("/ask")
    def ask(
        q: str = Query(min_length=1),
        method: str = "hybrid+graph",
        k: int = Query(5, ge=1, le=20),
    ) -> AnswerOut:
        if chat is None:
            raise HTTPException(503, "no chat model configured")
        try:
            answer = answer_question(q, run(q, method, k), chat)
        except GenerationError as error:
            raise HTTPException(502, str(error)) from error
        return AnswerOut(text=answer.text, cited=list(answer.cited), grounded=answer.grounded)

    @app.get("/agent")
    def agent(q: str = Query(min_length=1)) -> dict[str, Any]:
        if chat is None:
            raise HTTPException(503, "no chat model configured")
        try:
            return run_agent(q, lambda query, k: run(query, "hybrid", k), chat).trace()
        except GenerationError as error:
            raise HTTPException(502, str(error)) from error

    return app
