from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

MODES = ["naive", "vector", "graph", "hybrid"]

router = APIRouter(prefix="/pokegraph", tags=["pokegraph"])


class AskInput(BaseModel):
    question: str
    mode: str = "hybrid"


@router.post("/ask")
def ask(body: AskInput, request: Request):
    if body.mode not in MODES:
        raise HTTPException(status_code=400, detail=f"mode must be one of {MODES}")
    rag = request.app.state.pokegraph
    answer = rag.answer(body.question, body.mode)
    return {
        "answer": answer.text,
        "mode": answer.mode,
        "chunks": [{"id": chunk_id, "text": text} for chunk_id, text in answer.chunks],
        "facts": [fact.text() for fact in answer.facts],
    }