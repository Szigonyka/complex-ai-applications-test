from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

MODES = ["naive", "vector", "graph", "hybrid"]

router = APIRouter(prefix="/pokegraph", tags=["pokegraph"])


class AskInput(BaseModel):
    question: str
    mode: str = "hybrid"


class ChatInput(BaseModel):
    session_id: str
    question: str
    mode: str = "hybrid"


def check_mode(mode):
    if mode not in MODES:
        raise HTTPException(status_code=400, detail=f"mode must be one of {MODES}")


def to_response(answer):
    return {
        "answer": answer.text,
        "mode": answer.mode,
        "chunks": [{"id": chunk_id, "text": text} for chunk_id, text in answer.chunks],
        "facts": [fact.text() for fact in answer.facts],
    }


@router.post("/ask")
def ask(body: AskInput, request: Request):
    check_mode(body.mode)
    rag = request.app.state.pokegraph
    return to_response(rag.answer(body.question, body.mode))


@router.post("/chat")
def chat(body: ChatInput, request: Request):
    check_mode(body.mode)
    rag = request.app.state.pokegraph
    memory = request.app.state.pokegraph_memory
    history = memory.load(body.session_id)
    answer = rag.answer(body.question, body.mode, history=history)
    memory.save(body.session_id, body.question, answer.text)
    return to_response(answer)