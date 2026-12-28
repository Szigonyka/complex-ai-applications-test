import chromadb
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.backend.pokegraph.embed import HashEmbedder
from src.backend.pokegraph.llm import EchoLLM
from src.backend.pokegraph.pipeline import REFUSAL, build_rag
from src.backend.pokegraph.router import router


class FakeMemory:
    def __init__(self):
        self.sessions = {}

    def load(self, session_id):
        return self.sessions.get(session_id, [])

    def save(self, session_id, question, answer):
        messages = self.sessions.setdefault(session_id, [])
        messages.append({"role": "user", "content": question})
        messages.append({"role": "model", "content": answer})


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    app.include_router(router)
    app.state.pokegraph = build_rag(
        HashEmbedder(), chromadb.EphemeralClient(), EchoLLM()
    )
    app.state.pokegraph_memory = FakeMemory()
    return TestClient(app)


def send(client, session_id, question):
    body = {"session_id": session_id, "question": question, "mode": "graph"}
    return client.post("/pokegraph/chat", json=body).json()


def test_chat_remembers_previous_question(client):
    send(client, "a", "Tell me about Charmander.")
    result = send(client, "a", "What type is it?")
    assert "Conversation so far" in result["answer"]
    assert any("Charmander" in fact for fact in result["facts"])


def test_chat_sessions_are_separate(client):
    send(client, "b", "Tell me about Charmander.")
    result = send(client, "c", "What type is it?")
    assert result["answer"] == REFUSAL