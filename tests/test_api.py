import chromadb
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.backend.pokegraph.embed import HashEmbedder
from src.backend.pokegraph.llm import EchoLLM
from src.backend.pokegraph.pipeline import REFUSAL, build_rag
from src.backend.pokegraph.router import router


@pytest.fixture(scope="module")
def client():
    app = FastAPI()
    app.include_router(router)
    app.state.pokegraph = build_rag(
        HashEmbedder(), chromadb.EphemeralClient(), EchoLLM()
    )
    return TestClient(app)


def test_ask_graph(client):
    response = client.post(
        "/pokegraph/ask",
        json={"question": "Is Fire strong against Grass?", "mode": "graph"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["facts"][0] == "Fire -SUPER_EFFECTIVE_AGAINST-> Grass"
    assert "[G1]" in data["answer"]


def test_ask_refusal(client):
    response = client.post(
        "/pokegraph/ask", json={"question": "Hello there", "mode": "graph"}
    )
    data = response.json()
    assert data["answer"] == REFUSAL
    assert data["facts"] == []


def test_ask_bad_mode(client):
    response = client.post(
        "/pokegraph/ask", json={"question": "Hello", "mode": "magic"}
    )
    assert response.status_code == 400