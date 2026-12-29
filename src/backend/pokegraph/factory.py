import os

import chromadb

from .embed import GeminiEmbedder
from .llm import EchoLLM, GeminiLLM, GrokLLM
from .memory import ChatMemory
from .neo4j_store import Neo4jStore
from .pipeline import build_rag
from .embed import GeminiEmbedder, LocalEmbedder


def make_llm():
    if os.getenv("XAI_API_KEY"):
        return GrokLLM()
    if os.getenv("GEMINI_API_KEY"):
        return GeminiLLM()
    return EchoLLM()

def make_embedder():
    if os.getenv("EMBEDDER") == "gemini":
        return GeminiEmbedder(), "pokedex_gemini"
    return LocalEmbedder(), "pokedex_local"

def make_rag():
    store = Neo4jStore(
        os.getenv("NEO4J_URI", "bolt://neo4j:7687"),
        os.getenv("NEO4J_USER", "neo4j"),
        os.getenv("NEO4J_PASSWORD", "password123"),
    )
    client = chromadb.PersistentClient(path="./chroma_db")
    embedder, name = make_embedder()
    llm = make_llm()
    translate = not isinstance(llm, EchoLLM)
    return build_rag(embedder, client, llm, store, name=name, translate=translate)
    


def make_memory():
    return ChatMemory(os.getenv("MONGO_URI", "mongodb://mongo:27017"))