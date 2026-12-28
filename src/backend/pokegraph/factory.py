import os

import chromadb

from .embed import HashEmbedder
from .llm import EchoLLM
from .neo4j_store import Neo4jStore
from .pipeline import build_rag
from .memory import ChatMemory


def make_rag():
    store = Neo4jStore(
        os.getenv("NEO4J_URI", "bolt://neo4j:7687"),
        os.getenv("NEO4J_USER", "neo4j"),
        os.getenv("NEO4J_PASSWORD", "password123"),
    )
    client = chromadb.PersistentClient(path="./chroma_db")
    return build_rag(HashEmbedder(), client, EchoLLM(), store)

def make_memory():
    return ChatMemory(os.getenv("MONGO_URI", "mongodb://mongo:27017"))