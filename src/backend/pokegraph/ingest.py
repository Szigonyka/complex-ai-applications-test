from __future__ import annotations

import os
import time

import chromadb

from .chunking import chunk_pokedex
from .data import Pokedex
from .embed import Embedder
from .pipeline import ingest_chunks
from .store import GraphStore

COLLECTION_NAME = "pokedex_chunks"
DEFAULT_CHROMA_PATH = os.environ.get("CHROMA_PATH", "./chroma_db")


def get_collection(path: str = DEFAULT_CHROMA_PATH):
    """Külön gyűjtemény koszinusz-távolsággal (az alap ``kurzus_tudasbazis`` érintetlen marad)."""
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


async def ingest_all(
    dex: Pokedex,
    store: GraphStore,
    collection,
    embedder: Embedder,
    reset_graph: bool = False,
) -> dict:
    t0 = time.perf_counter()
    graph = await store.load(dex, reset=reset_graph)
    t1 = time.perf_counter()
    chunks = await ingest_chunks(collection, embedder, chunk_pokedex(dex))
    t2 = time.perf_counter()
    return {
        "graph": graph,
        "chunks": chunks,
        "seconds": {"graph": round(t1 - t0, 2), "chunks": round(t2 - t1, 2)},
    }
