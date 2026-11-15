"""FastAPI-végpontok a PokéGraphRAG-hoz. Az ``api.py``-ba két sorral kapcsolódik be."""

from __future__ import annotations

import asyncio
import os
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from .data import DEFAULT_DATA_DIR, MAX_SPECIES_ID, Pokedex, load_pokedex
from .embed import GeminiEmbedder
from .entities import EntityIndex
from .ingest import get_collection, ingest_all
from .pipeline import MODES, PokeRAG
from .store import Neo4jStore

router = APIRouter(prefix="/pokegraph", tags=["PokéGraphRAG"])

Mode = Literal["naive", "vector", "graph", "hybrid"]


class IngestInput(BaseModel):
    max_species: int = Field(
        MAX_SPECIES_ID,
        ge=1,
        le=MAX_SPECIES_ID,
        description="Hány Pokémont töltsön be (151 = 1. generáció)",
    )
    reset_graph: bool = Field(
        False, description="A meglévő PokéGraph csomópontok törlése előbb"
    )


class AskInput(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    mode: Mode = "hybrid"
    k: int = Field(8, ge=1, le=20)
    hops: int = Field(3, ge=1, le=4)


class CompareInput(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    k: int = Field(8, ge=1, le=20)
    hops: int = Field(3, ge=1, le=4)


def _status(exc: Exception) -> int:
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) and 400 <= code < 600 else 500


@lru_cache(maxsize=4)
def _load_dex(max_species: int) -> Pokedex:
    return load_pokedex(DEFAULT_DATA_DIR, max_species=max_species)


async def _rag(request: Request) -> PokeRAG:
    state = request.app.state
    if getattr(state, "pokegraph", None) is None:
        store = Neo4jStore(state.neo4j_driver)
        max_distance = os.environ.get("POKEGRAPH_MAX_DISTANCE")
        state.pokegraph = PokeRAG(
            state.gemini_client,
            store,
            get_collection(),
            GeminiEmbedder(state.gemini_client),
            EntityIndex(await store.names()),
            max_distance=float(max_distance) if max_distance else None,
        )
    return state.pokegraph


@router.post("/ingest")
async def ingest(body: IngestInput, request: Request):
    """Pokédex betöltése: strukturált gráf a Neo4j-be + chunkolt szöveg a ChromaDB-be.

    Idempotens: az újrafuttatás csak a hiányzó chunkokat embedeli.
    """
    rag = await _rag(request)
    try:
        dex = await asyncio.to_thread(_load_dex, body.max_species)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    try:
        result = await ingest_all(
            dex, rag.store, rag.collection, rag.embedder, reset_graph=body.reset_graph
        )
        rag.index = EntityIndex(await rag.store.names())
        return {"status": "ok", **result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/stats")
async def stats(request: Request):
    rag = await _rag(request)
    try:
        graph = await rag.store.stats()
        chunks = await asyncio.to_thread(rag.collection.count)
        return {
            "graph": graph,
            "chunks": chunks,
            "ready": chunks > 0 and not rag.index.empty,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


async def _ready(request: Request) -> PokeRAG:
    rag = await _rag(request)
    if rag.index.empty:
        rag.index = EntityIndex(await rag.store.names())
    if rag.index.empty:
        raise HTTPException(
            status_code=409,
            detail="Üres a PokéGraph. Előbb futtasd a POST /pokegraph/ingest-et.",
        )
    return rag


@router.post("/ask")
async def ask(body: AskInput, request: Request):
    rag = await _ready(request)
    try:
        return await rag.ask(body.question, body.mode, k=body.k, hops=body.hops)
    except Exception as exc:
        raise HTTPException(status_code=_status(exc), detail=str(exc))


@router.post("/compare")
async def compare(body: CompareInput, request: Request):
    """Ugyanaz a kérdés mind a négy módban (naive / vector / graph / hybrid)."""
    rag = await _ready(request)
    try:
        return {
            "question": body.question,
            "results": await rag.compare(
                body.question, MODES, k=body.k, hops=body.hops
            ),
        }
    except Exception as exc:
        raise HTTPException(status_code=_status(exc), detail=str(exc))
