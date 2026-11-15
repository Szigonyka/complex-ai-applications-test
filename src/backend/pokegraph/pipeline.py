"""Kérdés -> bizonyíték -> hivatkozásos válasz, négy módban (ablációhoz):

- ``naive``  : mint az alap RAG - vektoros top-2 (fix, küszöb nélkül)
- ``vector`` : chunkolt vektoros keresés, top-k
- ``graph``  : csak gráfbejárás (tények + metszet-sorok)
- ``hybrid`` : vektor + gráf, RRF-fúzióval, a tényekkel kiegészítve
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from .chunking import Chunk
from .embed import Embedder
from .entities import EntityIndex
from .retrieval import (
    ChunkHit,
    GraphResult,
    fetch_chunks,
    graph_chunk_ids,
    graph_search,
    rrf,
    vector_search,
)
from .store import GraphStore

try:  # a metrikák nem kötelezőek (Prometheus a 06-os ágból)
    from prometheus_client import Histogram

    STAGE_SECONDS = Histogram(
        "pokegraph_stage_seconds", "PokéGraphRAG lépések ideje", ["mode", "stage"]
    )
except Exception:  # pragma: no cover
    STAGE_SECONDS = None

MODES = ("naive", "vector", "graph", "hybrid")
NO_ANSWER = "Nincs elég információ a forrásokban a válaszhoz."
DEFAULT_MODEL = os.environ.get("POKEGRAPH_MODEL", "gemini-3.5-flash")

PROMPT = """Te egy Pokédex-asszisztens vagy. Kizárólag az alábbi FORRÁSOK alapján válaszolj.
Ha a források nem elegendőek a válaszhoz, pontosan ezt írd: "{no_answer}"
Szabályok:
- Röviden, magyarul válaszolj, de a Pokémon-, típus-, mozgás- és képességneveket angolul, úgy,
  ahogy a forrásokban szerepelnek.
- Többugrásos kérdésnél (pl. előfejlődés típusa) kövesd végig a kapcsolatokat a tények között.
- Listázásnál minden, a forrásokban szereplő megfelelő nevet add meg, és ne találj ki újat.
- A válasz végén hivatkozz a felhasznált forrásokra: [C1], [G2] formában.

{sources}

KÉRDÉS: {question}
VÁLASZ:"""


def _is_retryable(exc: Exception) -> bool:
    return getattr(exc, "code", None) in (429, 500, 503)


@dataclass
class Evidence:
    chunks: list[ChunkHit] = field(default_factory=list)
    graph: GraphResult = field(default_factory=GraphResult)

    @property
    def empty(self) -> bool:
        return not self.chunks and self.graph.empty

    def render(self) -> tuple[str, dict]:
        """Számozott forrásblokk a promptnak + a hivatkozások szótára a kliensnek."""
        lines, refs = [], {}
        if self.chunks:
            lines.append("FORRÁSOK (szövegrészletek):")
        for i, c in enumerate(self.chunks, start=1):
            lines.append(f"[C{i}] ({c.id}) {c.text}")
            refs[f"C{i}"] = {
                "id": c.id,
                "text": c.text,
                "source": c.source,
                "distance": c.distance,
            }
        graph_items = [f.text() for f in self.graph.facts] + self.graph.lines
        if graph_items:
            lines.append("\nFORRÁSOK (tudásgráf-tények):")
        for i, text in enumerate(graph_items, start=1):
            lines.append(f"[G{i}] {text}")
            refs[f"G{i}"] = {"text": text}
        return "\n".join(lines), refs


class PokeRAG:
    def __init__(
        self,
        gemini,
        store: GraphStore,
        collection,
        embedder: Embedder,
        index: EntityIndex,
        model: str = DEFAULT_MODEL,
        max_distance: float | None = None,
    ):
        self.gemini, self.store, self.collection = gemini, store, collection
        self.embedder, self.index, self.model = embedder, index, model
        self.max_distance = max_distance

    # ---------------------------------------------------------------- retrieval

    async def retrieve(
        self, question: str, mode: str, k: int = 8, hops: int = 3
    ) -> Evidence:
        if mode not in MODES:
            raise ValueError(f"Ismeretlen mód: {mode} (lehetséges: {', '.join(MODES)})")
        ev = Evidence()
        if mode == "naive":
            ev.chunks = await vector_search(
                self.collection, self.embedder, question, k=2
            )
        elif mode == "vector":
            ev.chunks = await vector_search(
                self.collection,
                self.embedder,
                question,
                k=k,
                max_distance=self.max_distance,
            )
        elif mode == "graph":
            ev.graph = await graph_search(self.store, self.index, question, hops=hops)
        else:  # hybrid
            vec = await vector_search(
                self.collection,
                self.embedder,
                question,
                k=k,
                max_distance=self.max_distance,
            )
            ev.graph = await graph_search(self.store, self.index, question, hops=hops)
            fused = rrf([[h.id for h in vec], graph_chunk_ids(ev.graph, k)])[:k]
            by_id = {h.id: h for h in vec}
            missing = [cid for cid, _ in fused if cid not in by_id]
            texts = await fetch_chunks(self.collection, missing)
            for cid, _ in fused:
                if cid in by_id:
                    ev.chunks.append(by_id[cid])
                elif cid in texts:
                    ev.chunks.append(ChunkHit(cid, texts[cid], None, "graph"))
        return ev

    # ---------------------------------------------------------------- generálás

    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        reraise=True,
    )
    async def _generate(self, prompt: str) -> str:
        response = await self.gemini.models.generate_content(
            model=self.model, contents=prompt, config={"temperature": 0.0}
        )
        return (response.text or "").strip()

    async def ask(
        self, question: str, mode: str = "hybrid", k: int = 8, hops: int = 3
    ) -> dict:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        ev = await self.retrieve(question, mode, k=k, hops=hops)
        timings["retrieval"] = time.perf_counter() - t0

        sources, refs = ev.render()
        if ev.empty:
            answer, refused = NO_ANSWER, True
            timings["generation"] = 0.0
        else:
            t1 = time.perf_counter()
            answer = await self._generate(
                PROMPT.format(no_answer=NO_ANSWER, sources=sources, question=question)
            )
            timings["generation"] = time.perf_counter() - t1
            refused = answer.startswith(NO_ANSWER[:20])

        if STAGE_SECONDS is not None:
            for stage, seconds in timings.items():
                STAGE_SECONDS.labels(mode, stage).observe(seconds)
        return {
            "question": question,
            "mode": mode,
            "answer": answer,
            "refused": refused,
            "anchors": [{"kind": a.kind, "name": a.name} for a in ev.graph.anchors],
            "evidence": {
                "chunks": [
                    {
                        "id": c.id,
                        "text": c.text,
                        "source": c.source,
                        "distance": c.distance,
                    }
                    for c in ev.chunks
                ],
                "facts": [f.text() for f in ev.graph.facts],
                "lines": ev.graph.lines,
            },
            "edges": [
                {
                    "source": f.subject.name,
                    "source_kind": f.subject.kind,
                    "rel": f.rel,
                    "target": f.object.name,
                    "target_kind": f.object.kind,
                }
                for f in ev.graph.facts
            ],
            "evidence_text": sources,
            "references": refs,
            "timings": {k_: round(v, 3) for k_, v in timings.items()},
        }

    async def compare(
        self, question: str, modes: tuple[str, ...] = MODES, **kw
    ) -> list[dict]:
        return [await self.ask(question, m, **kw) for m in modes]


# ---------------------------------------------------------------- betáplálás


async def ingest_chunks(
    collection, embedder: Embedder, chunks: list[Chunk], batch: int = 200
) -> dict:
    """Idempotens: csak a még hiányzó chunkokat embedeli (az embedding API-hívás a drága rész)."""
    import asyncio

    existing: set[str] = set()
    for i in range(0, len(chunks), 500):
        ids = [c.id for c in chunks[i : i + 500]]
        got = await asyncio.to_thread(collection.get, ids=ids, include=[])
        existing.update(got["ids"])
    todo = [c for c in chunks if c.id not in existing]
    for i in range(0, len(todo), batch):
        part = todo[i : i + batch]
        embeddings = await embedder.embed([c.text for c in part])
        await asyncio.to_thread(
            collection.upsert,
            ids=[c.id for c in part],
            documents=[c.text for c in part],
            embeddings=embeddings,
            metadatas=[c.metadata for c in part],
        )
    return {
        "total_chunks": len(chunks),
        "newly_embedded": len(todo),
        "already_present": len(chunks) - len(todo),
    }
