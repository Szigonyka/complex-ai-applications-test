"""Retrieval: vektoros keresés (ChromaDB), gráfbejárás (Neo4j/memória), RRF-fúzió."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field

from .chunking import card_id
from .embed import Embedder
from .entities import EntityIndex
from .models import (
    ABILITY,
    CHART_RELS,
    MOVE,
    POKEMON,
    STRUCTURAL_RELS,
    TYPE,
    Entity,
    Fact,
)
from .store import GraphStore


@dataclass
class ChunkHit:
    id: str
    text: str
    distance: float | None = None
    source: str = "vector"  # vector | graph


@dataclass
class GraphResult:
    anchors: list[Entity] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    lines: list[str] = field(
        default_factory=list
    )  # összegző sorok (pl. metszet-eredmény)
    ranked_pokemon: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.facts and not self.lines


# ------------------------------------------------------------------ vektoros keresés


async def vector_search(
    collection,
    embedder: Embedder,
    question: str,
    k: int = 8,
    max_distance: float | None = None,
) -> list[ChunkHit]:
    [query_embedding] = await embedder.embed([question])
    res = await asyncio.to_thread(
        collection.query,
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "distances"],
    )
    hits = [
        ChunkHit(i, d, dist, "vector")
        for i, d, dist in zip(res["ids"][0], res["documents"][0], res["distances"][0])
    ]
    if max_distance is not None:
        hits = [h for h in hits if h.distance is None or h.distance <= max_distance]
    return hits


async def fetch_chunks(collection, ids: list[str]) -> dict[str, str]:
    if not ids:
        return {}
    res = await asyncio.to_thread(collection.get, ids=ids, include=["documents"])
    return dict(zip(res["ids"], res["documents"]))


# ------------------------------------------------------------------ gráfbejárás


def _cap_per_rel(facts: list[Fact], cap: int) -> list[Fact]:
    seen: Counter = Counter()
    out = []
    for f in sorted(facts, key=lambda f: (f.rel, f.subject.name, f.object.name)):
        seen[f.rel] += 1
        if seen[f.rel] <= cap:
            out.append(f)
    return out


async def graph_search(
    store: GraphStore,
    index: EntityIndex,
    question: str,
    hops: int = 3,
    per_rel: int = 15,
    max_facts: int = 90,
    anchors: list[Entity] | None = None,
) -> GraphResult:
    """Horgonyok (a kérdésben szereplő entitások) körüli részgráf + metszet-keresés.

    - 1. ugrás: az összes kapcsolat (relációnként korlátozva).
    - 2.+ ugrás: csak strukturális élek (fejlődés, típus, típustáblázat) Pokémon-szomszédokból,
      így a többugrásos kérdések (előfejlődés típusa, végső alak) megoldhatók anélkül, hogy a
      kontextus a mozgás- és képességlistákkal elárasztódna.
    - Ha legalább két nem-Pokémon horgony van (pl. típus + mozgás), a közös Pokémonokat
      metszettel számoljuk ki.
    """
    anchors = anchors if anchors is not None else index.link(question)
    result = GraphResult(anchors=list(anchors))
    if not anchors:
        return result

    facts: dict[Fact, int] = {}
    scores: Counter = Counter()
    visited: set[Entity] = set(anchors)
    frontier: list[Entity] = list(anchors)

    for hop in range(1, hops + 1):
        next_frontier: list[Entity] = []
        for ent in frontier:
            fs = await store.expand(ent)
            if hop > 1:
                allowed = CHART_RELS if ent.kind == TYPE else STRUCTURAL_RELS
                fs = [f for f in fs if f.rel in allowed]
            for f in _cap_per_rel(fs, per_rel):
                facts.setdefault(f, hop)
                other = f.other(ent)
                if other.kind == POKEMON:
                    scores[other.name] += 1.0 / hop
                if (
                    hop < hops
                    and ent.kind == POKEMON
                    and f.rel in (STRUCTURAL_RELS[:2])
                    and other not in visited
                ):
                    visited.add(other)
                    next_frontier.append(other)
        frontier = next_frontier

    for a in anchors:
        if a.kind == POKEMON:
            scores[a.name] += 5.0

    group = [a for a in anchors if a.kind in (TYPE, MOVE, ABILITY)]
    if len(group) >= 2:
        sets = [set(await store.pokemon_of(a)) for a in group]
        common = sorted(set.intersection(*sets))
        label = " + ".join(f"{a.name} ({a.kind})" for a in group)
        result.lines.append(
            f"Pokémon, amelyek mindegyik feltételnek megfelelnek [{label}]: "
            + (
                ", ".join(common[:60]) + (" ..." if len(common) > 60 else "")
                if common
                else "nincs ilyen Pokémon"
            )
            + f" (összesen: {len(common)})"
        )
        for name in common:
            scores[name] += 3.0
    elif len(group) == 1:
        members = await store.pokemon_of(group[0])
        result.lines.append(
            f"{group[0].name} ({group[0].kind}) kapcsolódó Pokémonjai: "
            + (", ".join(members[:60]) + (" ..." if len(members) > 60 else ""))
            + f" (összesen: {len(members)})"
        )
        for name in members[:per_rel]:
            scores[name] += 1.0

    ordered = sorted(
        facts, key=lambda f: (facts[f], f.rel, f.subject.name, f.object.name)
    )
    result.facts = ordered[:max_facts]
    result.ranked_pokemon = [
        n for n, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return result


# ------------------------------------------------------------------ fúzió


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: több rangsorolt lista egyesítése."""
    scores: Counter = Counter()
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def graph_chunk_ids(result: GraphResult, limit: int) -> list[str]:
    return [card_id(n) for n in result.ranked_pokemon[:limit]]
