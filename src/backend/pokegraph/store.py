"""Gráf-tárolók azonos interfésszel: memóriabeli (tesztekhez, offline kiértékeléshez) és Neo4j.

Minden Cypher-lekérdezés paraméterezett, a címkék és kapcsolattípusok fix, kódban szereplő
konstansok - semmilyen felhasználói/LLM-szöveg nem kerül a lekérdezés szövegébe.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

from .data import Pokedex
from .models import (
    ABILITY,
    CAN_LEARN,
    CHART_RELS,
    EVOLVES_FROM,
    HAS_ABILITY,
    HAS_TYPE,
    KINDS,
    MOVE,
    POKEMON,
    TYPE,
    Entity,
    Fact,
)


class GraphStore(Protocol):
    async def load(self, dex: Pokedex, reset: bool = False) -> dict: ...
    async def stats(self) -> dict: ...
    async def names(self) -> dict[str, list[str]]: ...
    async def expand(self, entity: Entity) -> list[Fact]: ...
    async def pokemon_of(self, entity: Entity) -> list[str]: ...


def dex_facts(dex: Pokedex) -> list[Fact]:
    facts: list[Fact] = []
    for p in dex.pokemon.values():
        me = Entity(POKEMON, p.name)
        facts += [Fact(me, HAS_TYPE, Entity(TYPE, t)) for t in p.types]
        facts += [Fact(me, HAS_ABILITY, Entity(ABILITY, a)) for a in p.abilities]
        facts += [Fact(me, CAN_LEARN, Entity(MOVE, m)) for m in p.moves]
        if p.evolves_from:
            facts.append(Fact(me, EVOLVES_FROM, Entity(POKEMON, p.evolves_from)))
    facts += [
        Fact(Entity(TYPE, a), rel, Entity(TYPE, d)) for a, rel, d in dex.type_chart
    ]
    return facts


_MEMBER_REL = {TYPE: HAS_TYPE, MOVE: CAN_LEARN, ABILITY: HAS_ABILITY}


class InMemoryStore:
    def __init__(self):
        self._by_entity: dict[Entity, list[Fact]] = defaultdict(list)
        self._names: dict[str, list[str]] = {k: [] for k in KINDS}
        self._facts: list[Fact] = []

    async def load(self, dex: Pokedex, reset: bool = False) -> dict:
        self._by_entity.clear()
        self._facts = dex_facts(dex)
        for f in self._facts:
            self._by_entity[f.subject].append(f)
            self._by_entity[f.object].append(f)
        self._names = dex.names()
        return await self.stats()

    async def stats(self) -> dict:
        rels: dict[str, int] = defaultdict(int)
        for f in self._facts:
            rels[f.rel] += 1
        return {
            "nodes": {k: len(v) for k, v in self._names.items()},
            "relationships": dict(rels),
            "backend": "memory",
        }

    async def names(self) -> dict[str, list[str]]:
        return self._names

    async def expand(self, entity: Entity) -> list[Fact]:
        return list(self._by_entity.get(entity, []))

    async def pokemon_of(self, entity: Entity) -> list[str]:
        if entity.kind == POKEMON:
            return sorted(
                {
                    f.other(entity).name
                    for f in self._by_entity.get(entity, [])
                    if f.rel == EVOLVES_FROM
                }
            )
        rel = _MEMBER_REL[entity.kind]
        return sorted(
            f.subject.name
            for f in self._by_entity.get(entity, [])
            if f.rel == rel and f.object == entity
        )


# ---------------------------------------------------------------- Neo4j

LABEL = {POKEMON: "Pokemon", TYPE: "PokeType", MOVE: "PokeMove", ABILITY: "PokeAbility"}
KIND_OF_LABEL = {v: k for k, v in LABEL.items()}

_CONSTRAINTS = [
    f"CREATE CONSTRAINT poke_{kind}_name IF NOT EXISTS FOR (n:{label}) REQUIRE n.name IS UNIQUE"
    for kind, label in LABEL.items()
]

_EXPAND = {
    kind: (
        f"MATCH (n:{label} {{name: $name}})-[r]-(m) "
        "RETURN n.name AS n, type(r) AS rel, startNode(r) = n AS outgoing, "
        "m.name AS m, labels(m)[0] AS mlabel"
    )
    for kind, label in LABEL.items()
}

_MEMBERS = {
    TYPE: f"MATCH (p:Pokemon)-[:{HAS_TYPE}]->(:PokeType {{name: $name}}) RETURN p.name AS name",
    MOVE: f"MATCH (p:Pokemon)-[:{CAN_LEARN}]->(:PokeMove {{name: $name}}) RETURN p.name AS name",
    ABILITY: f"MATCH (p:Pokemon)-[:{HAS_ABILITY}]->(:PokeAbility {{name: $name}}) "
    "RETURN p.name AS name",
    POKEMON: f"MATCH (:Pokemon {{name: $name}})-[:{EVOLVES_FROM}]-(q:Pokemon) RETURN q.name AS name",
}

_BATCH = 1000


class Neo4jStore:
    def __init__(self, driver, database: str | None = None):
        self.driver, self.database = driver, database

    async def _run(self, cypher: str, **params) -> list[dict]:
        async with self.driver.session(database=self.database) as session:
            result = await session.run(cypher, **params)
            return await result.data()

    async def _batched(self, cypher: str, rows: list[dict]) -> None:
        for i in range(0, len(rows), _BATCH):
            await self._run(cypher, rows=rows[i : i + _BATCH])

    async def load(self, dex: Pokedex, reset: bool = False) -> dict:
        if reset:
            for label in LABEL.values():
                await self._run(f"MATCH (n:{label}) DETACH DELETE n")
        for stmt in _CONSTRAINTS:
            await self._run(stmt)

        facts = dex_facts(dex)
        await self._batched(
            "UNWIND $rows AS r MERGE (:PokeType {name: r.name})",
            [{"name": t} for t in dex.types],
        )
        await self._batched(
            "UNWIND $rows AS r MERGE (p:Pokemon {name: r.name}) "
            "SET p.pokedex_id = r.id, p.generation = r.generation",
            [
                {"name": p.name, "id": p.id, "generation": p.generation}
                for p in dex.pokemon.values()
            ],
        )
        for kind in (MOVE, ABILITY):
            label = LABEL[kind]
            await self._batched(
                f"UNWIND $rows AS r MERGE (:{label} {{name: r.name}})",
                [{"name": n} for n in dex.names()[kind]],
            )

        templates = {
            HAS_TYPE: "MATCH (a:Pokemon {name: r.a}) MATCH (b:PokeType {name: r.b}) "
            f"MERGE (a)-[:{HAS_TYPE}]->(b)",
            HAS_ABILITY: "MATCH (a:Pokemon {name: r.a}) MATCH (b:PokeAbility {name: r.b}) "
            f"MERGE (a)-[:{HAS_ABILITY}]->(b)",
            CAN_LEARN: "MATCH (a:Pokemon {name: r.a}) MATCH (b:PokeMove {name: r.b}) "
            f"MERGE (a)-[:{CAN_LEARN}]->(b)",
            EVOLVES_FROM: "MATCH (a:Pokemon {name: r.a}) MATCH (b:Pokemon {name: r.b}) "
            f"MERGE (a)-[:{EVOLVES_FROM}]->(b)",
        }
        for rel in CHART_RELS:
            templates[rel] = (
                "MATCH (a:PokeType {name: r.a}) MATCH (b:PokeType {name: r.b}) "
                f"MERGE (a)-[:{rel}]->(b)"
            )
        for rel, body in templates.items():
            rows = [
                {"a": f.subject.name, "b": f.object.name} for f in facts if f.rel == rel
            ]
            await self._batched("UNWIND $rows AS r " + body, rows)
        return await self.stats()

    async def stats(self) -> dict:
        nodes = {}
        for kind, label in LABEL.items():
            rows = await self._run(f"MATCH (n:{label}) RETURN count(n) AS c")
            nodes[kind] = rows[0]["c"]
        rels = await self._run(
            "MATCH (:Pokemon|PokeType)-[r]->() WHERE type(r) IN $types "
            "RETURN type(r) AS t, count(r) AS c",
            types=[HAS_TYPE, HAS_ABILITY, CAN_LEARN, EVOLVES_FROM, *CHART_RELS],
        )
        return {
            "nodes": nodes,
            "relationships": {r["t"]: r["c"] for r in rels},
            "backend": "neo4j",
        }

    async def names(self) -> dict[str, list[str]]:
        out = {}
        for kind, label in LABEL.items():
            rows = await self._run(
                f"MATCH (n:{label}) RETURN n.name AS name ORDER BY name"
            )
            out[kind] = [r["name"] for r in rows]
        return out

    async def expand(self, entity: Entity) -> list[Fact]:
        rows = await self._run(_EXPAND[entity.kind], name=entity.name)
        facts = []
        for r in rows:
            other_kind = KIND_OF_LABEL.get(r["mlabel"])
            if other_kind is None:
                continue  # nem PokéGraph csomópont (pl. a kurzus másik gráfja)
            me, other = Entity(entity.kind, r["n"]), Entity(other_kind, r["m"])
            facts.append(
                Fact(me, r["rel"], other)
                if r["outgoing"]
                else Fact(other, r["rel"], me)
            )
        return facts

    async def pokemon_of(self, entity: Entity) -> list[str]:
        rows = await self._run(
            _MEMBERS[entity.kind] + " ORDER BY name", name=entity.name
        )
        return [r["name"] for r in rows]
