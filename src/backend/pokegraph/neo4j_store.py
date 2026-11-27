from neo4j import GraphDatabase

from .models import Entity, Fact


class Neo4jStore:
    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password="password123"):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def clear(self):
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def add_facts(self, facts):
        by_rel = {}
        for fact in facts:
            if fact.rel not in by_rel:
                by_rel[fact.rel] = []
            by_rel[fact.rel].append(
                {
                    "s_kind": fact.subject.kind,
                    "s_name": fact.subject.name,
                    "o_kind": fact.object.kind,
                    "o_name": fact.object.name,
                }
            )

        with self.driver.session() as session:
            session.run(
                "CREATE INDEX entity_key IF NOT EXISTS "
                "FOR (e:Entity) ON (e.kind, e.name)"
            )
            for rel, rows in by_rel.items():
                query = (
                    "UNWIND $rows AS row "
                    "MERGE (a:Entity {kind: row.s_kind, name: row.s_name}) "
                    "MERGE (b:Entity {kind: row.o_kind, name: row.o_name}) "
                    f"MERGE (a)-[:{rel}]->(b)"
                )
                session.run(query, rows=rows)

    def facts_about(self, entity):
        query = (
            "MATCH (a:Entity)-[r]->(b:Entity) "
            "WHERE (a.kind = $kind AND a.name = $name) "
            "OR (b.kind = $kind AND b.name = $name) "
            "RETURN a.kind AS s_kind, a.name AS s_name, type(r) AS rel, "
            "b.kind AS o_kind, b.name AS o_name"
        )
        with self.driver.session() as session:
            result = session.run(query, kind=entity.kind, name=entity.name)
            facts = []
            for row in result:
                subject = Entity(row["s_kind"], row["s_name"])
                obj = Entity(row["o_kind"], row["o_name"])
                facts.append(Fact(subject, row["rel"], obj))
            return facts