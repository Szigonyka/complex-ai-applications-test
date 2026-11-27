from .chunking import slugify
from .models import (
    CAN_LEARN,
    EVOLVES_FROM,
    HAS_ABILITY,
    HAS_TYPE,
    NO_EFFECT,
    NOT_VERY_EFFECTIVE,
    POKEMON,
    SUPER_EFFECTIVE,
)

RRF_K = 60

REL_ORDER = [
    HAS_TYPE,
    HAS_ABILITY,
    EVOLVES_FROM,
    SUPER_EFFECTIVE,
    NOT_VERY_EFFECTIVE,
    NO_EFFECT,
    CAN_LEARN,
]


def rrf(rankings, k=RRF_K):
    scores = {}
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0) + 1 / (k + position)
    return sorted(scores, key=scores.get, reverse=True)


def other_end(fact, entity):
    if fact.subject == entity:
        return fact.object
    return fact.subject


def rel_rank(fact):
    return REL_ORDER.index(fact.rel)


def add_new(found, facts):
    for fact in facts:
        if fact not in found:
            found.append(fact)


def graph_search(question, index, store, limit=20):
    anchors = index.link(question)
    if not anchors:
        return []

    found = []

    if len(anchors) >= 2:
        direct = []
        for anchor in anchors:
            for fact in store.facts_about(anchor):
                if fact.subject == fact.object:
                    continue
                if fact.subject in anchors and fact.object in anchors:
                    direct.append(fact)
        add_new(found, sorted(direct, key=rel_rank))

        if not found:
            neighbors = []
            for anchor in anchors:
                others = set()
                for fact in store.facts_about(anchor):
                    others.add(other_end(fact, anchor))
                neighbors.append(others)
            shared = set.intersection(*neighbors) - set(anchors)

            for fact in store.facts_about(anchors[0]):
                neighbor = other_end(fact, anchors[0])
                if neighbor not in shared:
                    continue
                for anchor in anchors:
                    for link in store.facts_about(anchor):
                        if other_end(link, anchor) == neighbor:
                            add_new(found, [link])

    if not found:
        per_anchor = max(limit // len(anchors), 1)
        for anchor in anchors:
            facts = sorted(store.facts_about(anchor), key=rel_rank)
            add_new(found, facts[:per_anchor])

    return found[:limit]


def vector_search(question, embedder, collection, k=8):
    vector = embedder.embed_query(question)
    result = collection.query(query_embeddings=[vector], n_results=k)
    return result["ids"][0]


def graph_chunk_ids(facts):
    ids = []
    for fact in facts:
        kind = "moves" if fact.rel == CAN_LEARN else "card"
        for entity in (fact.subject, fact.object):
            if entity.kind == POKEMON:
                chunk_id = f"{kind}::{slugify(entity.name)}"
                if chunk_id not in ids:
                    ids.append(chunk_id)
    return ids


def fetch_chunks(collection, ids):
    if not ids:
        return []
    result = collection.get(ids=ids)
    texts = dict(zip(result["ids"], result["documents"]))
    return [(chunk_id, texts[chunk_id]) for chunk_id in ids if chunk_id in texts]