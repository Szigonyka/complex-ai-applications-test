from dataclasses import dataclass

from .chunking import chunk_pokedex
from .data import load_pokemon, load_type_chart
from .entities import EntityIndex
from .metrics import ANSWERS, STAGE_SECONDS
from .retrieval import (
    fetch_chunks,
    graph_chunk_ids,
    graph_search,
    rrf,
    vector_search,
)
from .store import InMemoryStore, dex_facts

BATCH_SIZE = 100

REFUSAL = "Nincs elég információ a forrásokban a válaszhoz."


@dataclass
class Retrieved:
    chunks: list
    facts: list


@dataclass
class Answer:
    text: str
    mode: str
    chunks: list
    facts: list


def get_collection(client, name="pokedex"):
    return client.get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )


def ingest_chunks(collection, embedder, chunks):
    stored = set(collection.get(include=[])["ids"])
    missing = [chunk for chunk in chunks if chunk.id not in stored]
    for start in range(0, len(missing), BATCH_SIZE):
        batch = missing[start : start + BATCH_SIZE]
        texts = [chunk.text for chunk in batch]
        collection.upsert(
            ids=[chunk.id for chunk in batch],
            documents=texts,
            embeddings=embedder.embed_documents(texts),
            metadatas=[
                {"pokemon": chunk.pokemon, "kind": chunk.kind} for chunk in batch
            ],
        )
        print(f"embedded {start + len(batch)}/{len(missing)} chunks")


def build_prompt(question, retrieved, history=None):
    lines = [
        "You are a Pokémon expert. Answer the question using ONLY the",
        "numbered sources below. Cite the sources you use, like [C1] or [G2].",
        "Answer in the language of the question.",
        "The [G] sources are graph facts, read them in the direction of the",
        "arrow. You may combine sources and reverse a relation: for example",
        '"B -EVOLVES_FROM-> A" means that A evolves into B.',
        "If only a part of the question can be answered, answer that part and",
        "say in your own words what is missing. If nothing is missing, do not",
        "mention it.",
        "If the sources contain nothing useful for the question, reply",
        f'exactly: "{REFUSAL}"',
        "Never add that sentence to an answer.",
        "",
    ]
    for number, (chunk_id, text) in enumerate(retrieved.chunks, start=1):
        lines.append(f"[C{number}] {text}")
    for number, fact in enumerate(retrieved.facts, start=1):
        lines.append(f"[G{number}] {fact.text()}")
    if history:
        lines.append("")
        lines.append(
            "Conversation so far (use it only to understand what the "
            "question refers to, not as a source of facts):"
        )
        for message in history:
            speaker = "User" if message["role"] == "user" else "Assistant"
            lines.append(f"{speaker}: {message['content']}")
    lines.append("")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


class PokeRAG:
    def __init__(self, embedder, collection, store, index, llm=None, translate=False):
        self.embedder = embedder
        self.collection = collection
        self.store = store
        self.index = index
        self.llm = llm
        self.translate = translate

    def to_english(self, question):
        if not self.translate:
            return question
        prompt = (
            "Translate this question to English for a search engine. "
            "Keep Pokémon names unchanged. If it is already in English, "
            "repeat it. Reply with the translation only.\n\n" + question
        )
        return self.llm.generate(prompt).strip()

    def retrieve(self, question, mode="hybrid", k=5):
        if mode == "naive":
            return Retrieved([], [])

        vector_ids = []
        graph_ids = []
        facts = []
        if mode in ("vector", "hybrid"):
            vector_ids = vector_search(
                self.to_english(question), self.embedder, self.collection, k=k * 2
            )
        if mode in ("graph", "hybrid"):
            facts = graph_search(question, self.index, self.store)
            graph_ids = graph_chunk_ids(facts)

        ids = rrf([vector_ids, graph_ids])[:k]
        return Retrieved(fetch_chunks(self.collection, ids), facts)

    def search_text(self, question, history):
        if not history:
            return question
        if graph_search(question, self.index, self.store):
            return question
        earlier = [m["content"] for m in history if m["role"] == "user"]
        if not earlier:
            return question
        return earlier[-1] + " " + question

    def answer(self, question, mode="hybrid", k=5, history=None):
        with STAGE_SECONDS.labels(stage="retrieve", mode=mode).time():
            text = self.search_text(question, history)
            retrieved = self.retrieve(text, mode, k)

        if mode == "naive":
            prompt = f"Answer briefly: {question}"
        elif not retrieved.chunks and not retrieved.facts:
            ANSWERS.labels(mode=mode, result="refused").inc()
            return Answer(REFUSAL, mode, [], [])
        else:
            prompt = build_prompt(question, retrieved, history)

        with STAGE_SECONDS.labels(stage="generate", mode=mode).time():
            text = self.llm.generate(prompt).strip()

        if text != REFUSAL:
            text = text.replace(REFUSAL, "").strip()
        result = "refused" if text == REFUSAL else "answered"
        ANSWERS.labels(mode=mode, result=result).inc()
        if text == REFUSAL:
            return Answer(REFUSAL, mode, [], [])
        return Answer(text, mode, retrieved.chunks, retrieved.facts)


def build_rag(embedder, client, llm=None, store=None, name="pokedex", translate=False):
    pokemon = load_pokemon()
    facts = dex_facts(pokemon, load_type_chart())
    if store is None:
        store = InMemoryStore()
    store.add_facts(facts)
    index = EntityIndex({e for f in facts for e in (f.subject, f.object)})
    collection = get_collection(client, name)
    ingest_chunks(collection, embedder, chunk_pokedex(pokemon))
    return PokeRAG(embedder, collection, store, index, llm, translate)