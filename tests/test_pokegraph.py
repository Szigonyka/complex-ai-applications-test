import chromadb
import pytest

from src.backend.pokegraph.chunking import chunk_pokedex, slugify, window_chunks
from src.backend.pokegraph.pipeline import PokeRAG
from src.backend.pokegraph.data import load_pokemon, load_type_chart
from src.backend.pokegraph.embed import HashEmbedder
from src.backend.pokegraph.entities import EntityIndex
from src.backend.pokegraph.llm import EchoLLM
from src.backend.pokegraph.models import (
    CAN_LEARN,
    HAS_TYPE,
    MOVE,
    POKEMON,
    SUPER_EFFECTIVE,
    TYPE,
    Entity,
    Fact,
)
from src.backend.pokegraph.pipeline import REFUSAL, build_rag
from src.backend.pokegraph.retrieval import graph_chunk_ids, graph_search, rrf
from src.backend.pokegraph.store import InMemoryStore, dex_facts

FIRE = Entity(TYPE, "Fire")
GRASS = Entity(TYPE, "Grass")


@pytest.fixture(scope="module")
def facts():
    return dex_facts(load_pokemon(), load_type_chart())


@pytest.fixture(scope="module")
def store(facts):
    store = InMemoryStore()
    store.add_facts(facts)
    return store


@pytest.fixture(scope="module")
def index(facts):
    return EntityIndex({e for f in facts for e in (f.subject, f.object)})


@pytest.fixture(scope="module")
def rag():
    return build_rag(HashEmbedder(), chromadb.EphemeralClient(), EchoLLM())


def test_slugify():
    assert slugify("Mr. Mime") == "mr-mime"
    assert slugify("Nidoran♀") == "nidoran-f"


def test_window_chunks_overlap():
    windows = window_chunks(["aaaa", "bbbb", "cccc"], max_chars=10)
    assert windows == ["aaaa bbbb", "bbbb cccc"]


def test_chunk_ids_are_unique():
    chunks = chunk_pokedex(load_pokemon())
    ids = [chunk.id for chunk in chunks]
    assert len(ids) == len(set(ids))
    assert len(ids) == 1887


def test_embedder_is_deterministic_and_normalised():
    embedder = HashEmbedder()
    first = embedder.embed_query("Fire is strong against Grass")
    second = embedder.embed_query("Fire is strong against Grass")
    assert first == second
    assert len(first) == 256
    assert abs(sum(x * x for x in first) - 1) < 1e-9


def test_embedder_empty_text():
    vector = HashEmbedder().embed_query("")
    assert vector == [0.0] * 256


def test_rrf_prefers_items_in_both_lists():
    assert rrf([["a", "b"], ["b", "c"]]) == ["b", "a", "c"]


def test_dex_facts(facts):
    assert len(facts) == 5648
    assert Fact(FIRE, SUPER_EFFECTIVE, GRASS) in facts


def test_link_english(index):
    assert index.link("Is Fire strong against Grass?") == [FIRE, GRASS]


def test_link_hungarian(index):
    assert FIRE in index.link("Melyik tűz típusú Pokémon?")
    charmander = Entity(POKEMON, "Charmander")
    assert charmander in index.link("Mit tud a Charmanderrel?")


def test_graph_search_direct(index, store):
    found = graph_search("Is Fire strong against Grass?", index, store)
    assert found[0] == Fact(FIRE, SUPER_EFFECTIVE, GRASS)


def test_graph_search_no_anchor(index, store):
    assert graph_search("Hello there", index, store) == []


def test_graph_chunk_ids():
    charmander = Entity(POKEMON, "Charmander")
    has_type = Fact(charmander, HAS_TYPE, FIRE)
    can_learn = Fact(charmander, CAN_LEARN, Entity(MOVE, "Flamethrower"))
    ids = graph_chunk_ids([has_type, can_learn])
    assert ids == ["card::charmander", "moves::charmander"]


def test_retrieval_modes(rag):
    question = "Which Fire-type Pokémon can learn Flamethrower?"

    naive = rag.retrieve(question, "naive")
    assert naive.chunks == [] and naive.facts == []

    vector = rag.retrieve(question, "vector")
    assert len(vector.chunks) == 5 and vector.facts == []

    graph = rag.retrieve(question, "graph")
    assert graph.chunks and graph.facts

    hybrid = rag.retrieve(question, "hybrid")
    assert hybrid.chunks and hybrid.facts


def test_answer_prompt_and_refusal(rag):
    answer = rag.answer("Is Fire strong against Grass?", "graph")
    assert "[G1] Fire -SUPER_EFFECTIVE_AGAINST-> Grass" in answer.text
    assert answer.facts

    refused = rag.answer("Hello there", "graph")
    assert refused.text == REFUSAL


def test_naive_answer(rag):
    answer = rag.answer("Hello", "naive")
    assert answer.text == "Answer briefly: Hello"

def test_type_question_returns_type_chart(store, index):
    facts = graph_search("Mi erős a víz típus ellen?", index, store)
    texts = [fact.text() for fact in facts]
    assert "Grass -SUPER_EFFECTIVE_AGAINST-> Water" in texts
    assert "Electric -SUPER_EFFECTIVE_AGAINST-> Water" in texts

class FakeTranslator:
    def generate(self, prompt):
        return "Which Pokémon has a flame on its tail?"


def test_question_is_translated_for_vector_search(rag):
    translating = PokeRAG(
        rag.embedder, rag.collection, rag.store, rag.index, FakeTranslator(), True
    )
    english = rag.retrieve("Which Pokémon has a flame on its tail?", "vector")
    hungarian = translating.retrieve("Melyik pokémonnak ég láng a farkán?", "vector")
    assert hungarian.chunks == english.chunks