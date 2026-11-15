"""Offline tesztek: nincs szükség Gemini-kulcsra, Neo4j-re vagy hálózatra.

A tesztadat (tests/fixtures/pokeapi) a PokéAPI CSV-k kis részhalmaza; a Gemini helyett hamis
kliens, az embedding helyett hash-alapú embedder fut, a gráf pedig a memóriabeli tárolóban.
"""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.backend.pokegraph.chunking import card_id, chunk_pokedex, window_chunks
from src.backend.pokegraph.data import load_pokedex, norm, slugify
from src.backend.pokegraph.embed import HashEmbedder
from src.backend.pokegraph.entities import EntityIndex
from src.backend.pokegraph.evalset import (
    CATEGORIES,
    build_questions,
    evidence_recall,
    predicted_names,
    prf,
)
from src.backend.pokegraph.evaluate import run_eval, summarize, to_markdown
from src.backend.pokegraph.ingest import get_collection, ingest_all
from src.backend.pokegraph.pipeline import MODES, NO_ANSWER, PokeRAG
from src.backend.pokegraph.retrieval import graph_search, rrf
from src.backend.pokegraph.store import InMemoryStore

FIXTURES = Path(__file__).parent / "fixtures" / "pokeapi"


def run(coro):
    return asyncio.run(coro)


class _Resp:
    def __init__(self, text):
        self.text = text


class FakeGemini:
    """Hamis LLM: eltárolja a promptokat, és egy fix választ ad."""

    def __init__(self, answer="Fire [G1]"):
        self.prompts, self.answer = [], answer
        outer = self

        class _Models:
            async def generate_content(self, model, contents, config=None):
                outer.prompts.append(contents)
                return _Resp(outer.answer)

        self.models = _Models()


@pytest.fixture(scope="module")
def dex():
    return load_pokedex(FIXTURES)


@pytest.fixture()
def stack(dex, tmp_path):
    store, embedder = InMemoryStore(), HashEmbedder()
    collection = get_collection(str(tmp_path / "chroma"))
    run(ingest_all(dex, store, collection, embedder))
    index = EntityIndex(run(store.names()))
    gemini = FakeGemini()
    return PokeRAG(gemini, store, collection, embedder, index), gemini, store, index


# ---------------------------------------------------------------- adat


def test_load_pokedex(dex):
    assert dex.pokemon["Charmeleon"].evolves_from == "Charmander"
    assert dex.pokemon["Charmeleon"].types == ["Fire"]
    assert dex.pokemon["Mr. Mime"].types == ["Psychic", "Fairy"]
    assert "Nidoran♀" in dex.pokemon and "Farfetch'd" in dex.pokemon
    assert dex.pokemon["Eevee"].evolves_from is None
    assert dex.evolutions_of("Eevee") == ["Flareon", "Jolteon", "Vaporeon"]


def test_effectiveness_is_product_over_defender_types(dex):
    assert dex.effectiveness("Ground", ["Electric", "Steel"]) == 4.0
    assert dex.effectiveness("Water", ["Fire"]) == 2.0
    assert dex.effectiveness("Ground", ["Flying"]) == 0.0
    assert dex.effectiveness("Normal", ["Fire"]) == 1.0


def test_norm_and_slug():
    assert norm("Nidoran♀") == "nidoran f"
    assert norm("Tűz-típusú") == "tuz tipusu"
    assert slugify("Mr. Mime") == "mr-mime"
    assert slugify("Farfetch'd") == "farfetchd"
    assert card_id("Ho-Oh") == "card::ho-oh"


# ---------------------------------------------------------------- chunkolás


def test_window_chunks_overlap_and_no_duplicate_tail():
    chunks = window_chunks(["A a a.", "B b b.", "C c c."], max_chars=14, overlap=1)
    assert chunks == ["A a a. B b b.", "B b b. C c c."]
    assert window_chunks(["Only one."], max_chars=100) == ["Only one."]
    assert window_chunks([], max_chars=100) == []


def test_chunk_pokedex(dex):
    chunks = chunk_pokedex(dex)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    card = next(c for c in chunks if c.id == "card::charmeleon")
    assert "Fire-type" in card.text and "evolves from Charmander" in card.text
    assert all(len(c.text) < 900 for c in chunks if c.kind == "lore")
    assert {c.kind for c in chunks} == {"card", "moves", "lore"}


# ---------------------------------------------------------------- entitások


def test_entity_linking(dex):
    ix = EntityIndex(dex.names())
    link = lambda q: [str(e) for e in ix.link(q)]
    assert link("Milyen típusú az a Pokémon, amiből Charmeleon fejlődik ki?") == [
        "Charmeleon (pokemon)"
    ]
    assert link("Which Fire type Pokémon learn Ember?") == [
        "Fire (type)",
        "Ember (move)",
    ]
    assert link("Mely tűz-típusú Pokémonok tanulják az Ember mozgást?") == [
        "Fire (type)",
        "Ember (move)",
    ]
    assert link("Is Mr. Mime weak to Ghost? Nidoran♀ too") == [
        "Mr. Mime (pokemon)",
        "Ghost (type)",
        "Nidoran♀ (pokemon)",
    ]
    assert link("Vízzel és tűzzel szemben") == ["Water (type)", "Fire (type)"]
    assert link("a normal day") == []  # közszó, nincs nagy kezdőbetű
    assert link("a Normal típusú") == ["Normal (type)"]


# ---------------------------------------------------------------- fúzió


def test_rrf_rewards_agreement():
    fused = dict(rrf([["a", "b", "c"], ["c", "d"]]))
    assert fused["c"] > fused["b"] and fused["c"] > fused["d"]
    assert [i for i, _ in rrf([["x"], ["y"]])] == ["x", "y"]


# ---------------------------------------------------------------- gráfbejárás


def _fact_texts(result):
    return {f.text() for f in result.facts}


def test_graph_two_hop_pre_evolution_type(stack):
    _, _, store, index = stack
    q = "Milyen típusú az a Pokémon, amiből Charmeleon fejlődik ki?"
    one = run(graph_search(store, index, q, hops=1))
    two = run(graph_search(store, index, q, hops=2))
    assert "Charmeleon -EVOLVES_FROM-> Charmander" in _fact_texts(one)
    assert "Charmander -HAS_TYPE-> Fire" not in _fact_texts(one)  # még nem érte el
    assert "Charmander -HAS_TYPE-> Fire" in _fact_texts(two)


def test_graph_three_hop_final_form(stack):
    _, _, store, index = stack
    q = "Mi Charmander végső fejlődési alakja, és milyen típusú az?"
    two = run(graph_search(store, index, q, hops=2))
    three = run(graph_search(store, index, q, hops=3))
    assert "Charizard -EVOLVES_FROM-> Charmeleon" in _fact_texts(two)
    assert "Charizard -HAS_TYPE-> Flying" not in _fact_texts(two)
    assert "Charizard -HAS_TYPE-> Flying" in _fact_texts(three)


def test_graph_weakness_uses_type_chart(stack):
    _, _, store, index = stack
    res = run(
        graph_search(store, index, "Mely típusok ellen gyenge Charmander?", hops=2)
    )
    assert "Water -SUPER_EFFECTIVE_AGAINST-> Fire" in _fact_texts(res)


def test_graph_intersection_line(stack, dex):
    _, _, store, index = stack
    res = run(
        graph_search(
            store, index, "Mely Fire típusú Pokémonok tanulják az Ember mozgást?"
        )
    )
    expected = {
        p.name for p in dex.pokemon.values() if "Fire" in p.types and "Ember" in p.moves
    }
    assert expected, "a tesztadatban kell legyen találat"
    line = res.lines[0]
    assert all(name in line for name in expected)
    assert f"összesen: {len(expected)}" in line
    assert (
        set(res.ranked_pokemon[: len(expected)]) == expected
    )  # a metszet kapja a legtöbb pontot


def test_graph_without_anchor_is_empty(stack):
    _, _, store, index = stack
    assert run(graph_search(store, index, "Mi az élet értelme?")).empty


# ---------------------------------------------------------------- kérdéskészlet / pontozás


def test_questions_are_deterministic_and_cover_categories(dex):
    a = build_questions(dex, per_category=3, seed=1)
    b = build_questions(dex, per_category=3, seed=1)
    assert [(q.id, q.gold) for q in a] == [(q.id, q.gold) for q in b]
    assert {q.category for q in a} == set(CATEGORIES)
    assert all(q.gold for q in a)


def test_weak_to_gold_matches_type_chart(dex):
    charmander = dex.pokemon["Charmander"]
    gold = {a for a in dex.types if dex.effectiveness(a, charmander.types) >= 2}
    assert gold == {"Water", "Ground", "Rock"}


def test_graph_evidence_recall_is_complete_for_all_categories(stack, dex):
    _, _, store, index = stack
    for q in build_questions(dex, per_category=4):
        res = run(graph_search(store, index, q.text, hops=3))
        blob = "\n".join([f.text() for f in res.facts] + res.lines)
        assert evidence_recall(index, blob, q) == 1.0, (q.id, q.gold)


def test_scoring(dex):
    ix = EntityIndex(dex.names())
    qs = {q.category: q for q in build_questions(dex, per_category=2)}
    q = qs["intersect_ability"]
    answer = "Ezek: " + ", ".join(sorted(q.gold)) + "."
    assert predicted_names(ix, answer, q) == q.gold
    assert prf(q.gold, q.gold) == (1.0, 1.0, 1.0)
    assert prf(set(), q.gold)[2] == 0.0
    p, r, f1 = prf({"A", "B"}, {"B", "C"})
    assert (p, r) == (0.5, 0.5) and f1 == 0.5


# ---------------------------------------------------------------- pipeline


def test_ingest_is_idempotent(dex, tmp_path):
    store, embedder = InMemoryStore(), HashEmbedder()
    coll = get_collection(str(tmp_path / "c"))
    first = run(ingest_all(dex, store, coll, embedder))
    second = run(ingest_all(dex, store, coll, embedder))
    assert first["chunks"]["newly_embedded"] == first["chunks"]["total_chunks"] > 0
    assert second["chunks"]["newly_embedded"] == 0


@pytest.mark.parametrize("mode", MODES)
def test_ask_all_modes_return_evidence_and_references(stack, mode):
    rag, gemini, *_ = stack
    res = run(
        rag.ask("Milyen típusú az a Pokémon, amiből Charmeleon fejlődik ki?", mode)
    )
    assert res["mode"] == mode and not res["refused"]
    assert res["answer"] == "Fire [G1]"
    if mode == "naive":
        assert len(res["evidence"]["chunks"]) == 2
    if mode in ("graph", "hybrid"):
        assert "Charmander -HAS_TYPE-> Fire" in res["evidence"]["facts"]
        assert any(e["source"] == "Charmander" for e in res["edges"])
        assert "[G1]" in gemini.prompts[-1]
    if mode in ("vector", "hybrid"):
        assert "[C1]" in gemini.prompts[-1]


def test_hybrid_adds_graph_selected_chunks(stack):
    rag, *_ = stack
    res = run(
        rag.ask("Milyen típusú az a Pokémon, amiből Charmeleon fejlődik ki?", "hybrid")
    )
    ids = [c["id"] for c in res["evidence"]["chunks"]]
    assert "card::charmander" in ids


def test_graph_mode_refuses_without_evidence_and_skips_llm(stack):
    rag, gemini, *_ = stack
    before = len(gemini.prompts)
    res = run(rag.ask("Mi az élet értelme?", "graph"))
    assert res["refused"] and res["answer"] == NO_ANSWER
    assert len(gemini.prompts) == before


def test_unknown_mode_raises(stack):
    rag, *_ = stack
    with pytest.raises(ValueError):
        run(rag.ask("Charmander", "magic"))


def test_run_eval_and_summary(stack, dex):
    rag, *_ = stack
    questions = build_questions(dex, per_category=1)
    rows = run(run_eval(rag, questions, modes=("vector", "graph"), log=lambda *_: None))
    assert len(rows) == len(questions) * 2 and all(r["error"] is None for r in rows)
    summary = summarize(rows)
    assert summary["graph"]["ÖSSZES"]["evidence_recall"] == 1.0
    md = to_markdown(summary, ("vector", "graph"))
    assert "intersect_move" in md and "graph F1" in md


# ---------------------------------------------------------------- API


def test_router_endpoints(stack, monkeypatch, tmp_path):
    rag, *_ = stack
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.chdir(tmp_path)  # az api.py importkor ./chroma_db-t hoz létre
    from src.backend import api
    from src.backend.pokegraph import router as router_module

    monkeypatch.setattr(router_module, "DEFAULT_DATA_DIR", FIXTURES)
    router_module._load_dex.cache_clear()

    with TestClient(api.app) as client:
        api.app.state.pokegraph = (
            rag  # memóriabeli tároló + hamis LLM a Neo4j/Gemini helyett
        )
        stats = client.get("/pokegraph/stats").json()
        assert stats["ready"] and stats["graph"]["backend"] == "memory"

        body = {
            "question": "Milyen típusú az a Pokémon, amiből Charmeleon fejlődik ki?"
        }
        ok = client.post("/pokegraph/ask", json={**body, "mode": "hybrid"})
        assert ok.status_code == 200 and ok.json()["answer"] == "Fire [G1]"

        cmp = client.post("/pokegraph/compare", json=body).json()
        assert [r["mode"] for r in cmp["results"]] == list(MODES)

        assert (
            client.post("/pokegraph/ask", json={**body, "mode": "nope"}).status_code
            == 422
        )
        assert client.post("/pokegraph/ask", json={"question": "x"}).status_code == 422

        again = client.post("/pokegraph/ingest", json={"max_species": 386}).json()
        assert again["status"] == "ok" and again["chunks"]["newly_embedded"] == 0
        assert client.get("/openapi.json").json()["paths"]["/pokegraph/ask"]
