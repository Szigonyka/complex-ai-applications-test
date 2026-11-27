from src.backend.pokegraph.chunking import chunk_pokedex, slugify, window_chunks
from src.backend.pokegraph.data import load_pokemon
from src.backend.pokegraph.embed import HashEmbedder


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