"""Chunkolás: minden Pokémonból három fajta vektoros szövegrészlet készül.

- ``card``  : strukturált "Pokédex-kártya" (típus, képességek, fejlődés) - ugyanazok a tények,
              amik a gráfban is vannak, így a vektoros ág tisztességes baseline.
- ``moves`` : a szintlépéssel tanult mozgások listája.
- ``lore``  : a Pokédex-leírások mondathatáron vágott, átfedő ablakai.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .data import Pokedex, Pokemon, slugify

MAX_LORE_CHUNKS = 3
LORE_MAX_CHARS = 600


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    pokemon: str
    kind: str  # card | moves | lore

    @property
    def metadata(self) -> dict:
        return {"pokemon": self.pokemon, "kind": self.kind}


def card_id(pokemon_name: str) -> str:
    return f"card::{slugify(pokemon_name)}"


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def window_chunks(
    sentences: list[str], max_chars: int = LORE_MAX_CHARS, overlap: int = 1
) -> list[str]:
    """Mondathatáron vágott ablakok, ``overlap`` mondat átfedéssel."""
    chunks: list[str] = []
    current: list[str] = []
    fresh = 0  # a legutóbbi vágás óta hozzáadott (nem átfedő) mondatok száma
    for sentence in sentences:
        if current and len(" ".join(current + [sentence])) > max_chars:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            fresh = 0
        current.append(sentence)
        fresh += 1
    if current and fresh:
        chunks.append(" ".join(current))
    return chunks


def pokedex_card(p: Pokemon) -> str:
    kind = "/".join(p.types) if p.types else "unknown"
    parts = [
        f"{p.name} (Pokédex #{p.id}, generation {p.generation}) is a {kind}-type Pokémon."
    ]
    if p.abilities:
        parts.append(f"Abilities: {', '.join(p.abilities)}.")
    if p.evolves_from:
        parts.append(f"It evolves from {p.evolves_from}.")
    else:
        parts.append("It is not an evolved form of any other Pokémon.")
    return " ".join(parts)


def chunk_pokemon(p: Pokemon) -> list[Chunk]:
    slug = slugify(p.name)
    chunks = [Chunk(f"card::{slug}", pokedex_card(p), p.name, "card")]
    if p.moves:
        chunks.append(
            Chunk(
                f"moves::{slug}",
                f"{p.name} learns these moves by level-up (generations 1-3): "
                f"{', '.join(p.moves)}.",
                p.name,
                "moves",
            )
        )
    sentences: list[str] = []
    for text in p.flavor_texts:
        for s in split_sentences(text):
            if s not in sentences:
                sentences.append(s)
    for i, body in enumerate(window_chunks(sentences)[:MAX_LORE_CHUNKS]):
        chunks.append(
            Chunk(
                f"lore::{slug}::{i}", f"{p.name} - Pokédex lore: {body}", p.name, "lore"
            )
        )
    return chunks


def chunk_pokedex(dex: Pokedex) -> list[Chunk]:
    return [c for p in dex.pokemon.values() for c in chunk_pokemon(p)]
