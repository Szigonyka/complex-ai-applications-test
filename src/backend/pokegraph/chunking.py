import re
from dataclasses import dataclass


@dataclass
class Chunk:
    id: str
    text: str
    pokemon: str
    kind: str


def slugify(name):
    name = name.replace("♀", " f").replace("♂", " m")
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def pokedex_card(pokemon):
    types = "/".join(pokemon.types)
    parts = [f"{pokemon.name} (Pokédex #{pokemon.id}) is a {types}-type Pokémon."]
    if pokemon.abilities:
        parts.append("Abilities: " + ", ".join(pokemon.abilities) + ".")
    if pokemon.evolves_from:
        parts.append(f"It evolves from {pokemon.evolves_from}.")
    else:
        parts.append("It is not an evolved form of any other Pokémon.")
    return " ".join(parts)


def moves_text(pokemon):
    start = f"{pokemon.name} learns these moves by level-up (generations 1-3): "
    return start + ", ".join(pokemon.moves) + "."


def split_sentences(text):
    return re.split(r"(?<=[.!?])\s+", text)


def window_chunks(sentences, max_chars=600):
    windows = []
    current = []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence])) > max_chars:
            windows.append(" ".join(current))
            current = [current[-1]]
        current.append(sentence)
    if current:
        windows.append(" ".join(current))
    return windows


def chunk_pokemon(pokemon):
    slug = slugify(pokemon.name)
    chunks = [
        Chunk(
            id=f"card::{slug}",
            text=pokedex_card(pokemon),
            pokemon=pokemon.name,
            kind="card",
        )
    ]

    if pokemon.moves:
        chunks.append(
            Chunk(
                id=f"moves::{slug}",
                text=moves_text(pokemon),
                pokemon=pokemon.name,
                kind="moves",
            )
        )

    sentences = []
    for text in pokemon.lore:
        for sentence in split_sentences(text):
            if sentence not in sentences:
                sentences.append(sentence)

    windows = window_chunks(sentences)[:3]
    for number, text in enumerate(windows, start=1):
        chunks.append(
            Chunk(
                id=f"lore::{slug}::{number}",
                text=text,
                pokemon=pokemon.name,
                kind="lore",
            )
        )
    return chunks


def chunk_pokedex(pokemon_list):
    chunks = []
    for pokemon in pokemon_list:
        chunks.extend(chunk_pokemon(pokemon))
    return chunks