"""PokéAPI CSV-k betöltése strukturált Pokédex-szé.

A CSV-ket a ``scripts/download_pokedata.py`` tölti le egyszer a PokéAPI GitHub-repójából
(statikus fájlok, így nem terheljük az élő API-t - lásd a PokéAPI fair use szabályzatát).
Hatókör: 1-3. generáció (386 Pokémon), szintlépéssel tanult mozgások a 3. generációig.
"""

from __future__ import annotations

import csv
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .models import (
    ABILITY,
    MOVE,
    NO_EFFECT,
    NOT_VERY_EFFECTIVE,
    POKEMON,
    SUPER_EFFECTIVE,
    TYPE,
)

DEFAULT_DATA_DIR = Path(os.environ.get("POKEGRAPH_DATA_DIR", "data/pokeapi"))
MAX_SPECIES_ID = 386  # 1-3. generáció
MAX_MOVE_VERSION_GROUP = 7  # a 3. generációs játékokig (Ruby/Sapphire, Emerald, FRLG)
LEVEL_UP_METHOD = "1"
ENGLISH = "9"
STANDARD_TYPE_MAX_ID = 18  # normal ... fairy (a 10001+ azonosítók speciálisak)

REQUIRED_CSVS = [
    "pokemon_species",
    "pokemon",
    "pokemon_types",
    "types",
    "type_efficacy",
    "pokemon_abilities",
    "abilities",
    "pokemon_moves",
    "moves",
    "pokemon_species_flavor_text",
]

_SPECIAL_NAMES = {
    "nidoran-f": "Nidoran♀",
    "nidoran-m": "Nidoran♂",
    "farfetchd": "Farfetch'd",
    "mr-mime": "Mr. Mime",
    "ho-oh": "Ho-Oh",
}


def norm(text: str) -> str:
    """Kis/nagybetű-, ékezet- és írásjel-független összehasonlító forma."""
    text = (
        text.replace("♀", " f ").replace("♂", " m ").replace("'", "").replace("’", "")
    )
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def slugify(name: str) -> str:
    return norm(name).replace(" ", "-")


def pretty(identifier: str) -> str:
    if identifier in _SPECIAL_NAMES:
        return _SPECIAL_NAMES[identifier]
    return " ".join(w.capitalize() for w in identifier.split("-"))


def clean_flavor(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("­", "")).strip()


@dataclass
class Pokemon:
    id: int
    name: str
    generation: int
    types: list[str]
    abilities: list[str]
    moves: list[str]
    evolves_from: str | None
    flavor_texts: list[str] = field(default_factory=list)


@dataclass
class Pokedex:
    pokemon: dict[str, Pokemon]
    types: list[str]
    type_chart: list[tuple[str, str, str]]  # (támadó típus, kapcsolat, védekező típus)
    _factor: dict[tuple[str, str], int] = field(default_factory=dict, repr=False)

    def names(self) -> dict[str, list[str]]:
        moves = sorted({m for p in self.pokemon.values() for m in p.moves})
        abilities = sorted({a for p in self.pokemon.values() for a in p.abilities})
        return {
            POKEMON: sorted(self.pokemon),
            TYPE: sorted(self.types),
            MOVE: moves,
            ABILITY: abilities,
        }

    def evolutions_of(self, name: str) -> list[str]:
        return sorted(p.name for p in self.pokemon.values() if p.evolves_from == name)

    def effectiveness(self, attacker: str, defender_types: list[str]) -> float:
        value = 1.0
        for d in defender_types:
            value *= self._factor.get((attacker, d), 100) / 100
        return value


def _rows(data_dir: Path, name: str):
    path = data_dir / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Hiányzik: {path}. Futtasd: python scripts/download_pokedata.py"
        )
    with open(path, newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def load_pokedex(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    max_species: int = MAX_SPECIES_ID,
    max_version_group: int = MAX_MOVE_VERSION_GROUP,
) -> Pokedex:
    data_dir = Path(data_dir)

    type_by_id = {
        int(r["id"]): pretty(r["identifier"])
        for r in _rows(data_dir, "types")
        if int(r["id"]) <= STANDARD_TYPE_MAX_ID
    }
    ability_by_id = {
        int(r["id"]): pretty(r["identifier"]) for r in _rows(data_dir, "abilities")
    }
    move_by_id = {
        int(r["id"]): pretty(r["identifier"]) for r in _rows(data_dir, "moves")
    }

    species = {
        int(r["id"]): r
        for r in _rows(data_dir, "pokemon_species")
        if int(r["id"]) <= max_species
    }
    species_name = {}
    pokemon_to_species: dict[int, int] = {}
    for r in _rows(data_dir, "pokemon"):
        sid = int(r["species_id"])
        if r["is_default"] == "1" and sid in species:
            pokemon_to_species[int(r["id"])] = sid
            species_name[sid] = pretty(r["identifier"])

    types: dict[int, list[tuple[int, str]]] = {}
    for r in _rows(data_dir, "pokemon_types"):
        pid, tid = int(r["pokemon_id"]), int(r["type_id"])
        if pid in pokemon_to_species and tid in type_by_id:
            types.setdefault(pokemon_to_species[pid], []).append(
                (int(r["slot"]), type_by_id[tid])
            )

    abilities: dict[int, list[tuple[int, str]]] = {}
    for r in _rows(data_dir, "pokemon_abilities"):
        pid, aid = int(r["pokemon_id"]), int(r["ability_id"])
        if pid in pokemon_to_species and aid in ability_by_id:
            abilities.setdefault(pokemon_to_species[pid], []).append(
                (int(r["slot"]), ability_by_id[aid])
            )

    moves: dict[int, set[str]] = {}
    for r in _rows(data_dir, "pokemon_moves"):
        if r["pokemon_move_method_id"] != LEVEL_UP_METHOD:
            continue
        if int(r["version_group_id"]) > max_version_group:
            continue
        pid, mid = int(r["pokemon_id"]), int(r["move_id"])
        if pid in pokemon_to_species and mid in move_by_id:
            moves.setdefault(pokemon_to_species[pid], set()).add(move_by_id[mid])

    flavor: dict[int, list[str]] = {}
    for r in _rows(data_dir, "pokemon_species_flavor_text"):
        if r["language_id"] != ENGLISH:
            continue
        sid = int(r["species_id"])
        if sid in species:
            text = clean_flavor(r["flavor_text"])
            if text and text not in flavor.setdefault(sid, []):
                flavor[sid].append(text)

    pokemon: dict[str, Pokemon] = {}
    for sid, row in sorted(species.items()):
        if sid not in species_name:
            continue
        parent = row["evolves_from_species_id"]
        parent_name = species_name.get(int(parent)) if parent else None
        name = species_name[sid]
        pokemon[name] = Pokemon(
            id=sid,
            name=name,
            generation=int(row["generation_id"]),
            types=[t for _, t in sorted(types.get(sid, []))],
            abilities=list(dict.fromkeys(a for _, a in sorted(abilities.get(sid, [])))),
            moves=sorted(moves.get(sid, set())),
            evolves_from=parent_name,
            flavor_texts=flavor.get(sid, []),
        )

    rel_by_factor = {200: SUPER_EFFECTIVE, 50: NOT_VERY_EFFECTIVE, 0: NO_EFFECT}
    chart, factor = [], {}
    for r in _rows(data_dir, "type_efficacy"):
        a, d, f = (
            int(r["damage_type_id"]),
            int(r["target_type_id"]),
            int(r["damage_factor"]),
        )
        if a in type_by_id and d in type_by_id:
            factor[(type_by_id[a], type_by_id[d])] = f
            if f in rel_by_factor:
                chart.append((type_by_id[a], rel_by_factor[f], type_by_id[d]))

    return Pokedex(
        pokemon=pokemon,
        types=sorted(type_by_id.values()),
        type_chart=chart,
        _factor=factor,
    )
