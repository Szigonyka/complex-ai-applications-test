import csv
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path("data/pokeapi")

MAX_SPECIES_ID = 386

LEVEL_UP_METHOD = "1"

MAX_VERSION_GROUP = 7

MAX_TYPE_ID = 18
ENGLISH = "9"

SPECIAL_NAMES = {
    "nidoran-f": "Nidoran♀",
    "nidoran-m": "Nidoran♂",
    "farfetchd": "Farfetch'd",
    "mr-mime": "Mr. Mime",
    "ho-oh": "Ho-Oh",
}

@dataclass
class Pokemon:
    id: int
    name: str
    types: list
    abilities: list
    moves: list
    lore: list
    evolves_from: str = ""

def read_csv(name):
    path = DATA_DIR / (name + ".csv")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pretty_name(identifier):
    if identifier in SPECIAL_NAMES:
        return SPECIAL_NAMES[identifier]
    words = identifier.split("-")
    return " ".join(word.capitalize() for word in words)

def clean_text(text):
    text = text.replace("\u00ad\n", "").replace("\u00ad", "")
    return " ".join(text.split())

def load_pokemon():

    type_names = {}
    for row in read_csv("types"):
        type_names[row["id"]] = pretty_name(row["identifier"])

    ability_names = {}
    for row in read_csv("abilities"):
        ability_names[row["id"]] = pretty_name(row["identifier"])
    move_names = {}
    for row in read_csv("moves"):
        move_names[row["id"]] = pretty_name(row["identifier"])

    types_of = {}
    for row in read_csv("pokemon_types"):
        pokemon_id = row["pokemon_id"]
        if pokemon_id not in types_of:
            types_of[pokemon_id] = []
        types_of[pokemon_id].append(type_names[row["type_id"]])

    abilities_of = {}
    for row in read_csv("pokemon_abilities"):
        pokemon_id = row["pokemon_id"]
        if pokemon_id not in abilities_of:
            abilities_of[pokemon_id] = []
        ability = ability_names[row["ability_id"]]
        if ability not in abilities_of[pokemon_id]:
            abilities_of[pokemon_id].append(ability)

    moves_of = {}
    for row in read_csv("pokemon_moves"):
        if row["pokemon_move_method_id"] != LEVEL_UP_METHOD:
            continue
        if int(row["version_group_id"]) > MAX_VERSION_GROUP:
            continue
        pokemon_id = row["pokemon_id"]
        if int(pokemon_id) > MAX_SPECIES_ID:
            continue
        if pokemon_id not in moves_of:
            moves_of[pokemon_id] = []
        move = move_names[row["move_id"]]
        if move not in moves_of[pokemon_id]:
            moves_of[pokemon_id].append(move)

    lore_of = {}
    for row in read_csv("pokemon_species_flavor_text"):
        if row["language_id"] != ENGLISH:
            continue
        species_id = row["species_id"]
        if int(species_id) > MAX_SPECIES_ID:
            continue
        text = clean_text(row["flavor_text"])
        if species_id not in lore_of:
            lore_of[species_id] = []
        if text and text not in lore_of[species_id]:
            lore_of[species_id].append(text)

    species_rows = read_csv("pokemon_species")
    name_of = {}
    for row in species_rows:
        if int(row["id"]) <= MAX_SPECIES_ID:
            name_of[row["id"]] = pretty_name(row["identifier"])

    pokemon_list = []
    for row in species_rows:
        species_id = int(row["id"])
        if species_id > MAX_SPECIES_ID:
            break
        name = name_of[row["id"]]
        parent_name = name_of.get(row["evolves_from_species_id"], "")
        pokemon_list.append(
            Pokemon(
                id=species_id,
                name=name,
                types=types_of[row["id"]],
                abilities=abilities_of.get(row["id"], []),
                moves=sorted(moves_of.get(row["id"], [])),
                lore=lore_of.get(row["id"], []),
                evolves_from=parent_name,
            )
        )
    return pokemon_list


def load_type_chart():
    type_names = {}
    for row in read_csv("types"):
        if int(row["id"]) <= MAX_TYPE_ID:
            type_names[row["id"]] = pretty_name(row["identifier"])

    chart = {}
    for row in read_csv("type_efficacy"):
        attacker = type_names.get(row["damage_type_id"])
        defender = type_names.get(row["target_type_id"])
        if attacker and defender:
            chart[(attacker, defender)] = int(row["damage_factor"])
    return chart