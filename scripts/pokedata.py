import urllib.request
from pathlib import Path

POKEAPI_COMMIT = "89aa167e486774d10d1502ee60bce41dc35f04b2"
BASE_URL = f"https://raw.githubusercontent.com/PokeAPI/pokeapi/{POKEAPI_COMMIT}/data/v2/csv"

TARGET_DIR = Path("data/pokeapi")

FILES = [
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
    
def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = TARGET_DIR / (name + ".csv")
        if target.exists():
            print("megvan már:", name)
            continue
        print("letöltés:", name)
        urllib.request.urlretrieve(BASE_URL + "/" + name + ".csv", target)
    print("Kész.")


if __name__ == "__main__":
    main()