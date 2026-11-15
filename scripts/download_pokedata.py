"""Letölti a PokéGraphRAG-hoz szükséges PokéAPI CSV-ket (egyszer, ~20 MB).

A fájlokat a PokéAPI GitHub-repójából szedi (statikus adat), nem az élő API-t hívogatja, így a
PokéAPI fair use szabályzatát tartja be. Futtatás a repó gyökeréből:

    python scripts/download_pokedata.py
"""

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.backend.pokegraph.data import DEFAULT_DATA_DIR, REQUIRED_CSVS  # noqa: E402

BASE = "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv"


def main() -> None:
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_CSVS:
        target = DEFAULT_DATA_DIR / f"{name}.csv"
        if target.exists() and target.stat().st_size > 0:
            print(f"megvan: {target}")
            continue
        print(f"letöltés: {name}.csv ...", end=" ", flush=True)
        urllib.request.urlretrieve(f"{BASE}/{name}.csv", target)
        print(f"{target.stat().st_size // 1024} KB")
    print(f"Kész: {DEFAULT_DATA_DIR}")


if __name__ == "__main__":
    main()
