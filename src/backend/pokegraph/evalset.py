"""Kérdéskészlet és gold válaszok.

A helyes válaszok közvetlenül a forrás-CSV-ből (a ``Pokedex`` objektumból) számolódnak, a gráf- és
retrieval-kódtól függetlenül, így objektív, kézi címkézés nélküli mérce. A kérdések kategóriái
a szükséges "ugrások" szerint nőnek: 1 ugrás (típus), 2 ugrás (előfejlődés típusa, gyengeségek),
3 ugrás (végső alak és típusa) és halmaz-metszet (két feltételnek megfelelő Pokémonok).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .data import Pokedex
from .entities import EntityIndex
from .models import POKEMON, TYPE

CATEGORIES = (
    "type1",
    "pre_type",
    "weak_to",
    "final_form",
    "intersect_move",
    "intersect_ability",
)


@dataclass
class Question:
    id: str
    category: str
    text: str
    gold: set[str]
    universe: tuple[str, ...]
    ignore: set[str] = field(
        default_factory=set
    )  # nem büntetett említések (pl. a Pokémon saját típusa)


def _final_form(dex: Pokedex, name: str) -> str | None:
    """A végső alak, ha a fejlődési vonal lineáris (nincs elágazás), különben None."""
    current, steps = name, 0
    while True:
        evos = dex.evolutions_of(current)
        if not evos:
            return current if steps else None
        if len(evos) > 1:
            return None
        current, steps = evos[0], steps + 1


def _members(dex: Pokedex, attr: str, value: str, type_: str) -> set[str]:
    return {
        p.name
        for p in dex.pokemon.values()
        if type_ in p.types and value in getattr(p, attr)
    }


def build_questions(
    dex: Pokedex, per_category: int = 6, seed: int = 7
) -> list[Question]:
    rng = random.Random(seed)
    pokes = sorted(dex.pokemon.values(), key=lambda p: p.id)
    out: list[Question] = []

    def pick(items, n):
        items = list(items)
        rng.shuffle(items)
        return items[:n]

    for p in pick(pokes, per_category):
        out.append(
            Question(
                f"type1-{p.id}",
                "type1",
                f"Milyen típusú Pokémon {p.name}?",
                set(p.types),
                (TYPE,),
            )
        )

    evolved = [p for p in pokes if p.evolves_from]
    for p in pick(evolved, per_category):
        parent = dex.pokemon[p.evolves_from]
        out.append(
            Question(
                f"pre_type-{p.id}",
                "pre_type",
                f"Milyen típusú az a Pokémon, amiből {p.name} fejlődik ki?",
                set(parent.types),
                (TYPE,),
                ignore=set(p.types) - set(parent.types),
            )
        )

    single = [p for p in pokes if len(p.types) == 1]
    for p in pick(single, per_category):
        gold = {a for a in dex.types if dex.effectiveness(a, p.types) >= 2}
        out.append(
            Question(
                f"weak_to-{p.id}",
                "weak_to",
                f"Mely típusú támadások hatásosak (legalább kétszeres sebzés) "
                f"{p.name} ellen?",
                gold,
                (TYPE,),
                ignore=set(p.types) - gold,
            )
        )

    firsts = [p for p in pokes if not p.evolves_from and _final_form(dex, p.name)]
    for p in pick(firsts, per_category):
        final = dex.pokemon[_final_form(dex, p.name)]
        out.append(
            Question(
                f"final_form-{p.id}",
                "final_form",
                f"Mi {p.name} végső fejlődési alakja, és milyen típusú az?",
                {final.name, *final.types},
                (POKEMON, TYPE),
                ignore=set(p.types) - set(final.types),
            )
        )

    pairs = []
    for t in dex.types:
        for m in dex.names()["move"]:
            gold = _members(dex, "moves", m, t)
            if 2 <= len(gold) <= 15:
                pairs.append((t, m, gold))
    for t, m, gold in pick(pairs, per_category):
        out.append(
            Question(
                f"intersect_move-{t}-{m}",
                "intersect_move",
                f"Mely {t} típusú Pokémonok tanulják meg a(z) {m} mozgást "
                f"szintlépéssel az 1-3. generációban?",
                gold,
                (POKEMON,),
            )
        )

    pairs = []
    for t in dex.types:
        for a in dex.names()["ability"]:
            gold = _members(dex, "abilities", a, t)
            if 2 <= len(gold) <= 15:
                pairs.append((t, a, gold))
    for t, a, gold in pick(pairs, per_category):
        out.append(
            Question(
                f"intersect_ability-{t}-{a}",
                "intersect_ability",
                f"Mely {t} típusú Pokémonok rendelkezhetnek a(z) {a} képességgel?",
                gold,
                (POKEMON,),
            )
        )
    return out


# ------------------------------------------------------------------ pontozás


def prf(predicted: set[str], gold: set[str]) -> tuple[float, float, float]:
    if not predicted and not gold:
        return 1.0, 1.0, 1.0
    tp = len(predicted & gold)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def predicted_names(index: EntityIndex, answer: str, q: Question) -> set[str]:
    """A válaszban említett entitások a kérdés univerzumából - a kérdésben szereplők nélkül."""
    mentioned = {e.name for e in index.link(answer, kinds=q.universe)}
    in_question = {e.name for e in index.link(q.text, kinds=q.universe)}
    return mentioned - (in_question - q.gold) - (q.ignore - q.gold)


def evidence_recall(index: EntityIndex, evidence_blob: str, q: Question) -> float:
    if not q.gold:
        return 1.0
    seen = {e.name for e in index.link(evidence_blob, kinds=q.universe)}
    return len(seen & q.gold) / len(q.gold)
