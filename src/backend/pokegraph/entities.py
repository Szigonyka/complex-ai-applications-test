"""Entitás-összekötés: a kérdésben szereplő Pokémon / típus / mozgás / képesség felismerése.

Determinisztikus (nincs LLM-hívás), így gyors, tesztelhető és a kiértékelés is használja a
válaszokban szereplő nevek kinyerésére. Magyar típusneveket is ismer (pl. "tűz", "víz").
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import norm
from .models import ABILITY, MOVE, POKEMON, TYPE, Entity

HU_TYPES = {
    "tuz": "Fire",
    "viz": "Water",
    "fu": "Grass",
    "elektromos": "Electric",
    "jeg": "Ice",
    "kuzdo": "Fighting",
    "mereg": "Poison",
    "fold": "Ground",
    "repulo": "Flying",
    "pszichikai": "Psychic",
    "bogar": "Bug",
    "ko": "Rock",
    "szellem": "Ghost",
    "sarkany": "Dragon",
    "sotet": "Dark",
    "acel": "Steel",
    "tunder": "Fairy",
}

# Gyakori angol szavak, amik mozgás/képesség neveként is léteznek: ezeket csak nagy kezdőbetűvel
# ismerjük fel, hogy a mondatok szavai ne adjanak téves találatot.
COMMON_WORDS = {
    "fly",
    "rest",
    "swift",
    "charm",
    "growth",
    "wish",
    "rage",
    "pound",
    "slam",
    "strength",
    "bind",
    "wrap",
    "stomp",
    "splash",
    "flash",
    "cut",
    "guard",
    "pressure",
    "static",
    "guts",
    "run away",
    "pickup",
    "swarm",
    "overgrow",
    "torrent",
    "blaze",
    "thick fat",
    "levitate",
    "synchronize",
    "insomnia",
    "trace",
    "stench",
    "sturdy",
    "illuminate",
    "minus",
    "plus",
    "immunity",
    "shield dust",
    "own tempo",
    "oblivious",
    "cloud nine",
    "forecast",
    "soundproof",
}

_MAX_NGRAM = 4
_HU_SUFFIXES = ("tipus", "zel", "vel", "ellen")  # tűz-típusú, vízzel, fűvel, tűz ellen


@dataclass(frozen=True)
class _Token:
    norm: str
    capitalized: bool


def _tokens(text: str) -> list[_Token]:
    out = []
    for raw in text.replace("♀", " ♀ ").replace("♂", " ♂ ").split():
        n = norm(raw)
        if not n:
            continue
        for part in n.split(" "):
            out.append(_Token(part, raw[:1].isupper()))
    return out


class EntityIndex:
    def __init__(self, names: dict[str, list[str]]):
        self._by_norm: dict[str, list[Entity]] = {}
        # prioritás: Pokémon > típus > mozgás > képesség
        for kind in (POKEMON, TYPE, MOVE, ABILITY):
            for name in names.get(kind, []):
                self._by_norm.setdefault(norm(name), []).append(Entity(kind, name))
        self._type_names = {n.lower() for n in names.get(TYPE, [])}
        self._type_by_name = {norm(n): Entity(TYPE, n) for n in names.get(TYPE, [])}

    @property
    def empty(self) -> bool:
        return not self._by_norm

    def _hu_type(self, tok: str) -> Entity | None:
        for alias, en in HU_TYPES.items():
            if (
                tok == alias
                or any(tok.startswith(alias + s) for s in _HU_SUFFIXES)
                or (len(alias) >= 4 and tok.startswith(alias))
            ):
                return self._type_by_name.get(norm(en))
        return None

    def link(self, text: str, kinds: tuple[str, ...] | None = None) -> list[Entity]:
        """Az összes felismert entitás, a szövegbeli sorrendben, ismétlődés nélkül."""
        toks = _tokens(text)
        found: list[Entity] = []
        i = 0
        while i < len(toks):
            matched = False
            for n in range(min(_MAX_NGRAM, len(toks) - i), 0, -1):
                phrase = " ".join(t.norm for t in toks[i : i + n])
                candidates = self._by_norm.get(phrase)
                entity = self._pick(candidates, toks, i, n) if candidates else None
                if entity is not None:
                    found.append(entity)
                    i += n
                    matched = True
                    break
            if not matched:
                hu = self._hu_type(toks[i].norm)
                if hu is not None:
                    found.append(hu)
                i += 1
        unique = list(dict.fromkeys(found))
        return [e for e in unique if kinds is None or e.kind in kinds]

    def _pick(
        self, candidates: list[Entity], toks: list[_Token], i: int, n: int
    ) -> Entity | None:
        entity = candidates[0]
        phrase = " ".join(t.norm for t in toks[i : i + n])
        if entity.kind == TYPE:
            # az angol típusnevek közszavak (water, normal...): nagy kezdőbetű vagy "type" kell
            nxt = toks[i + n].norm if i + n < len(toks) else ""
            if not (
                toks[i].capitalized
                or nxt in ("type", "types")
                or nxt.startswith("tipus")
            ):
                return None
        elif entity.kind in (MOVE, ABILITY) and phrase in COMMON_WORDS:
            if not toks[i].capitalized:
                return None
        return entity
