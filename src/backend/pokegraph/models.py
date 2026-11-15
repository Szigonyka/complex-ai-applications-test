from __future__ import annotations

from dataclasses import dataclass

POKEMON = "pokemon"
TYPE = "type"
MOVE = "move"
ABILITY = "ability"
KINDS = (POKEMON, TYPE, MOVE, ABILITY)

# Gráfkapcsolatok (fix lista: a Cypher-sablonok is ezekre épülnek, nincs f-string injekció)
HAS_TYPE = "HAS_TYPE"
HAS_ABILITY = "HAS_ABILITY"
CAN_LEARN = "CAN_LEARN"
EVOLVES_FROM = "EVOLVES_FROM"
SUPER_EFFECTIVE = "SUPER_EFFECTIVE_AGAINST"
NOT_VERY_EFFECTIVE = "NOT_VERY_EFFECTIVE_AGAINST"
NO_EFFECT = "NO_EFFECT_AGAINST"
CHART_RELS = (SUPER_EFFECTIVE, NOT_VERY_EFFECTIVE, NO_EFFECT)
STRUCTURAL_RELS = (EVOLVES_FROM, HAS_TYPE) + CHART_RELS


@dataclass(frozen=True)
class Entity:
    kind: str
    name: str

    def __str__(self) -> str:
        return f"{self.name} ({self.kind})"


@dataclass(frozen=True)
class Fact:
    subject: Entity
    rel: str
    object: Entity

    def text(self) -> str:
        return f"{self.subject.name} -{self.rel}-> {self.object.name}"

    def other(self, entity: Entity) -> Entity:
        return self.object if self.subject == entity else self.subject
