from dataclasses import dataclass

POKEMON = "pokemon"
TYPE = "type"
MOVE = "move"
ABILITY = "ability"

HAS_TYPE = "HAS_TYPE"
HAS_ABILITY = "HAS_ABILITY"
CAN_LEARN = "CAN_LEARN"
EVOLVES_FROM = "EVOLVES_FROM"

SUPER_EFFECTIVE = "SUPER_EFFECTIVE_AGAINST"
NOT_VERY_EFFECTIVE = "NOT_VERY_EFFECTIVE_AGAINST"
NO_EFFECT = "NO_EFFECT_AGAINST"

@dataclass(frozen=True)
class Entity:
    kind: str
    name: str

@dataclass(frozen=True)
class Fact:
    subject: Entity
    rel: str
    object: Entity

    def text(self) -> str:
        return f"{self.subject.name} -{self.rel}-> {self.object.name}"

