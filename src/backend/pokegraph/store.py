from .models import (
    ABILITY,
    CAN_LEARN,
    EVOLVES_FROM,
    HAS_ABILITY,
    HAS_TYPE,
    MOVE,
    NO_EFFECT,
    NOT_VERY_EFFECTIVE,
    POKEMON,
    SUPER_EFFECTIVE,
    TYPE,
    Entity,
    Fact,
)


def dex_facts(pokemon_list, chart):
    facts = []

    for pokemon in pokemon_list:
        me = Entity(POKEMON, pokemon.name)
        for type_name in pokemon.types:
            facts.append(Fact(me, HAS_TYPE, Entity(TYPE, type_name)))
        for ability in pokemon.abilities:
            facts.append(Fact(me, HAS_ABILITY, Entity(ABILITY, ability)))
        for move in pokemon.moves:
            facts.append(Fact(me, CAN_LEARN, Entity(MOVE, move)))
        if pokemon.evolves_from:
            parent = Entity(POKEMON, pokemon.evolves_from)
            facts.append(Fact(me, EVOLVES_FROM, parent))

    for (attacker, defender), percent in chart.items():
        if percent == 200:
            rel = SUPER_EFFECTIVE
        elif percent == 50:
            rel = NOT_VERY_EFFECTIVE
        elif percent == 0:
            rel = NO_EFFECT
        else:
            continue
        facts.append(Fact(Entity(TYPE, attacker), rel, Entity(TYPE, defender)))

    return facts
    

class InMemoryStore:
    def __init__(self):
        self.by_entity = {}

    def add_facts(self, facts):
        for fact in facts:
            for entity in (fact.subject, fact.object):
                if entity not in self.by_entity:
                    self.by_entity[entity] = []
                if fact not in self.by_entity[entity]:
                    self.by_entity[entity].append(fact)

    def facts_about(self, entity):
        return self.by_entity.get(entity, [])