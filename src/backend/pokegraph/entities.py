import re
import unicodedata

from .models import ABILITY, MOVE, POKEMON, TYPE

PRIORITY = [TYPE, POKEMON, ABILITY, MOVE]

HU_TYPE_STEMS = {
    "tuz": "Fire",
    "viz": "Water",
    "elektr": "Electric",
    "villam": "Electric",
    "fuv": "Grass",
    "jeg": "Ice",
    "kuzd": "Fighting",
    "harcos": "Fighting",
    "mereg": "Poison",
    "merg": "Poison",
    "talaj": "Ground",
    "fold": "Ground",
    "repul": "Flying",
    "pszi": "Psychic",
    "bogar": "Bug",
    "szikla": "Rock",
    "koves": "Rock",
    "szellem": "Ghost",
    "sarkany": "Dragon",
    "sotet": "Dark",
    "acel": "Steel",
    "tunder": "Fairy",
}

HU_TYPE_WORDS = {"fu": "Grass", "ko": "Rock"}


def strip_accents(text):
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(char for char in text if not unicodedata.combining(char))


def hungarian_type(word):
    if word in HU_TYPE_WORDS:
        return HU_TYPE_WORDS[word]
    for stem in HU_TYPE_STEMS:
        if word.startswith(stem):
            return HU_TYPE_STEMS[stem]
    return None


class EntityIndex:
    def __init__(self, entities):
        self.by_name = {}
        for kind in PRIORITY:
            for entity in entities:
                key = strip_accents(entity.name)
                if entity.kind == kind and key not in self.by_name:
                    self.by_name[key] = entity
        self.names = sorted(self.by_name, key=len, reverse=True)

    def link(self, question):
        text = strip_accents(question)
        found = []
        for name in self.names:
            ending = "[a-z]{0,4}" if len(name) >= 5 else ""
            pattern = r"(?<![a-z0-9])" + re.escape(name) + ending + r"(?![a-z0-9])"
            match = re.search(pattern, text)
            if match:
                found.append((match.start(), self.by_name[name]))
                hidden = " " * (match.end() - match.start())
                text = text[: match.start()] + hidden + text[match.end() :]

        already = [entity for start, entity in found]
        for word_match in re.finditer(r"[a-z0-9]+", text):
            type_name = hungarian_type(word_match.group())
            entity = self.by_name.get(type_name.lower()) if type_name else None
            if entity and entity not in already:
                found.append((word_match.start(), entity))
                already.append(entity)

        found.sort()
        return [entity for start, entity in found]