import hashlib
import math
import re

DIMENSIONS = 256


class HashEmbedder:
    def __init__(self, dimensions=DIMENSIONS):
        self.dimensions = dimensions

    def embed_documents(self, texts):
        return [self.embed_one(text) for text in texts]

    def embed_query(self, text):
        return self.embed_one(text)

    def embed_one(self, text):
        vector = [0.0] * self.dimensions
        words = re.findall(r"[a-z0-9]+", text.lower())
        for word in words:
            digest = hashlib.md5(word.encode("utf-8")).hexdigest()
            position = int(digest, 16) % self.dimensions
            vector[position] += 1.0
        length = math.sqrt(sum(x * x for x in vector))
        if length == 0:
            return vector
        return [x / length for x in vector]