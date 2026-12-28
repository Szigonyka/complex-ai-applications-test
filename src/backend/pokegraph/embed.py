import hashlib
import math
import os
import re
import time

import httpx

DIMENSIONS = 256
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"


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


class GeminiEmbedder:
    def __init__(self, model="gemini-embedding-001", dimensions=768):
        self.model = model
        self.dimensions = dimensions
        self.key = os.getenv("GEMINI_API_KEY")

    def embed_documents(self, texts):
        return self.embed_many(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text):
        return self.embed_many([text], "RETRIEVAL_QUERY")[0]

    def embed_many(self, texts, task_type):
        requests = []
        for text in texts:
            requests.append({
                "model": f"models/{self.model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
                "outputDimensionality": self.dimensions,
            })
        url = f"{GEMINI_URL}/{self.model}:batchEmbedContents"
        for attempt in range(5):
            response = httpx.post(
                url,
                headers={"x-goog-api-key": self.key},
                json={"requests": requests},
                timeout=60,
            )
            if response.status_code == 429:
                time.sleep(20)
                continue
            response.raise_for_status()
            return [item["values"] for item in response.json()["embeddings"]]
        response.raise_for_status()

class LocalEmbedder:
    def __init__(self, model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        from fastembed import TextEmbedding

        cache = os.path.expanduser("~/.cache/fastembed")
        self.model = TextEmbedding(model, cache_dir=cache)

    def embed_documents(self, texts):
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]