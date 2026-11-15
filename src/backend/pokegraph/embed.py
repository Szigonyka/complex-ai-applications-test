from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Protocol

from tenacity import retry, stop_after_attempt, wait_exponential


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class GeminiEmbedder:
    """Gemini embedding (a meglévő ``client.aio`` kliensen keresztül, kötegelve)."""

    def __init__(
        self,
        client,
        model: str = "gemini-embedding-001",
        batch_size: int = 50,
        pause: float = 0.5,
    ):
        self.client, self.model = client, model
        self.batch_size, self.pause = batch_size, pause

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        reraise=True,
    )
    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        response = await self.client.models.embed_content(
            model=self.model, contents=batch
        )
        return [list(e.values) for e in response.embeddings]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(await self._embed_batch(texts[i : i + self.batch_size]))
            if self.pause and i + self.batch_size < len(texts):
                await asyncio.sleep(self.pause)
        return out


class HashEmbedder:
    """Determinisztikus, hálózat nélküli bag-of-words embedder (tesztekhez, offline fejlesztéshez)."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]
