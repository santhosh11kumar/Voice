"""Text embedding helper using Google Gemini embeddings (768-dim)."""

from __future__ import annotations

import math
import os

from google import genai
from google.genai import types

DEFAULT_EMBEDDING_MODEL = os.environ.get(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
)
EMBEDDING_DIM = 768


class EmbeddingProvider:
    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL):
        self.model = model
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client | None:
        if self._client is not None:
            return self._client
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return None
        self._client = genai.Client(api_key=api_key)
        return self._client

    async def embed(self, text: str) -> list[float] | None:
        text = text.strip()
        if not text:
            return None
        client = self._get_client()
        if client is None:
            return None
        try:
            resp = await client.aio.models.embed_content(
                model=self.model,
                contents=text,
                config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
            )
            if resp.embeddings and resp.embeddings[0].values:
                return list(resp.embeddings[0].values)
        except Exception as e:
            print(f"[embeddings] failed to embed text: {e}")
        return None


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
