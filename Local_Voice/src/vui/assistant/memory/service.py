"""Persistent Memory Service: semantic retrieval, deduplication, and extraction."""

from __future__ import annotations

import json

from vui.assistant.memory.embeddings import EmbeddingProvider
from vui.assistant.memory.store import AssistantStore
from vui.assistant.models import MemoryRecord
from vui.serving.stream.llm_backend import get_backend


class MemoryService:
    def __init__(
        self,
        store: AssistantStore,
        embeddings: EmbeddingProvider | None = None,
    ):
        self.store = store
        self.embeddings = embeddings or EmbeddingProvider()

    async def store_memory(
        self,
        fact: str,
        *,
        user_id: str | None = None,
        category: str = "fact",
        source: str = "conversation",
        confidence: float = 0.9,
        importance: int = 5,
    ) -> MemoryRecord:
        fact = fact.strip()
        embedding = await self.embeddings.embed(fact)

        # Duplicate detection: avoid storing near-identical facts
        existing = await self.store.search_memories(
            query_embedding=embedding,
            query_text=fact,
            user_id=user_id,
            limit=3,
            threshold=0.92,
        )
        for m in existing:
            if m.fact.lower() == fact.lower() or (m.similarity or 0.0) >= 0.94:
                return m

        record = MemoryRecord(
            user_id=user_id,
            category=category,
            fact=fact,
            source=source,
            confidence=confidence,
            importance=max(1, min(10, importance)),
        )
        return await self.store.add_memory(record, embedding=embedding)

    async def search_memories(
        self,
        query: str,
        *,
        user_id: str | None = None,
        limit: int = 5,
        threshold: float = 0.45,
    ) -> list[MemoryRecord]:
        embedding = await self.embeddings.embed(query)
        return await self.store.search_memories(
            query_embedding=embedding,
            query_text=query,
            user_id=user_id,
            limit=limit,
            threshold=threshold,
        )

    async def list_memories(
        self, user_id: str | None = None, limit: int = 50
    ) -> list[MemoryRecord]:
        return await self.store.list_memories(user_id=user_id, limit=limit)

    async def delete_memory(self, memory_id: str) -> bool:
        return await self.store.delete_memory(memory_id)

    async def extract_from_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        user_id: str | None = None,
    ) -> list[MemoryRecord]:
        """Use the active LLM backend to extract durable facts/preferences from a turn."""
        prompt = (
            "Evaluate the following conversation turn and extract only durable, "
            "useful facts or user preferences worth remembering long-term. "
            "Do NOT save trivial greetings or transient remarks. "
            'Return ONLY a JSON array of objects with keys: "category" '
            '(preference|fact|person|event), "fact" (string), "importance" (1-10). '
            "Return [] if nothing should be saved.\n\n"
            f"User: {user_text}\nAssistant: {assistant_text}"
        )
        try:
            backend = get_backend()
            res = await backend.complete(
                [{"role": "user", "content": prompt}],
                max_tokens=256,
                temperature=0.0,
            )
            raw = (res.get("content") or "").strip()
            if raw.startswith("```"):
                raw = raw.strip("`").lstrip("json").strip()
            items = json.loads(raw)
            if not isinstance(items, list):
                return []
        except Exception:
            return []

        saved: list[MemoryRecord] = []
        for item in items:
            if not isinstance(item, dict) or not item.get("fact"):
                continue
            mem = await self.store_memory(
                str(item["fact"]),
                user_id=user_id,
                category=str(item.get("category", "fact")),
                source="conversation",
                importance=int(item.get("importance", 5)),
            )
            saved.append(mem)
        return saved
