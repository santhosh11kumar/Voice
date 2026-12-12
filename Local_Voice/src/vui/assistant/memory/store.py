"""Storage backends for conversations, messages, memories, and profiles.

Primary: Supabase (PostgreSQL + pgvector) via PostgREST + RPC.
Fallback: Local JSON store (~/.vui/assistant_store.json) when SUPABASE_URL is unset.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

from vui.assistant.memory.embeddings import cosine_similarity
from vui.assistant.models import (
    ConversationRecord,
    MemoryRecord,
    MessageRecord,
    PersonalityProfile,
    VoiceProfile,
)

LOCAL_STORE_PATH = Path.home() / ".vui" / "assistant_store.json"


class AssistantStore:
    name: str = "abstract"

    async def aclose(self) -> None:
        pass

    async def create_conversation(self, conv: ConversationRecord) -> ConversationRecord:
        raise NotImplementedError

    async def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        raise NotImplementedError

    async def add_message(self, msg: MessageRecord) -> MessageRecord:
        raise NotImplementedError

    async def get_messages(
        self, conversation_id: str, limit: int = 50
    ) -> list[MessageRecord]:
        raise NotImplementedError

    async def add_memory(
        self, mem: MemoryRecord, embedding: list[float] | None = None
    ) -> MemoryRecord:
        raise NotImplementedError

    async def list_memories(
        self, user_id: str | None = None, limit: int = 50
    ) -> list[MemoryRecord]:
        raise NotImplementedError

    async def search_memories(
        self,
        query_embedding: list[float] | None,
        query_text: str,
        user_id: str | None = None,
        limit: int = 5,
        threshold: float = 0.45,
    ) -> list[MemoryRecord]:
        raise NotImplementedError

    async def delete_memory(self, memory_id: str) -> bool:
        raise NotImplementedError

    async def upsert_personality_profile(
        self, profile: PersonalityProfile
    ) -> PersonalityProfile:
        raise NotImplementedError

    async def get_personality_profile(
        self, profile_id: str | None = None, user_id: str | None = None
    ) -> PersonalityProfile | None:
        raise NotImplementedError

    async def upsert_voice_profile(self, profile: VoiceProfile) -> VoiceProfile:
        raise NotImplementedError

    async def list_voice_profiles(
        self, user_id: str | None = None
    ) -> list[VoiceProfile]:
        raise NotImplementedError

    async def get_voice_profile(self, profile_id: str) -> VoiceProfile | None:
        raise NotImplementedError


class SupabaseStore(AssistantStore):
    name = "supabase"

    def __init__(self, url: str, api_key: str):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.AsyncClient(
            base_url=f"{self.url}/rest/v1",
            headers={
                "apikey": api_key,
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Prefer": "return=representation",
            },
            timeout=httpx.Timeout(20.0, connect=5.0),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def create_conversation(self, conv: ConversationRecord) -> ConversationRecord:
        payload = conv.model_dump(exclude_none=True)
        resp = await self._client.post("/conversations", json=payload)
        resp.raise_for_status()
        rows = resp.json()
        return ConversationRecord.model_validate(rows[0]) if rows else conv

    async def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        resp = await self._client.get(
            "/conversations", params={"id": f"eq.{conversation_id}", "limit": "1"}
        )
        resp.raise_for_status()
        rows = resp.json()
        return ConversationRecord.model_validate(rows[0]) if rows else None

    async def add_message(self, msg: MessageRecord) -> MessageRecord:
        payload = msg.model_dump(exclude_none=True)
        resp = await self._client.post("/messages", json=payload)
        resp.raise_for_status()
        rows = resp.json()
        return MessageRecord.model_validate(rows[0]) if rows else msg

    async def get_messages(
        self, conversation_id: str, limit: int = 50
    ) -> list[MessageRecord]:
        resp = await self._client.get(
            "/messages",
            params={
                "conversation_id": f"eq.{conversation_id}",
                "order": "created_at.asc",
                "limit": str(limit),
            },
        )
        resp.raise_for_status()
        return [MessageRecord.model_validate(r) for r in resp.json()]

    async def add_memory(
        self, mem: MemoryRecord, embedding: list[float] | None = None
    ) -> MemoryRecord:
        payload = mem.model_dump(exclude={"similarity"}, exclude_none=True)
        if embedding is not None:
            payload["embedding"] = embedding
        resp = await self._client.post("/memories", json=payload)
        resp.raise_for_status()
        rows = resp.json()
        return MemoryRecord.model_validate(rows[0]) if rows else mem

    async def list_memories(
        self, user_id: str | None = None, limit: int = 50
    ) -> list[MemoryRecord]:
        params: dict[str, str] = {"order": "importance.desc,created_at.desc", "limit": str(limit)}
        if user_id:
            params["user_id"] = f"eq.{user_id}"
        resp = await self._client.get("/memories", params=params)
        resp.raise_for_status()
        return [MemoryRecord.model_validate(r) for r in resp.json()]

    async def search_memories(
        self,
        query_embedding: list[float] | None,
        query_text: str,
        user_id: str | None = None,
        limit: int = 5,
        threshold: float = 0.45,
    ) -> list[MemoryRecord]:
        if query_embedding is not None:
            resp = await self._client.post(
                "/rpc/match_memories",
                json={
                    "query_embedding": query_embedding,
                    "match_user_id": user_id,
                    "match_threshold": threshold,
                    "match_count": limit,
                },
            )
            if resp.status_code == 200:
                return [MemoryRecord.model_validate(r) for r in resp.json()]

        # Text fallback if embedding or RPC is unavailable
        params: dict[str, str] = {
            "fact": f"ilike.*{query_text}*",
            "order": "importance.desc",
            "limit": str(limit),
        }
        if user_id:
            params["user_id"] = f"eq.{user_id}"
        resp = await self._client.get("/memories", params=params)
        resp.raise_for_status()
        return [MemoryRecord.model_validate(r) for r in resp.json()]

    async def delete_memory(self, memory_id: str) -> bool:
        resp = await self._client.delete("/memories", params={"id": f"eq.{memory_id}"})
        resp.raise_for_status()
        return bool(resp.json())

    async def upsert_personality_profile(
        self, profile: PersonalityProfile
    ) -> PersonalityProfile:
        payload = profile.model_dump(exclude_none=True)
        resp = await self._client.post(
            "/personality_profiles",
            json=payload,
            headers={"Prefer": "resolution=merge-duplicates,return=representation"},
        )
        resp.raise_for_status()
        rows = resp.json()
        return PersonalityProfile.model_validate(rows[0]) if rows else profile

    async def get_personality_profile(
        self, profile_id: str | None = None, user_id: str | None = None
    ) -> PersonalityProfile | None:
        params: dict[str, str] = {"limit": "1", "order": "updated_at.desc"}
        if profile_id:
            params["id"] = f"eq.{profile_id}"
        else:
            params["is_active"] = "eq.true"
            if user_id:
                params["user_id"] = f"eq.{user_id}"
        resp = await self._client.get("/personality_profiles", params=params)
        resp.raise_for_status()
        rows = resp.json()
        return PersonalityProfile.model_validate(rows[0]) if rows else None

    async def upsert_voice_profile(self, profile: VoiceProfile) -> VoiceProfile:
        payload = profile.model_dump(exclude_none=True)
        resp = await self._client.post(
            "/voice_profiles",
            json=payload,
            headers={"Prefer": "resolution=merge-duplicates,return=representation"},
        )
        resp.raise_for_status()
        rows = resp.json()
        return VoiceProfile.model_validate(rows[0]) if rows else profile

    async def list_voice_profiles(
        self, user_id: str | None = None
    ) -> list[VoiceProfile]:
        params: dict[str, str] = {"order": "created_at.desc"}
        if user_id:
            params["user_id"] = f"eq.{user_id}"
        resp = await self._client.get("/voice_profiles", params=params)
        resp.raise_for_status()
        return [VoiceProfile.model_validate(r) for r in resp.json()]

    async def get_voice_profile(self, profile_id: str) -> VoiceProfile | None:
        resp = await self._client.get(
            "/voice_profiles", params={"id": f"eq.{profile_id}", "limit": "1"}
        )
        resp.raise_for_status()
        rows = resp.json()
        return VoiceProfile.model_validate(rows[0]) if rows else None


class LocalJsonStore(AssistantStore):
    name = "local_json"

    def __init__(self, path: Path = LOCAL_STORE_PATH):
        self.path = path
        self._data: dict[str, list[dict[str, Any]]] = self._load()

    def _load(self) -> dict[str, list[dict[str, Any]]]:
        default = {
            "conversations": [],
            "messages": [],
            "memories": [],
            "personality_profiles": [],
            "voice_profiles": [],
        }
        if not self.path.exists():
            return default
        try:
            raw = json.loads(self.path.read_text())
            for k in default:
                raw.setdefault(k, [])
            return raw
        except Exception:
            return default

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2))

    async def create_conversation(self, conv: ConversationRecord) -> ConversationRecord:
        self._data["conversations"].append(conv.model_dump())
        self._save()
        return conv

    async def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        for row in self._data["conversations"]:
            if row["id"] == conversation_id:
                return ConversationRecord.model_validate(row)
        return None

    async def add_message(self, msg: MessageRecord) -> MessageRecord:
        self._data["messages"].append(msg.model_dump())
        self._save()
        return msg

    async def get_messages(
        self, conversation_id: str, limit: int = 50
    ) -> list[MessageRecord]:
        rows = [
            m for m in self._data["messages"] if m["conversation_id"] == conversation_id
        ]
        return [MessageRecord.model_validate(r) for r in rows[-limit:]]

    async def add_memory(
        self, mem: MemoryRecord, embedding: list[float] | None = None
    ) -> MemoryRecord:
        row = mem.model_dump(exclude={"similarity"})
        if embedding is not None:
            row["embedding"] = embedding
        self._data["memories"].append(row)
        self._save()
        return mem

    async def list_memories(
        self, user_id: str | None = None, limit: int = 50
    ) -> list[MemoryRecord]:
        rows = self._data["memories"]
        if user_id:
            rows = [r for r in rows if r.get("user_id") == user_id]
        rows = sorted(rows, key=lambda r: r.get("importance", 5), reverse=True)[:limit]
        return [MemoryRecord.model_validate(r) for r in rows]

    async def search_memories(
        self,
        query_embedding: list[float] | None,
        query_text: str,
        user_id: str | None = None,
        limit: int = 5,
        threshold: float = 0.45,
    ) -> list[MemoryRecord]:
        rows = self._data["memories"]
        if user_id:
            rows = [r for r in rows if r.get("user_id") == user_id]

        scored: list[tuple[float, dict[str, Any]]] = []
        q_tokens = {w for w in query_text.lower().split() if len(w) > 2}
        for r in rows:
            emb = r.get("embedding")
            if query_embedding is not None and emb:
                sim = cosine_similarity(query_embedding, emb)
                if sim >= threshold:
                    score = sim * 0.7 + (r.get("importance", 5) / 10.0) * 0.3
                    scored.append((score, {**r, "similarity": sim}))
            elif q_tokens:
                fact_lower = r.get("fact", "").lower()
                overlap = sum(1 for t in q_tokens if t in fact_lower)
                if overlap > 0:
                    sim = overlap / len(q_tokens)
                    scored.append((sim, {**r, "similarity": sim}))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [MemoryRecord.model_validate(r) for _, r in scored[:limit]]

    async def delete_memory(self, memory_id: str) -> bool:
        before = len(self._data["memories"])
        self._data["memories"] = [
            m for m in self._data["memories"] if m["id"] != memory_id
        ]
        if len(self._data["memories"]) < before:
            self._save()
            return True
        return False

    async def upsert_personality_profile(
        self, profile: PersonalityProfile
    ) -> PersonalityProfile:
        rows = [
            p for p in self._data["personality_profiles"] if p["id"] != profile.id
        ]
        rows.append(profile.model_dump())
        self._data["personality_profiles"] = rows
        self._save()
        return profile

    async def get_personality_profile(
        self, profile_id: str | None = None, user_id: str | None = None
    ) -> PersonalityProfile | None:
        rows = self._data["personality_profiles"]
        if profile_id:
            for r in rows:
                if r["id"] == profile_id:
                    return PersonalityProfile.model_validate(r)
            return None
        for r in reversed(rows):
            if r.get("is_active", True) and (
                user_id is None or r.get("user_id") == user_id
            ):
                return PersonalityProfile.model_validate(r)
        return None

    async def upsert_voice_profile(self, profile: VoiceProfile) -> VoiceProfile:
        rows = [v for v in self._data["voice_profiles"] if v["id"] != profile.id]
        rows.append(profile.model_dump())
        self._data["voice_profiles"] = rows
        self._save()
        return profile

    async def list_voice_profiles(
        self, user_id: str | None = None
    ) -> list[VoiceProfile]:
        rows = self._data["voice_profiles"]
        if user_id:
            rows = [r for r in rows if r.get("user_id") == user_id]
        return [VoiceProfile.model_validate(r) for r in rows]

    async def get_voice_profile(self, profile_id: str) -> VoiceProfile | None:
        for r in self._data["voice_profiles"]:
            if r["id"] == profile_id:
                return VoiceProfile.model_validate(r)
        return None


def make_store() -> AssistantStore:
    url = os.environ.get("SUPABASE_URL", "").strip()
    key = (
        os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.environ.get("SUPABASE_ANON_KEY", "").strip()
    )
    if url and key:
        print(f"[assistant] Using SupabaseStore ({url})")
        return SupabaseStore(url=url, api_key=key)
    print(f"[assistant] SUPABASE_URL not set; using LocalJsonStore ({LOCAL_STORE_PATH})")
    return LocalJsonStore()
