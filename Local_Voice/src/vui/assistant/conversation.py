"""Conversation Manager: orchestrates Session, Memory, Personality, and Gemini."""

from __future__ import annotations

import asyncio
from typing import Any

from vui.assistant.memory.service import MemoryService
from vui.assistant.memory.store import AssistantStore, make_store
from vui.assistant.models import (
    ConversationRecord,
    MessageRecord,
)
from vui.assistant.personality.service import PersonalityService
from vui.assistant.voice.service import VoiceService
from vui.serving.stream.llm_backend import get_backend


class ConversationManager:
    def __init__(
        self,
        store: AssistantStore | None = None,
        memory_service: MemoryService | None = None,
        personality_service: PersonalityService | None = None,
        voice_service: VoiceService | None = None,
    ):
        self.store = store or make_store()
        self.memories = memory_service or MemoryService(self.store)
        self.personality = personality_service or PersonalityService(self.store)
        self.voice = voice_service or VoiceService(self.store)

    async def aclose(self) -> None:
        await self.store.aclose()

    async def start_conversation(
        self,
        *,
        user_id: str | None = None,
        personality_profile_id: str | None = None,
        voice_profile_id: str | None = None,
        title: str | None = None,
    ) -> ConversationRecord:
        conv = ConversationRecord(
            user_id=user_id,
            personality_profile_id=personality_profile_id,
            voice_profile_id=voice_profile_id,
            title=title,
        )
        return await self.store.create_conversation(conv)

    async def get_history(
        self, conversation_id: str, limit: int = 50
    ) -> list[MessageRecord]:
        return await self.store.get_messages(conversation_id, limit=limit)

    async def submit_message(
        self,
        conversation_id: str,
        user_text: str,
        *,
        extract_memories: bool = True,
    ) -> dict[str, Any]:
        conv = await self.store.get_conversation(conversation_id)
        if conv is None:
            raise KeyError(f"Conversation not found: {conversation_id}")

        user_msg = MessageRecord(
            conversation_id=conversation_id,
            role="user",
            content=user_text,
        )
        await self.store.add_message(user_msg)

        # Retrieve relevant semantic memories & active personality profile in parallel
        retrieved_memories, profile, history = await asyncio.gather(
            self.memories.search_memories(user_text, user_id=conv.user_id, limit=5),
            self.personality.get_profile(
                profile_id=conv.personality_profile_id, user_id=conv.user_id
            ),
            self.store.get_messages(conversation_id, limit=20),
        )

        system_prompt = self.personality.build_system_instruction(
            profile=profile,
            memories=retrieved_memories,
        )

        llm_messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]
        for m in history:
            llm_messages.append({"role": m.role, "content": m.content})

        backend = get_backend()
        result = await backend.complete(llm_messages, max_tokens=512, temperature=0.7)
        reply_text = (result.get("content") or "").strip()

        assistant_msg = MessageRecord(
            conversation_id=conversation_id,
            role="assistant",
            content=reply_text,
            emotion="warm",
            speaking_style=profile.communication_style.tone,
        )
        await self.store.add_message(assistant_msg)

        extracted: list[dict[str, Any]] = []
        if extract_memories and reply_text:
            saved = await self.memories.extract_from_turn(
                user_text, reply_text, user_id=conv.user_id
            )
            extracted = [m.model_dump() for m in saved]

        return {
            "conversation_id": conversation_id,
            "user_message": user_msg.model_dump(),
            "assistant_message": assistant_msg.model_dump(),
            "retrieved_memories": [m.model_dump() for m in retrieved_memories],
            "extracted_memories": extracted,
            "store_backend": self.store.name,
        }
