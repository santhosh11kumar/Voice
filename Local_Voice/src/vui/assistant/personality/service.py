"""Personality Service: manages editable communication-style profiles and builds Gemini instructions."""

from __future__ import annotations

from vui.assistant.memory.store import AssistantStore
from vui.assistant.models import MemoryRecord, PersonalityProfile


class PersonalityService:
    def __init__(self, store: AssistantStore):
        self.store = store

    async def upsert_profile(self, profile: PersonalityProfile) -> PersonalityProfile:
        return await self.store.upsert_personality_profile(profile)

    async def get_profile(
        self, profile_id: str | None = None, user_id: str | None = None
    ) -> PersonalityProfile:
        profile = await self.store.get_personality_profile(
            profile_id=profile_id, user_id=user_id
        )
        return profile or PersonalityProfile()

    def build_system_instruction(
        self,
        profile: PersonalityProfile,
        memories: list[MemoryRecord] | None = None,
    ) -> str:
        cs = profile.communication_style
        sp = profile.speaking_patterns
        es = profile.emotional_styles

        lines = [
            "You are an AI conversational voice assistant.",
            "Your responses should reflect the documented communication style of the authorized voice reference profile.",
            "Do not invent personal memories or claim to be the actual person whose voice is used.",
            "If information is unavailable, say so honestly.",
            "",
            "COMMUNICATION STYLE:",
            f"- Tone: {cs.tone}",
            f"- Formality: {cs.formality}",
            f"- Response length: {cs.response_length}",
            f"- Preferred languages: {', '.join(cs.language_preferences) if cs.language_preferences else 'English'}",
        ]

        if sp.common_phrases:
            lines.append(f"- Common phrases: {', '.join(sp.common_phrases)}")
        if sp.preferred_expressions:
            lines.append(
                f"- Preferred expressions: {', '.join(sp.preferred_expressions)}"
            )
        if sp.conversation_habits:
            lines.append(f"- Conversation habits: {', '.join(sp.conversation_habits)}")

        lines.extend(
            [
                "",
                "EMOTIONAL DELIVERY:",
                f"- Happiness: {es.happiness}",
                f"- Concern: {es.concern}",
                f"- Disagreement: {es.disagreement}",
                f"- Affection: {es.affection}",
            ]
        )

        if profile.notes:
            lines.extend(["", f"ADDITIONAL NOTES: {profile.notes}"])

        if memories:
            lines.append("")
            lines.append("RELEVANT MEMORIES ABOUT THE USER:")
            for m in memories:
                lines.append(f"- [{m.category}] {m.fact}")

        lines.extend(
            [
                "",
                "VOICE OUTPUT RULES:",
                "- Keep responses natural, warm, and conversational for spoken playback.",
                "- Avoid markdown, bullet points, or emojis.",
                "- Spell out numbers and times naturally for speech.",
            ]
        )
        return "\n".join(lines)
