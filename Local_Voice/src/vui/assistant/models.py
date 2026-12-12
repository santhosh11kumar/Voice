"""Shared Pydantic domain models for the modular voice assistant."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return str(uuid4())


class CommunicationStyle(BaseModel):
    tone: str = "warm and conversational"
    formality: str = "informal"
    response_length: str = "short to moderate"
    language_preferences: list[str] = Field(default_factory=lambda: ["English"])


class SpeakingPatterns(BaseModel):
    common_phrases: list[str] = Field(default_factory=list)
    preferred_expressions: list[str] = Field(default_factory=list)
    conversation_habits: list[str] = Field(default_factory=list)


class EmotionalStyles(BaseModel):
    happiness: str = "enthusiastic and warm"
    concern: str = "gentle and reassuring"
    disagreement: str = "respectful and direct"
    affection: str = "supportive"


class PersonalityProfile(BaseModel):
    id: str = Field(default_factory=_new_id)
    user_id: str | None = None
    name: str = "Default Assistant"
    communication_style: CommunicationStyle = Field(default_factory=CommunicationStyle)
    speaking_patterns: SpeakingPatterns = Field(default_factory=SpeakingPatterns)
    emotional_styles: EmotionalStyles = Field(default_factory=EmotionalStyles)
    notes: str = ""
    is_active: bool = True
    created_at: str = Field(default_factory=_utcnow)
    updated_at: str = Field(default_factory=_utcnow)


class VoiceProfile(BaseModel):
    id: str = Field(default_factory=_new_id)
    user_id: str | None = None
    name: str
    engine: str = "vui"
    reference_audio_path: str | None = None
    reference_transcript: str | None = None
    language: str = "en"
    settings: dict[str, Any] = Field(default_factory=dict)
    consent_verified: bool = False
    created_at: str = Field(default_factory=_utcnow)
    updated_at: str = Field(default_factory=_utcnow)


class MemoryRecord(BaseModel):
    id: str = Field(default_factory=_new_id)
    user_id: str | None = None
    category: str = "fact"
    fact: str
    source: str = "conversation"
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    importance: int = Field(default=5, ge=1, le=10)
    similarity: float | None = None
    created_at: str = Field(default_factory=_utcnow)
    updated_at: str = Field(default_factory=_utcnow)


class ConversationRecord(BaseModel):
    id: str = Field(default_factory=_new_id)
    user_id: str | None = None
    personality_profile_id: str | None = None
    voice_profile_id: str | None = None
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utcnow)
    updated_at: str = Field(default_factory=_utcnow)


class MessageRecord(BaseModel):
    id: str = Field(default_factory=_new_id)
    conversation_id: str
    role: str
    content: str
    emotion: str | None = None
    speaking_style: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utcnow)
