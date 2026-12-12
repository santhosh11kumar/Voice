"""Pluggable Voice Service abstraction.

Default engine: VuiLocalVoiceEngine (uses Local_Voice's zero-shot voice cloning).
Swappable via VUI_VOICE_ENGINE=vui|voxcpm2|gemini_live without changing callers.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from vui.assistant.memory.store import AssistantStore
from vui.assistant.models import VoiceProfile

PROMPTS_DIR = Path("prompts")


class VoiceEngine:
    name: str = "abstract"

    async def register_profile(self, profile: VoiceProfile) -> dict[str, Any]:
        raise NotImplementedError

    async def synthesize(
        self,
        text: str,
        profile: VoiceProfile,
        *,
        emotion: str | None = None,
        speaking_style: str | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError


class VuiLocalVoiceEngine(VoiceEngine):
    """Wraps Local_Voice's zero-shot voice prompt cloning."""

    name = "vui"

    async def register_profile(self, profile: VoiceProfile) -> dict[str, Any]:
        prompt_wav = PROMPTS_DIR / f"{profile.name}.wav"
        prompt_txt = PROMPTS_DIR / f"{profile.name}.txt"
        return {
            "engine": self.name,
            "prompt_name": profile.name,
            "wav_exists": prompt_wav.exists(),
            "txt_exists": prompt_txt.exists(),
            "reference_audio_path": profile.reference_audio_path or str(prompt_wav),
        }

    async def synthesize(
        self,
        text: str,
        profile: VoiceProfile,
        *,
        emotion: str | None = None,
        speaking_style: str | None = None,
    ) -> dict[str, Any]:
        return {
            "engine": self.name,
            "voice_profile_id": profile.id,
            "prompt_name": profile.name,
            "text": text,
            "emotion": emotion,
            "speaking_style": speaking_style,
            "streaming_endpoint": "/v1/realtime",
            "note": "Use /v1/realtime WebSocket or WebRTC /offer for low-latency streaming playback.",
        }


class VoxCPM2VoiceEngine(VoiceEngine):
    """Placeholder adapter for VoxCPM2 reference-based zero-shot cloning."""

    name = "voxcpm2"

    def __init__(self, endpoint_url: str | None = None):
        self.endpoint_url = endpoint_url or os.environ.get(
            "VOXCPM2_URL", "http://localhost:8090"
        )

    async def register_profile(self, profile: VoiceProfile) -> dict[str, Any]:
        return {
            "engine": self.name,
            "endpoint": self.endpoint_url,
            "reference_audio_path": profile.reference_audio_path,
            "status": "configured",
        }

    async def synthesize(
        self,
        text: str,
        profile: VoiceProfile,
        *,
        emotion: str | None = None,
        speaking_style: str | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError(
            f"VoxCPM2 inference server integration pending (configured URL: {self.endpoint_url})"
        )


class GeminiReplicatedVoiceEngine(VoiceEngine):
    """Placeholder adapter for Gemini Live native replicated_voice_config."""

    name = "gemini_live"

    async def register_profile(self, profile: VoiceProfile) -> dict[str, Any]:
        return {
            "engine": self.name,
            "reference_audio_path": profile.reference_audio_path,
            "status": "requires_google_cloud_allowlist",
        }

    async def synthesize(
        self,
        text: str,
        profile: VoiceProfile,
        *,
        emotion: str | None = None,
        speaking_style: str | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError(
            "Gemini Live native replicated_voice_config requires Google Cloud allowlist access."
        )


def make_voice_engine(name: str | None = None) -> VoiceEngine:
    engine_name = (name or os.environ.get("VUI_VOICE_ENGINE", "vui")).lower()
    if engine_name == "vui":
        return VuiLocalVoiceEngine()
    if engine_name == "voxcpm2":
        return VoxCPM2VoiceEngine()
    if engine_name == "gemini_live":
        return GeminiReplicatedVoiceEngine()
    raise ValueError(f"Unknown VUI_VOICE_ENGINE: {engine_name!r}")


class VoiceService:
    def __init__(
        self,
        store: AssistantStore,
        engine: VoiceEngine | None = None,
    ):
        self.store = store
        self.engine = engine or make_voice_engine()

    async def register_profile(self, profile: VoiceProfile) -> dict[str, Any]:
        saved = await self.store.upsert_voice_profile(profile)
        engine_info = await self.engine.register_profile(saved)
        return {"profile": saved.model_dump(), "engine_info": engine_info}

    async def list_profiles(self, user_id: str | None = None) -> list[VoiceProfile]:
        return await self.store.list_voice_profiles(user_id=user_id)

    async def get_profile(self, profile_id: str) -> VoiceProfile | None:
        return await self.store.get_voice_profile(profile_id)

    async def synthesize(
        self,
        profile_id: str,
        text: str,
        *,
        emotion: str | None = None,
        speaking_style: str | None = None,
    ) -> dict[str, Any]:
        profile = await self.store.get_voice_profile(profile_id)
        if profile is None:
            raise KeyError(f"Voice profile not found: {profile_id}")
        return await self.engine.synthesize(
            text=text,
            profile=profile,
            emotion=emotion,
            speaking_style=speaking_style,
        )
