"""REST API routes for the modular voice assistant (mounted on StreamServer)."""

from __future__ import annotations

from aiohttp import web

from vui.assistant.conversation import ConversationManager
from vui.assistant.models import PersonalityProfile, VoiceProfile


def register_assistant_routes(
    app: web.Application, manager: ConversationManager
) -> None:
    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "store": manager.store.name,
                "voice_engine": manager.voice.engine.name,
            }
        )

    async def handle_create_conversation(request: web.Request) -> web.Response:
        body = await request.json() if request.can_read_body else {}
        conv = await manager.start_conversation(
            user_id=body.get("user_id") or body.get("userId"),
            personality_profile_id=body.get("personality_profile_id"),
            voice_profile_id=body.get("voice_profile_id"),
            title=body.get("title"),
        )
        return web.json_response(conv.model_dump(), status=201)

    async def handle_submit_message(request: web.Request) -> web.Response:
        conv_id = request.match_info["id"]
        body = await request.json()
        text = (body.get("text") or body.get("content") or "").strip()
        if not text:
            return web.json_response({"error": "text is required"}, status=400)
        try:
            result = await manager.submit_message(
                conv_id,
                text,
                extract_memories=bool(body.get("extract_memories", True)),
            )
            return web.json_response(result)
        except KeyError as e:
            return web.json_response({"error": str(e)}, status=404)

    async def handle_conversation_history(request: web.Request) -> web.Response:
        conv_id = request.match_info["id"]
        limit = int(request.query.get("limit", "50"))
        messages = await manager.get_history(conv_id, limit=limit)
        return web.json_response(
            {
                "conversation_id": conv_id,
                "messages": [m.model_dump() for m in messages],
            }
        )

    async def handle_search_memories(request: web.Request) -> web.Response:
        query = (request.query.get("q") or request.query.get("query") or "").strip()
        user_id = request.query.get("user_id")
        limit = int(request.query.get("limit", "5"))
        if not query:
            memories = await manager.memories.list_memories(
                user_id=user_id, limit=limit
            )
        else:
            memories = await manager.memories.search_memories(
                query, user_id=user_id, limit=limit
            )
        return web.json_response({"memories": [m.model_dump() for m in memories]})

    async def handle_store_memory(request: web.Request) -> web.Response:
        body = await request.json()
        fact = (body.get("fact") or body.get("text") or "").strip()
        if not fact:
            return web.json_response({"error": "fact is required"}, status=400)
        mem = await manager.memories.store_memory(
            fact,
            user_id=body.get("user_id") or body.get("userId"),
            category=body.get("category", "fact"),
            source=body.get("source", "api"),
            confidence=float(body.get("confidence", 0.9)),
            importance=int(body.get("importance", 5)),
        )
        return web.json_response(mem.model_dump(), status=201)

    async def handle_delete_memory(request: web.Request) -> web.Response:
        memory_id = request.match_info["id"]
        deleted = await manager.memories.delete_memory(memory_id)
        if not deleted:
            return web.json_response({"error": "memory not found"}, status=404)
        return web.json_response({"deleted": True, "id": memory_id})

    async def handle_register_voice_profile(request: web.Request) -> web.Response:
        body = await request.json()
        profile = VoiceProfile.model_validate(body)
        result = await manager.voice.register_profile(profile)
        return web.json_response(result, status=201)

    async def handle_list_voice_profiles(request: web.Request) -> web.Response:
        user_id = request.query.get("user_id")
        profiles = await manager.voice.list_profiles(user_id=user_id)
        return web.json_response({"voice_profiles": [p.model_dump() for p in profiles]})

    async def handle_synthesize_voice(request: web.Request) -> web.Response:
        profile_id = request.match_info["id"]
        body = await request.json()
        text = (body.get("text") or "").strip()
        if not text:
            return web.json_response({"error": "text is required"}, status=400)
        try:
            result = await manager.voice.synthesize(
                profile_id,
                text,
                emotion=body.get("emotion"),
                speaking_style=body.get("speaking_style"),
            )
            return web.json_response(result)
        except KeyError as e:
            return web.json_response({"error": str(e)}, status=404)
        except NotImplementedError as e:
            return web.json_response({"error": str(e)}, status=501)

    async def handle_upsert_personality_profile(request: web.Request) -> web.Response:
        body = await request.json()
        profile = PersonalityProfile.model_validate(body)
        saved = await manager.personality.upsert_profile(profile)
        return web.json_response(saved.model_dump(), status=201)

    async def handle_get_personality_profile(request: web.Request) -> web.Response:
        profile_id = request.match_info.get("id")
        user_id = request.query.get("user_id")
        profile = await manager.personality.get_profile(
            profile_id=profile_id, user_id=user_id
        )
        return web.json_response(profile.model_dump())

    app.router.add_get("/api/health", handle_health)
    app.router.add_post("/api/conversations", handle_create_conversation)
    app.router.add_post("/api/conversations/{id}/messages", handle_submit_message)
    app.router.add_get("/api/conversations/{id}/history", handle_conversation_history)
    app.router.add_get("/api/memories/search", handle_search_memories)
    app.router.add_post("/api/memories", handle_store_memory)
    app.router.add_delete("/api/memories/{id}", handle_delete_memory)
    app.router.add_post("/api/voice-profiles", handle_register_voice_profile)
    app.router.add_get("/api/voice-profiles", handle_list_voice_profiles)
    app.router.add_post("/api/voice-profiles/{id}/synthesize", handle_synthesize_voice)
    app.router.add_post("/api/personality-profiles", handle_upsert_personality_profile)
    app.router.add_get("/api/personality-profiles", handle_get_personality_profile)
    app.router.add_get("/api/personality-profiles/{id}", handle_get_personality_profile)
