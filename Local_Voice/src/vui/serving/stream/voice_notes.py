"""Uploaded voice notes store, ASR transcription, and strict voice-notes-only grounding."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from aiohttp import web

if TYPE_CHECKING:
    from vui.serving.stream.server import StreamServer

VOICE_NOTES_FILE = Path.home() / ".vui" / "voice_notes.json"
MAX_VOICE_NOTES = 50
_upload_lock = asyncio.Lock()


def load_voice_notes() -> tuple[list[dict], bool]:
    """Load persisted voice notes and the voice_notes_only flag from disk."""
    if not VOICE_NOTES_FILE.exists():
        return [], False
    try:
        data = json.loads(VOICE_NOTES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            notes = data.get("notes", [])
            only_mode = bool(data.get("voice_notes_only", False))
            if isinstance(notes, list):
                return [n for n in notes if isinstance(n, dict) and n.get("transcript")], only_mode
    except Exception:
        pass
    return [], False


def save_voice_notes(notes: list[dict], voice_notes_only: bool) -> None:
    """Persist voice notes and mode flag to ~/.vui/voice_notes.json."""
    VOICE_NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "voice_notes_only": bool(voice_notes_only),
        "notes": notes[-MAX_VOICE_NOTES:],
    }
    VOICE_NOTES_FILE.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def build_voice_notes_context(srv: StreamServer) -> str:
    """Build the system-prompt grounding block for uploaded voice notes."""
    notes: list[dict] = getattr(srv, "_voice_notes", []) or []
    only_mode: bool = bool(getattr(srv, "_voice_notes_only", False))

    if not only_mode and not notes:
        return ""

    if only_mode and not notes:
        return (
            "[VOICE NOTES ONLY MODE — ACTIVE]\n"
            "STRICT RULE: You must ONLY answer using uploaded voice notes. "
            "No voice notes have been uploaded yet. "
            "Tell the user briefly to upload one or more voice notes first so you can listen to them and answer."
        )

    lines: list[str] = []
    for idx, note in enumerate(notes, start=1):
        name = note.get("filename") or f"Voice Note {idx}"
        transcript = (note.get("transcript") or "").strip()
        if transcript:
            lines.append(f"Note {idx} ({name}): {transcript}")

    notes_block = "\n".join(lines)

    if only_mode:
        return (
            "[VOICE NOTES ONLY MODE — STRICT GROUNDING]\n"
            "RULES:\n"
            "1. You MUST answer ONLY using facts explicitly stated in the uploaded voice notes below.\n"
            "2. Do NOT use outside knowledge, general knowledge, prior memories, or external tools.\n"
            "3. If the user asks something that is NOT covered by the voice notes, say clearly that it is not mentioned in the uploaded voice notes.\n"
            "4. Never invent, guess, or extrapolate details beyond what is in the voice notes.\n"
            "5. Keep your spoken response natural and concise.\n\n"
            "UPLOADED VOICE NOTES:\n"
            f"{notes_block}"
        )

    return (
        "[UPLOADED VOICE NOTES — Reference context]\n"
        "The user has uploaded the following voice notes. Use them when relevant:\n"
        f"{notes_block}"
    )


def register_voice_notes_routes(app: web.Application, server: StreamServer) -> None:
    """Register HTTP routes for uploading, listing, deleting, and toggling voice-notes-only mode."""

    async def handle_list_voice_notes(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "notes": server._voice_notes,
                "voice_notes_only": server._voice_notes_only,
                "count": len(server._voice_notes),
            }
        )

    async def handle_upload_voice_notes(request: web.Request) -> web.Response:
        if not server.asr_ready:
            return web.json_response(
                {"error": "ASR worker is not ready yet"}, status=503
            )

        from vui.serving.stream.test_routes import _decode_audio, _run_asr

        try:
            reader = await request.multipart()
        except Exception as e:
            return web.json_response(
                {"error": f"multipart parse failed: {e}"}, status=400
            )

        files: list[tuple[str, bytes]] = []
        only_mode_override: bool | None = None

        async for part in reader:
            if part.name in ("audio", "file", "files", "voice_note"):
                data = await part.read()
                if data:
                    filename = part.filename or f"voice_note_{len(files) + 1}.wav"
                    files.append((filename, data))
            elif part.name == "voice_notes_only":
                raw = (await part.text()).strip().lower()
                only_mode_override = raw in ("1", "true", "yes", "on")

        if not files:
            return web.json_response(
                {"error": "at least one audio file is required"}, status=400
            )

        added: list[dict] = []
        errors: list[dict] = []

        async with _upload_lock:
            for filename, audio_bytes in files:
                try:
                    a16, _a24 = _decode_audio(audio_bytes)
                    duration_sec = round(float(len(a16)) / 16000.0, 2)
                except Exception as e:
                    errors.append({"filename": filename, "error": f"decode failed: {e}"})
                    continue

                try:
                    transcript = (await _run_asr(server, a16)).strip()
                except Exception as e:
                    errors.append({"filename": filename, "error": f"ASR failed: {e}"})
                    continue

                if not transcript:
                    errors.append({"filename": filename, "error": "no speech detected"})
                    continue

                note = {
                    "id": uuid.uuid4().hex[:8],
                    "filename": filename,
                    "transcript": transcript,
                    "duration_sec": duration_sec,
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                server._voice_notes.append(note)
                if len(server._voice_notes) > MAX_VOICE_NOTES:
                    server._voice_notes = server._voice_notes[-MAX_VOICE_NOTES:]
                added.append(note)

            if only_mode_override is not None:
                server._voice_notes_only = only_mode_override

            save_voice_notes(server._voice_notes, server._voice_notes_only)

        status = 201 if added else 400
        payload = {
            "ok": bool(added),
            "added": added,
            "errors": errors,
            "notes": server._voice_notes,
            "voice_notes_only": server._voice_notes_only,
            "count": len(server._voice_notes),
        }
        if not added and errors:
            payload["error"] = "; ".join(
                f"{e.get('filename', 'file')}: {e.get('error', 'unknown error')}"
                for e in errors
            )
        return web.json_response(payload, status=status)

    async def handle_set_mode(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON"}, status=400)
        if "voice_notes_only" not in body:
            return web.json_response(
                {"error": "voice_notes_only boolean is required"}, status=400
            )
        server._voice_notes_only = bool(body["voice_notes_only"])
        save_voice_notes(server._voice_notes, server._voice_notes_only)
        return web.json_response(
            {
                "ok": True,
                "voice_notes_only": server._voice_notes_only,
                "count": len(server._voice_notes),
            }
        )

    async def handle_delete_voice_note(request: web.Request) -> web.Response:
        note_id = request.match_info["id"]
        before = len(server._voice_notes)
        server._voice_notes = [n for n in server._voice_notes if n.get("id") != note_id]
        if len(server._voice_notes) == before:
            return web.json_response({"error": "voice note not found"}, status=404)
        save_voice_notes(server._voice_notes, server._voice_notes_only)
        return web.json_response(
            {
                "ok": True,
                "deleted": note_id,
                "notes": server._voice_notes,
                "voice_notes_only": server._voice_notes_only,
                "count": len(server._voice_notes),
            }
        )

    async def handle_clear_voice_notes(_request: web.Request) -> web.Response:
        server._voice_notes.clear()
        save_voice_notes(server._voice_notes, server._voice_notes_only)
        return web.json_response(
            {
                "ok": True,
                "notes": [],
                "voice_notes_only": server._voice_notes_only,
                "count": 0,
            }
        )

    app.router.add_get("/voice-notes", handle_list_voice_notes)
    app.router.add_post("/voice-notes/upload", handle_upload_voice_notes)
    app.router.add_post("/voice-notes/mode", handle_set_mode)
    app.router.add_delete("/voice-notes/{id}", handle_delete_voice_note)
    app.router.add_post("/voice-notes/clear", handle_clear_voice_notes)
