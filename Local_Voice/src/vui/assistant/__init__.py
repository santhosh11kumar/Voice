"""Modular Voice Assistant architecture layer.

Separates four responsibilities:
1. Intelligence: Gemini (via vui.serving.stream.llm_backend.GeminiBackend)
2. Personality: Structured, editable communication-style profiles
3. Voice identity: Pluggable voice engine + voice profiles
4. Persistent memory: Supabase (PostgreSQL + pgvector) with local fallback
"""
