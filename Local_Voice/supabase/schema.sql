-- Supabase PostgreSQL + pgvector schema for the Voice Assistant
-- Run this in your Supabase SQL Editor (https://supabase.com/dashboard -> SQL Editor)

create extension if not exists vector;
create extension if not exists pgcrypto;

-- 1. Application users
create table if not exists users (
    id uuid primary key default gen_random_uuid(),
    external_id text unique not null,
    display_name text,
    preferences jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- 2. Personality profiles (communication style, phrases, emotional styles)
create table if not exists personality_profiles (
    id uuid primary key default gen_random_uuid(),
    user_id uuid references users(id) on delete cascade,
    name text not null,
    communication_style jsonb not null default '{}'::jsonb,
    speaking_patterns jsonb not null default '{}'::jsonb,
    emotional_styles jsonb not null default '{}'::jsonb,
    notes text default '',
    is_active boolean not null default true,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- 3. Voice profiles (authorized voice reference metadata)
create table if not exists voice_profiles (
    id uuid primary key default gen_random_uuid(),
    user_id uuid references users(id) on delete cascade,
    name text not null,
    engine text not null default 'vui',
    reference_audio_path text,
    reference_transcript text,
    language text not null default 'en',
    settings jsonb not null default '{}'::jsonb,
    consent_verified boolean not null default false,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- 4. Conversation sessions
create table if not exists conversations (
    id uuid primary key default gen_random_uuid(),
    user_id uuid references users(id) on delete cascade,
    personality_profile_id uuid references personality_profiles(id) on delete set null,
    voice_profile_id uuid references voice_profiles(id) on delete set null,
    title text,
    metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

-- 5. User and assistant messages
create table if not exists messages (
    id uuid primary key default gen_random_uuid(),
    conversation_id uuid not null references conversations(id) on delete cascade,
    role text not null check (role in ('user', 'assistant', 'system')),
    content text not null,
    emotion text,
    speaking_style text,
    metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create index if not exists idx_messages_conversation_created
    on messages (conversation_id, created_at asc);

-- 6. Episodic memory: summaries of completed conversations
create table if not exists conversation_summaries (
    id uuid primary key default gen_random_uuid(),
    conversation_id uuid not null references conversations(id) on delete cascade,
    user_id uuid references users(id) on delete cascade,
    summary text not null,
    embedding vector(768),
    created_at timestamptz not null default now()
);

-- 7. Long-term & semantic memories
create table if not exists memories (
    id uuid primary key default gen_random_uuid(),
    user_id uuid references users(id) on delete cascade,
    category text not null default 'fact',
    fact text not null,
    source text not null default 'conversation',
    confidence double precision not null default 0.9,
    importance integer not null default 5 check (importance between 1 and 10),
    embedding vector(768),
    expires_at timestamptz,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create index if not exists idx_memories_user_importance
    on memories (user_id, importance desc);

create index if not exists idx_memories_embedding_hnsw
    on memories using hnsw (embedding vector_cosine_ops);

-- 8. People and relationships
create table if not exists people (
    id uuid primary key default gen_random_uuid(),
    user_id uuid references users(id) on delete cascade,
    name text not null,
    relationship text,
    notes text default '',
    created_at timestamptz not null default now()
);

-- 9. Important dates and events
create table if not exists events (
    id uuid primary key default gen_random_uuid(),
    user_id uuid references users(id) on delete cascade,
    title text not null,
    event_date date,
    recurring boolean not null default false,
    notes text default '',
    created_at timestamptz not null default now()
);

-- Semantic memory search RPC (pgvector cosine similarity)
create or replace function match_memories(
    query_embedding vector(768),
    match_user_id uuid,
    match_threshold double precision default 0.5,
    match_count integer default 5
)
returns table (
    id uuid,
    user_id uuid,
    category text,
    fact text,
    source text,
    confidence double precision,
    importance integer,
    created_at timestamptz,
    similarity double precision
)
language sql stable
as $$
    select
        m.id,
        m.user_id,
        m.category,
        m.fact,
        m.source,
        m.confidence,
        m.importance,
        m.created_at,
        1 - (m.embedding <=> query_embedding) as similarity
    from memories m
    where (match_user_id is null or m.user_id = match_user_id)
      and m.embedding is not null
      and (m.expires_at is null or m.expires_at > now())
      and 1 - (m.embedding <=> query_embedding) >= match_threshold
    order by (1 - (m.embedding <=> query_embedding)) * 0.7 + (m.importance / 10.0) * 0.3 desc
    limit match_count;
$$;
