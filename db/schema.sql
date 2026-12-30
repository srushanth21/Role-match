CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Jobs table (supports live updates & soft-deactivation)
CREATE TABLE jobs (
    id SERIAL PRIMARY KEY,
    external_id TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    company TEXT NOT NULL,
    location TEXT NOT NULL,
    work_mode TEXT CHECK (work_mode IN ('remote', 'onsite', 'hybrid')) NOT NULL,
    role_type TEXT CHECK (role_type IN ('internship', 'full_time')) NOT NULL,
    min_stipend INTEGER DEFAULT 0, -- Monthly INR
    skills TEXT[] NOT NULL DEFAULT '{}',
    description TEXT NOT NULL,
    embedding VECTOR(768),
    fts_doc TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(company, '')), 'B') ||
        setweight(to_tsvector('english', coalesce(description, '')), 'C')
    ) STORED,
    is_active BOOLEAN DEFAULT TRUE,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Indexes for Hybrid Search + Relational Filtering
CREATE INDEX idx_jobs_embedding_hnsw ON jobs USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_jobs_fts ON jobs USING GIN (fts_doc);
CREATE INDEX idx_jobs_skills ON jobs USING GIN (skills);
CREATE INDEX idx_jobs_filters ON jobs (is_active, work_mode, min_stipend);

-- 2. Conversations table (persistent user memory)
CREATE TABLE conversations (
    session_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_profile JSONB NOT NULL DEFAULT '{
        "skills": [],
        "preferred_locations": [],
        "work_mode": null,
        "min_stipend": 0,
        "role_type": null
    }'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Messages table (multi-turn context + tool-call logging)
CREATE TABLE messages (
    id SERIAL PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES conversations(session_id) ON DELETE CASCADE,
    role TEXT CHECK (role IN ('user', 'assistant', 'tool')) NOT NULL,
    content TEXT NOT NULL,
    tool_calls JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_messages_session ON messages (session_id, created_at);