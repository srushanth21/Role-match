# RoleMatch — AI Career & Semantic Search Agent

A multi-turn AI career agent and hybrid semantic search backend built with **FastAPI**, **PostgreSQL (`pgvector`)**, **Pydantic**, and the **Google Gemini API** (`google-genai`).

RoleMatch remembers user preferences across turns, queries a live PostgreSQL jobs index using hybrid vector + full-text + SQL search, and returns strictly validated JSON recommendations grounded in retrieved job postings.

---

## Key Features

- **Multi-Turn Tool-Calling Agent** (`app/agent.py`): Uses `gemini-3.5-flash-lite` in a bounded loop (max 3 iterations) with three tools:
  - `update_user_profile` — persists skills, preferred locations, work mode, minimum stipend, and role type in PostgreSQL (`JSONB`).
  - `search_jobs` — runs hybrid semantic + full-text + relational SQL search personalized with the user's saved skills.
  - `get_job_details` — fetches full job details for a specific job ID.
- **Persistent Memory & Tool Logging** (`db/schema.sql`): Stores sessions in `conversations` and turn history plus `tool_calls` (`JSONB`) in `messages`.
- **Hybrid Semantic Search & Ranking** (`app/search.py`):
  1. Hard relational SQL filters (`is_active`, `location`, `work_mode`, `role_type`, `min_stipend`).
  2. Dense vector similarity via `pgvector` HNSW cosine index (`gemini-embedding-001`, 768 dims).
  3. Weighted full-text search (`TSVECTOR` generated column + GIN index, length-normalized `ts_rank` over OR-expanded `plainto_tsquery` terms).
  4. Weighted Reciprocal Rank Fusion (`k=60`) with a bounded skill-overlap tie-breaker (`DEFAULT_SKILL_BOOST_WEIGHT = 0.003`).
- **Strict Structured Outputs & Grounding Guard** (`app/schemas.py`, `app/agent.py`): Synthesizes final responses with Gemini JSON schema enforcement, validates via Pydantic (`AgentResponse` / `RecommendedJob`), and programmatically strips any recommendation whose `job_id` was not retrieved by a tool during the current turn (`filter_grounded_recommendations()`).
- **Direct REST Endpoints** (`app/main.py`): Exposes `POST /search` (direct hybrid/vector search without an LLM call) and `GET /jobs/{job_id}` alongside `POST /chat`, `GET /sessions/{session_id}`, and `GET /health`.
- **Retry Resilience** (`app/db.py`): Shared exponential backoff helper (`call_with_retry`) for transient Gemini `429` / `5xx` errors.
- **Automated Evaluation Harness** (`evals/run_evals.py`, `evals/test_cases.json`): Loads 25 retrieval queries (`vector_only` vs `hybrid`) and 10 end-to-end agent queries from JSON, tracking Hit@5, Precision@5, MRR@5, Pydantic validity, tool-call accuracy, DB-ID grounding, and LLM-as-a-Judge scoring.

---

## Architecture

```mermaid
flowchart LR
    User["Client / API Consumer"] --> API["FastAPI (app/main.py)"]
    API --> Agent["Multi-Turn Agent (app/agent.py)"]
    Agent -->|"Tool calls (max 3 loops)"| Search["Hybrid Search (app/search.py)"]
    Agent -->|"Read / Write Memory"| PG[("PostgreSQL 16 + pgvector")]
    Search -->|"HNSW Vector + FTS + RRF + SQL Filters"| PG
    Agent -->|"Embeddings & Generation"| Gemini["Gemini API (google-genai)"]
    Search -->|"Query Embedding"| Gemini
    Agent -->|"Pydantic Validation"| Resp["Structured AgentResponse JSON"]
```

---

## Project Structure

```text
Role match/
├── app/
│   ├── agent.py          # Multi-turn Gemini agent, tool dispatch, memory helpers
│   ├── db.py             # Postgres/pgvector connection, embeddings, retry helper
│   ├── main.py           # FastAPI routes (/health, /search, /jobs/{id}, /chat, /sessions/{id})
│   ├── schemas.py        # Pydantic request/response & structured output schemas
│   └── search.py         # Hybrid search (HNSW + FTS + RRF + skill-overlap boost)
├── db/
│   └── schema.sql        # Tables, generated tsvector, HNSW/GIN/B-tree indexes
├── evals/
│   ├── results.json      # Latest saved evaluation output
│   ├── run_evals.py      # Retrieval & Agent E2E evaluation CLI runner
│   └── test_cases.json   # 25 retrieval + 10 agent evaluation cases
├── scripts/
│   └── ingest_jobs.py    # Generates & embeds 500 synthetic job postings
├── tests/
│   └── test_core.py      # Offline unit tests for ranking, merging, retries, tools
├── docker-compose.yml    # Local pgvector/pgvector:pg16 container (port 5433)
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Quick Start

### 1. Prerequisites
- Python 3.11+
- Docker Desktop (for PostgreSQL 16 + `pgvector`)
- A Google Gemini API key

### 2. Configure Environment

```bash
cp .env.example .env
```

Set your `GEMINI_API_KEY` inside `.env`. The default `DATABASE_URL` matches `docker-compose.yml`:

```env
DATABASE_URL=postgresql://rolematch:rolematch_dev@localhost:5433/rolematch
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Start PostgreSQL (`pgvector`)

```bash
docker compose up -d
```

This initializes `db/schema.sql` automatically on first boot and exposes PostgreSQL on port `5433`.

### 4. Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 5. Ingest Job Postings

```bash
python -m scripts.ingest_jobs
```

This generates **500** synthetic job postings (`JOB-0001`–`JOB-0500`) across 15 companies and 7 engineering role templates, embeds them in batches of 50 with automatic `429` retry/backoff, and upserts them idempotently into PostgreSQL.

### 6. Run the API Server

```bash
uvicorn app.main:app --reload
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

---

## API Usage

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

### Direct Hybrid Search (No LLM Call)

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "LLM agent tool use Python pgvector",
    "work_mode": "remote",
    "role_type": "internship",
    "min_stipend": 50000,
    "user_skills": ["Python", "FastAPI", "pgvector"],
    "limit": 5,
    "mode": "hybrid"
  }'
```

### Fetch Job Details

```bash
curl http://127.0.0.1:8000/jobs/1
```

### Chat (New Session)

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "I know Python, FastAPI, and pgvector. Find me remote AI internships paying at least 50000."
  }'
```

### Chat (Continue Session)

Pass the returned `session_id` on follow-up turns so RoleMatch retains your saved `user_profile` and recent message history (last 8 messages):

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "<uuid-from-previous-response>",
    "message": "Now show me full-time backend roles in Bengaluru instead."
  }'
```

### Inspect Session History

```bash
curl http://127.0.0.1:8000/sessions/<uuid>
```

Invalid UUIDs return HTTP `422`; unknown sessions return HTTP `404`.

---

## Evaluation & Benchmarks

Run the evaluation harness against a running database:

```bash
# Run both retrieval (25 queries) and agent E2E (10 queries)
python -m evals.run_evals --mode all

# Run only retrieval benchmarking and tune skill-overlap boost
python -m evals.run_evals --mode retrieval --skill-boost 0.003

# Run only end-to-end agent benchmarking
python -m evals.run_evals --mode agent --pace 6
```

### Saved Baseline Results (`evals/results.json`)

> **Note:** The numbers below are the **pre-refactor baseline** recorded on the 500 synthetic job postings before switching FTS to OR-expanded `ts_rank`, lowering the skill-overlap boost from `0.015` → `0.003`, and adding API retry backoff. Re-run `python -m evals.run_evals --mode all` after starting Docker/Postgres to refresh `evals/results.json`.

| Retrieval Mode (25 Queries) | Hit@5 (Recall@5) | Precision@5 | MRR@5 |
| :--- | :---: | :---: | :---: |
| Vector-Only (`pgvector` HNSW) | 96.0% | 75.2% | 0.96 |
| Hybrid (RRF + Skill Boost) | 96.0% | 64.8% | 0.96 |

| Agent Metric (10 E2E Queries) | Baseline Result |
| :--- | :---: |
| Structured Output Validity (Pydantic) | 60.0% |
| Tool-Call Accuracy | 60.0% |
| Zero-Hallucination Job ID Grounding | 60.0% |
| LLM-as-a-Judge Grounding Score *(completed runs)* | 5.0 / 5.0 |

*(In the baseline run, 4/10 agent queries failed before completion; `evals/run_evals.py` now records explicit `completed_cases`, `failed_cases`, and `errors` alongside retry logic.)*

---

## Unit Tests

Run the offline unit tests (no database or API key required):

```bash
python -m unittest discover -s tests -v
```
