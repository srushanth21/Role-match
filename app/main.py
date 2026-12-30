from uuid import UUID
from fastapi import FastAPI, HTTPException, Path
from app.schemas import ChatRequest, ChatResponse, JobResult, SearchRequest, SearchResponse
from app.agent import get_job_details_from_db, run_agent_turn
from app.search import search_jobs
from app.db import get_db_conn

app = FastAPI(
    title="RoleMatch — AI Career & Semantic Search Agent",
    version="1.1.0",
)


@app.get("/health")
def health():
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS active_jobs FROM jobs WHERE is_active = TRUE;")
            count = cur.fetchone()["active_jobs"]
    return {"status": "ok", "active_jobs": count}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    """Run hybrid or vector-only job search directly without invoking the LLM agent."""
    try:
        results = search_jobs(
            query=req.query,
            location=req.location,
            work_mode=req.work_mode,
            role_type=req.role_type,
            min_stipend=req.min_stipend,
            user_skills=req.user_skills,
            limit=req.limit,
            mode=req.mode,
        )
        return {
            "query": req.query,
            "mode": req.mode,
            "count": len(results),
            "results": results,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/jobs/{job_id}", response_model=JobResult)
def get_job(job_id: int = Path(..., ge=1)):
    job = get_job_details_from_db(job_id)
    if "error" in job:
        raise HTTPException(status_code=404, detail=job["error"])
    return job


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        return run_agent_turn(user_message=req.message, session_id=req.session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}")
def get_session(session_id: UUID):
    session_key = str(session_id)
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT session_id::text, user_profile, created_at FROM conversations WHERE session_id = %s;",
                (session_key,),
            )
            conv = cur.fetchone()
            if not conv:
                raise HTTPException(status_code=404, detail="Session not found")

            cur.execute(
                "SELECT role, content, tool_calls, created_at FROM messages WHERE session_id = %s ORDER BY created_at;",
                (session_key,),
            )
            msgs = cur.fetchall()
    return {"conversation": conv, "messages": msgs}