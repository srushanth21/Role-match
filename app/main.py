from uuid import UUID
from fastapi import FastAPI, HTTPException
from app.schemas import ChatRequest, ChatResponse
from app.agent import run_agent_turn
from app.db import get_db_conn

app = FastAPI(
    title="RoleMatch — AI Career & Semantic Search Agent",
    version="1.0.0",
)


@app.get("/health")
def health():
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS active_jobs FROM jobs WHERE is_active = TRUE;")
            count = cur.fetchone()["active_jobs"]
    return {"status": "ok", "active_jobs": count}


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