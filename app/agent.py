import json
import logging
from typing import Optional
from google.genai import types
from app.db import call_with_retry, get_db_conn, get_genai_client
from app.search import search_jobs
from app.schemas import AgentResponse

logger = logging.getLogger(__name__)
CHAT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """You are RoleMatch, an AI career agent helping students and early-career engineers find tech internships and new-grad roles.
You have access to tools to:
1. Update the user's persistent profile (skills, preferred locations, work_mode, min_stipend, role_type) whenever they share new preferences.
2. Search the live jobs index using hybrid semantic + SQL search.
3. Fetch full details for a specific job ID.

Rules:
- Always call `update_user_profile` if the user mentions their skills, location, stipend expectations, or role preferences.
- Always call `search_jobs` before recommending jobs. Never invent or hallucinate job IDs, companies, or stipends.
- Use the user's saved profile to fill in filters or `user_skills` automatically when searching.
"""


def _merge_unique_ci(existing_items: list[str], new_items: list[str]) -> list[str]:
    """Merge string lists with case-insensitive deduplication, preserving order."""
    merged: dict[str, str] = {}
    for item in existing_items + new_items:
        cleaned = item.strip() if isinstance(item, str) else ""
        if cleaned:
            key = cleaned.lower()
            if key not in merged:
                merged[key] = cleaned
    return list(merged.values())


# --- Database Helpers for Session & Memory ---

def get_or_create_session(session_id: Optional[str] = None) -> tuple[str, dict]:
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            if session_id:
                cur.execute(
                    "SELECT session_id::text, user_profile FROM conversations WHERE session_id = %s;",
                    (session_id,),
                )
                row = cur.fetchone()
                if row:
                    return row["session_id"], row["user_profile"]

            cur.execute("INSERT INTO conversations DEFAULT VALUES RETURNING session_id::text, user_profile;")
            row = cur.fetchone()
            conn.commit()
            return row["session_id"], row["user_profile"]


def load_recent_messages(session_id: str, limit: int = 8) -> list[dict]:
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT role, content FROM messages
                WHERE session_id = %s AND role IN ('user', 'assistant')
                ORDER BY created_at DESC
                LIMIT %s;
                """,
                (session_id, limit),
            )
            rows = cur.fetchall()
            return list(reversed(rows))


def save_message(session_id: str, role: str, content: str, tool_calls: Optional[list] = None):
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO messages (session_id, role, content, tool_calls)
                VALUES (%s, %s, %s, %s);
                """,
                (session_id, role, content, json.dumps(tool_calls) if tool_calls else None),
            )
            conn.commit()


def update_profile_in_db(
    session_id: str,
    skills: Optional[list[str]] = None,
    preferred_locations: Optional[list[str]] = None,
    work_mode: Optional[str] = None,
    min_stipend: Optional[int] = None,
    role_type: Optional[str] = None,
) -> dict:
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT user_profile FROM conversations WHERE session_id = %s;", (session_id,))
            row = cur.fetchone()
            if not row:
                raise ValueError(f"Conversation session {session_id} not found.")
            profile = dict(row["user_profile"])

            if skills:
                profile["skills"] = _merge_unique_ci(profile.get("skills", []), skills)
            if preferred_locations:
                profile["preferred_locations"] = _merge_unique_ci(
                    profile.get("preferred_locations", []), preferred_locations
                )
            if work_mode:
                profile["work_mode"] = work_mode.strip().lower()
            if min_stipend is not None:
                profile["min_stipend"] = int(min_stipend)
            if role_type:
                profile["role_type"] = role_type.strip().lower()

            cur.execute(
                "UPDATE conversations SET user_profile = %s, updated_at = NOW() WHERE session_id = %s;",
                (json.dumps(profile), session_id),
            )
            conn.commit()
            return profile


def get_job_details_from_db(job_id: int) -> dict:
    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, external_id, title, company, location, work_mode,
                       role_type, min_stipend, skills, description
                FROM jobs WHERE id = %s AND is_active = TRUE;
                """,
                (job_id,),
            )
            row = cur.fetchone()
            return dict(row) if row else {"error": f"Job ID {job_id} not found."}


# --- Tool Declarations for Gemini ---

TOOL_DECLARATIONS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_jobs",
            description="Search the live jobs index using hybrid semantic search + SQL filters.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="Semantic search query, e.g. 'LLM agent backend Python'"),
                    "location": types.Schema(type=types.Type.STRING, description="City name, e.g. 'Bengaluru', 'Gurugram', 'Remote'"),
                    "work_mode": types.Schema(type=types.Type.STRING, description="'remote', 'onsite', or 'hybrid'"),
                    "role_type": types.Schema(type=types.Type.STRING, description="'internship' or 'full_time'"),
                    "min_stipend": types.Schema(type=types.Type.INTEGER, description="Minimum monthly stipend/salary in INR"),
                    "limit": types.Schema(type=types.Type.INTEGER, description="Number of jobs to return (default 5)"),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="update_user_profile",
            description="Save or update the user's skills and job preferences in persistent memory.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "skills": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
                    "preferred_locations": types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)),
                    "work_mode": types.Schema(type=types.Type.STRING, description="'remote', 'onsite', or 'hybrid'"),
                    "min_stipend": types.Schema(type=types.Type.INTEGER),
                    "role_type": types.Schema(type=types.Type.STRING, description="'internship' or 'full_time'"),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="get_job_details",
            description="Fetch the full description and requirements for a specific job ID.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "job_id": types.Schema(type=types.Type.INTEGER, description="Database ID of the job"),
                },
                required=["job_id"],
            ),
        ),
    ]
)


def _execute_tool(fn_name: str, fn_args: dict, session_id: str, user_profile: dict, user_message: str):
    """Execute a single agent tool call safely and return (result, updated_profile, context_entry)."""
    if fn_name == "update_user_profile":
        updated = update_profile_in_db(
            session_id,
            skills=fn_args.get("skills"),
            preferred_locations=fn_args.get("preferred_locations"),
            work_mode=fn_args.get("work_mode"),
            min_stipend=fn_args.get("min_stipend"),
            role_type=fn_args.get("role_type"),
        )
        return {"status": "updated", "user_profile": updated}, updated, None

    if fn_name == "search_jobs":
        result = search_jobs(
            query=fn_args.get("query", user_message),
            location=fn_args.get("location"),
            work_mode=fn_args.get("work_mode"),
            role_type=fn_args.get("role_type"),
            min_stipend=fn_args.get("min_stipend"),
            user_skills=user_profile.get("skills", []),
            limit=fn_args.get("limit", 5),
        )
        return result, user_profile, {"tool": "search_jobs", "results": result}

    if fn_name == "get_job_details":
        try:
            job_id = int(fn_args["job_id"])
        except (KeyError, TypeError, ValueError):
            return {"error": f"Invalid job_id: {fn_args.get('job_id')}"}, user_profile, None
        result = get_job_details_from_db(job_id)
        return result, user_profile, {"tool": "get_job_details", "results": result}

    return {"error": f"Unknown tool: {fn_name}"}, user_profile, None


def extract_retrieved_job_ids(retrieved_context: list[dict]) -> set[int]:
    """Collect valid job IDs returned by retrieval tools during the current turn."""
    job_ids: set[int] = set()
    for entry in retrieved_context:
        results = entry.get("results")
        if isinstance(results, list):
            for row in results:
                if isinstance(row, dict) and "id" in row:
                    job_ids.add(int(row["id"]))
        elif isinstance(results, dict) and "id" in results and "error" not in results:
            job_ids.add(int(results["id"]))
    return job_ids


def filter_grounded_recommendations(
    structured_output: AgentResponse,
    retrieved_context: list[dict],
) -> tuple[AgentResponse, int]:
    """Drop any recommendation whose job_id was not retrieved during this turn."""
    allowed_ids = extract_retrieved_job_ids(retrieved_context)
    grounded = [rec for rec in structured_output.recommendations if rec.job_id in allowed_ids]
    dropped_count = len(structured_output.recommendations) - len(grounded)
    if dropped_count > 0:
        logger.warning(
            "Dropped %d ungrounded recommendation(s) not present in retrieved tool results.",
            dropped_count,
        )
        return structured_output.model_copy(update={"recommendations": grounded}), dropped_count
    return structured_output, 0


# --- Main Agent Runner ---

def run_agent_turn(user_message: str, session_id: Optional[str] = None) -> dict:
    client = get_genai_client()
    session_id, user_profile = get_or_create_session(session_id)
    history = load_recent_messages(session_id)

    save_message(session_id, "user", user_message)

    # Build conversation contents
    contents = []
    for msg in history:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

    user_prompt = (
        f"Current saved user_profile: {json.dumps(user_profile)}\n"
        f"User message: {user_message}"
    )
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)]))

    tool_calls_made = []
    retrieved_context = []

    # Phase 1: Tool-calling loop (max 3 iterations to prevent runaway loops)
    for _ in range(3):
        resp = call_with_retry(
            lambda: client.models.generate_content(
                model=CHAT_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    tools=[TOOL_DECLARATIONS],
                    temperature=0.2,
                ),
            )
        )

        if not resp.function_calls or not resp.candidates:
            break

        contents.append(resp.candidates[0].content)
        tool_response_parts = []

        for fc in resp.function_calls:
            fn_name = fc.name
            fn_args = dict(fc.args) if fc.args else {}
            tool_calls_made.append({"tool": fn_name, "args": fn_args})

            result, user_profile, ctx = _execute_tool(
                fn_name, fn_args, session_id, user_profile, user_message
            )
            if ctx is not None:
                retrieved_context.append(ctx)

            tool_response_parts.append(
                types.Part.from_function_response(name=fn_name, response={"result": result})
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    # Phase 2: Strict Structured Output Synthesis
    synthesis_prompt = (
        f"Synthesize your final response strictly matching the AgentResponse JSON schema.\n"
        f"Saved user_profile: {json.dumps(user_profile)}\n"
        f"Tool results retrieved this turn: {json.dumps(retrieved_context, default=str)}\n"
        f"Rules: Only recommend jobs present in the retrieved tool results. Cite real skills/details from the JD."
    )
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=synthesis_prompt)]))

    final_resp = call_with_retry(
        lambda: client.models.generate_content(
            model=CHAT_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=AgentResponse,
                temperature=0.1,
            ),
        )
    )

    if not final_resp.text:
        raise RuntimeError("Model returned empty structured output response.")

    structured_output = AgentResponse.model_validate_json(final_resp.text)
    structured_output, _ = filter_grounded_recommendations(structured_output, retrieved_context)
    save_message(session_id, "assistant", structured_output.reply, tool_calls=tool_calls_made)

    return {
        "session_id": session_id,
        "user_profile": user_profile,
        "tool_calls_made": tool_calls_made,
        "response": structured_output,
    }