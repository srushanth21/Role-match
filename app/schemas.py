from typing import Optional
from pydantic import BaseModel, Field


class RecommendedJob(BaseModel):
    job_id: int = Field(..., description="The database ID of the recommended job")
    external_id: str = Field(..., description="External job ID, e.g., JOB-0042")
    title: str
    company: str
    location: str
    work_mode: str
    min_stipend: int
    match_reasons: list[str] = Field(
        ..., description="2-3 concrete reasons this job fits the user, citing actual JD details"
    )
    missing_skills: list[str] = Field(
        default_factory=list, description="Required skills from the JD not yet in the user's profile"
    )


class AgentResponse(BaseModel):
    reply: str = Field(..., description="Concise, helpful conversational reply to the user")
    recommendations: list[RecommendedJob] = Field(
        default_factory=list, description="Ranked list of matching jobs (empty if none requested)"
    )
    follow_up_question: Optional[str] = Field(
        None, description="One targeted follow-up question to narrow down preferences"
    )


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str


class ChatResponse(BaseModel):
    session_id: str
    user_profile: dict
    tool_calls_made: list[dict]
    response: AgentResponse