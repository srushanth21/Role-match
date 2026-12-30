from typing import Literal, Optional
from pydantic import BaseModel, Field

WorkMode = Literal["remote", "onsite", "hybrid"]
RoleType = Literal["internship", "full_time"]
SearchMode = Literal["hybrid", "vector_only"]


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
    message: str = Field(..., min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    session_id: str
    user_profile: dict
    tool_calls_made: list[dict]
    response: AgentResponse


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    location: Optional[str] = None
    work_mode: Optional[WorkMode] = None
    role_type: Optional[RoleType] = None
    min_stipend: Optional[int] = Field(None, ge=0)
    user_skills: list[str] = Field(default_factory=list)
    limit: int = Field(5, ge=1, le=50)
    mode: SearchMode = "hybrid"


class JobResult(BaseModel):
    id: int
    external_id: str
    title: str
    company: str
    location: str
    work_mode: str
    role_type: str
    min_stipend: int
    skills: list[str]
    description: str
    score: Optional[float] = None
    vec_sim: Optional[float] = None


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    count: int
    results: list[JobResult]