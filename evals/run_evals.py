import argparse
import json
import time
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field
from google.genai import types
from app.db import call_with_retry, get_db_conn, get_genai_client
from app.search import DEFAULT_SKILL_BOOST_WEIGHT, search_jobs
from app.agent import run_agent_turn, CHAT_MODEL

# 25 Retrieval Test Cases (exact company/tech keywords + semantic intent + skill overlap)
RETRIEVAL_CASES = [
    {"query": "Elip LLM agent tool use", "expected_company": "Elip", "expected_role": "AI / LLM Engineer", "skills": ["Python", "LLMs", "FastAPI"]},
    {"query": "Sarvam AI voice LLM engineering", "expected_company": "Sarvam AI", "expected_role": "AI / LLM Engineer", "skills": ["Python", "LLMs", "Pydantic"]},
    {"query": "Composio tool-calling AI agents", "expected_company": "Composio", "expected_role": "AI / LLM Engineer", "skills": ["Python", "Tool Use", "FastAPI"]},
    {"query": "Krutrim computer vision PyTorch OCR", "expected_company": "Krutrim", "expected_role": "Computer Vision & ML Engineer", "skills": ["PyTorch", "OCR", "OpenCV"]},
    {"query": "Hasura PostgreSQL GraphQL backend", "expected_company": "Hasura", "expected_role": "Backend Software Engineer", "skills": ["PostgreSQL", "SQL", "Python"]},
    {"query": "Razorpay Redis backend microservices", "expected_company": "Razorpay", "expected_role": "Backend Software Engineer", "skills": ["Redis", "PostgreSQL", "Docker"]},
    {"query": "Postman REST APIs full stack Node.js", "expected_company": "Postman", "expected_role": "Full-Stack Software Engineer", "skills": ["Node.js", "React", "REST APIs"]},
    {"query": "Zepto distributed systems gRPC Kubernetes", "expected_company": "Zepto", "expected_role": "Distributed Systems Engineer", "skills": ["gRPC", "Docker", "Kubernetes"]},
    {"query": "Swiggy hybrid semantic search pgvector ranking", "expected_company": "Swiggy", "expected_role": "Search & Recommendations Engineer", "skills": ["pgvector", "Embeddings", "Ranking"]},
    {"query": "Groww Kafka Airflow ETL data pipeline", "expected_company": "Groww", "expected_role": "Data & Platform Engineer", "skills": ["Kafka", "Airflow", "SQL"]},
    {"query": "CRED React TypeScript MongoDB", "expected_company": "CRED", "expected_role": "Full-Stack Software Engineer", "skills": ["React", "TypeScript", "MongoDB"]},
    {"query": "Atlassian fault-tolerant gRPC storage", "expected_company": "Atlassian", "expected_role": "Distributed Systems Engineer", "skills": ["gRPC", "Go", "Linux"]},
    {"query": "BrowserStack Vision Transformers Hugging Face", "expected_company": "BrowserStack", "expected_role": "Computer Vision & ML Engineer", "skills": ["Vision Transformers", "Hugging Face", "PyTorch"]},
    {"query": "Neysa pgvector BM25 Reciprocal Rank Fusion", "expected_company": "Neysa", "expected_role": "Search & Recommendations Engineer", "skills": ["pgvector", "Elasticsearch", "Python"]},
    {"query": "Sprinto AWS Airflow PostgreSQL analytics", "expected_company": "Sprinto", "expected_role": "Data & Platform Engineer", "skills": ["AWS", "Airflow", "PostgreSQL"]},
    {"query": "remote Python FastAPI pgvector LLM internship", "work_mode": "remote", "role_type": "internship", "expected_role": "AI / LLM Engineer", "skills": ["Python", "FastAPI", "pgvector"]},
    {"query": "remote distributed systems gRPC Go", "work_mode": "remote", "expected_role": "Distributed Systems Engineer", "skills": ["gRPC", "Go", "Docker"]},
    {"query": "Bengaluru full stack React Node.js Express", "location": "Bengaluru", "expected_role": "Full-Stack Software Engineer", "skills": ["React", "Node.js", "Express.js"]},
    {"query": "Gurugram backend PostgreSQL Redis SQL", "location": "Gurugram", "expected_role": "Backend Software Engineer", "skills": ["PostgreSQL", "Redis", "SQL"]},
    {"query": "Hyderabad computer vision OpenCV OCR", "location": "Hyderabad", "expected_role": "Computer Vision & ML Engineer", "skills": ["OpenCV", "OCR", "PyTorch"]},
    {"query": "high paying search recommendations Elasticsearch", "min_stipend": 60000, "expected_role": "Search & Recommendations Engineer", "skills": ["Elasticsearch", "Ranking", "pgvector"]},
    {"query": "new grad data engineering Kafka AWS", "role_type": "full_time", "expected_role": "Data & Platform Engineer", "skills": ["Kafka", "AWS", "SQL"]},
    {"query": "internship Prompt Engineering Pydantic structured outputs", "role_type": "internship", "expected_role": "AI / LLM Engineer", "skills": ["Prompt Engineering", "Pydantic", "LLMs"]},
    {"query": "Bengaluru backend internship Docker FastAPI", "location": "Bengaluru", "role_type": "internship", "expected_role": "Backend Software Engineer", "skills": ["Docker", "FastAPI", "PostgreSQL"]},
    {"query": "remote computer vision Vision Transformers", "work_mode": "remote", "expected_role": "Computer Vision & ML Engineer", "skills": ["Vision Transformers", "PyTorch", "Docker"]},
]

# 10 End-to-End Agent Test Cases
AGENT_CASES = [
    {"message": "I know Python, FastAPI, and pgvector. Find me remote AI internships paying at least 50000.", "expected_tools": ["update_user_profile", "search_jobs"]},
    {"message": "Find me backend engineering roles in Bengaluru using PostgreSQL and Redis.", "expected_tools": ["search_jobs"]},
    {"message": "I'm skilled in React, Node.js, and MongoDB. Show me full-stack internships.", "expected_tools": ["update_user_profile", "search_jobs"]},
    {"message": "Are there any distributed systems jobs working with gRPC and Docker?", "expected_tools": ["search_jobs"]},
    {"message": "My skills are PyTorch, OpenCV, and OCR. I prefer remote computer vision roles.", "expected_tools": ["update_user_profile", "search_jobs"]},
    {"message": "Show me search and recommendations roles paying over 75000.", "expected_tools": ["search_jobs"]},
    {"message": "I want full-time data engineering roles with Kafka and SQL.", "expected_tools": ["search_jobs"]},
    {"message": "Remember that I prefer Gurugram and know Python and SQL. Any backend roles?", "expected_tools": ["update_user_profile", "search_jobs"]},
    {"message": "Find me LLM engineer roles at Elip or Sarvam AI.", "expected_tools": ["search_jobs"]},
    {"message": "I know Go, Kubernetes, and Linux. Find me remote distributed systems roles.", "expected_tools": ["update_user_profile", "search_jobs"]},
]


class JudgeScore(BaseModel):
    grounding_score: int = Field(..., ge=1, le=5, description="1-5 score on whether match_reasons accurately cite real JD facts without hallucination")
    rationale: str


def is_relevant(job: dict, case: dict) -> bool:
    role_match = case["expected_role"].lower() in job["title"].lower()
    if "expected_company" in case:
        return role_match and job["company"].lower() == case["expected_company"].lower()
    return role_match


def eval_retrieval(skill_boost_weight: float = DEFAULT_SKILL_BOOST_WEIGHT) -> dict:
    print(f"Running Retrieval Benchmark ({len(RETRIEVAL_CASES)} queries: vector_only vs hybrid, skill_boost={skill_boost_weight})...")
    metrics = {
        "vector_only": {"hits": 0, "p5_sum": 0.0, "mrr_sum": 0.0},
        "hybrid": {"hits": 0, "p5_sum": 0.0, "mrr_sum": 0.0},
    }

    for i, case in enumerate(RETRIEVAL_CASES, 1):
        for mode in ("vector_only", "hybrid"):
            results = search_jobs(
                query=case["query"],
                location=case.get("location"),
                work_mode=case.get("work_mode"),
                role_type=case.get("role_type"),
                min_stipend=case.get("min_stipend"),
                user_skills=case.get("skills") if mode == "hybrid" else None,
                limit=5,
                mode=mode,
                skill_boost_weight=skill_boost_weight,
            )
            rel_flags = [is_relevant(r, case) for r in results]
            if any(rel_flags):
                metrics[mode]["hits"] += 1
                first_idx = rel_flags.index(True) + 1
                metrics[mode]["mrr_sum"] += 1.0 / first_idx
            metrics[mode]["p5_sum"] += sum(rel_flags) / 5.0

        time.sleep(0.5)  # Gentle pacing for embedding free tier
        if i % 5 == 0:
            print(f"  Completed {i}/{len(RETRIEVAL_CASES)} retrieval queries...")

    n = len(RETRIEVAL_CASES)
    summary = {}
    for mode in ("vector_only", "hybrid"):
        summary[mode] = {
            "hit_at_5": round(100.0 * metrics[mode]["hits"] / n, 1),
            "precision_at_5": round(100.0 * metrics[mode]["p5_sum"] / n, 1),
            "mrr_at_5": round(metrics[mode]["mrr_sum"] / n, 3),
        }
    return summary


def judge_grounding(user_msg: str, agent_resp_dict: dict) -> int:
    client = get_genai_client()
    prompt = (
        f"User Query: {user_msg}\n"
        f"Agent Response JSON: {json.dumps(agent_resp_dict, default=str)}\n"
        "Rate 1-5 on whether the recommendations and match_reasons are concrete, relevant to the query, and free of obvious hallucinations."
    )
    resp = call_with_retry(
        lambda: client.models.generate_content(
            model=CHAT_MODEL,
            contents=[types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=JudgeScore,
                temperature=0.0,
            ),
        )
    )
    if not resp.text:
        raise RuntimeError("Judge model returned empty response.")
    return JudgeScore.model_validate_json(resp.text).grounding_score


def eval_agent(pace_seconds: float = 6.0) -> dict:
    print(f"\nRunning Agent E2E Benchmark ({len(AGENT_CASES)} queries)...")
    valid_json = 0
    tool_hits = 0
    grounded_ids = 0
    judge_scores = []
    errors = []

    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM jobs WHERE is_active = TRUE;")
            valid_db_ids = {r["id"] for r in cur.fetchall()}

    for i, case in enumerate(AGENT_CASES, 1):
        try:
            out = run_agent_turn(user_message=case["message"])
            valid_json += 1

            called_tools = {tc["tool"] for tc in out["tool_calls_made"]}
            if all(t in called_tools for t in case["expected_tools"]):
                tool_hits += 1

            recs = out["response"].recommendations
            if all(r.job_id in valid_db_ids for r in recs):
                grounded_ids += 1

            score = judge_grounding(case["message"], out["response"].model_dump())
            judge_scores.append(score)
            print(f"  [{i}/{len(AGENT_CASES)}] tools={list(called_tools)} | recs={len(recs)} | judge={score}/5")
        except Exception as e:
            errors.append({"case_index": i, "message": case["message"], "error": str(e)})
            print(f"  [{i}/{len(AGENT_CASES)}] ERROR: {e}")

        time.sleep(pace_seconds)  # Stay safely within free-tier RPM

    n = len(AGENT_CASES)
    return {
        "total_cases": n,
        "completed_cases": valid_json,
        "failed_cases": len(errors),
        "structured_output_validity": round(100.0 * valid_json / n, 1),
        "tool_call_accuracy": round(100.0 * tool_hits / n, 1),
        "zero_hallucination_id_rate": round(100.0 * grounded_ids / n, 1),
        "avg_judge_score": round(sum(judge_scores) / max(len(judge_scores), 1), 2),
        "errors": errors,
    }


def print_summary(ret: Optional[dict], ag: Optional[dict]):
    print("\n================ EVAL SUMMARY (README TABLE) ================\n")
    if ret:
        print("| Retrieval Mode | Hit@5 (Recall@5) | Precision@5 | MRR@5 |")
        print("| :--- | :---: | :---: | :---: |")
        print(f"| Vector-Only (`pgvector` HNSW) | {ret['vector_only']['hit_at_5']}% | {ret['vector_only']['precision_at_5']}% | {ret['vector_only']['mrr_at_5']} |")
        print(f"| **Hybrid (RRF + Skill Boost)** | **{ret['hybrid']['hit_at_5']}%** | **{ret['hybrid']['precision_at_5']}%** | **{ret['hybrid']['mrr_at_5']}** |")

    if ag:
        print(f"\n| Agent Metric ({ag['total_cases']} E2E Queries; {ag['completed_cases']} completed) | Result |")
        print("| :--- | :---: |")
        print(f"| Structured Output Validity (Pydantic) | {ag['structured_output_validity']}% |")
        print(f"| Tool-Call Accuracy | {ag['tool_call_accuracy']}% |")
        print(f"| Zero-Hallucination Job ID Grounding | {ag['zero_hallucination_id_rate']}% |")
        print(f"| LLM-as-a-Judge Grounding Score (completed runs) | {ag['avg_judge_score']} / 5.0 |")
        if ag["failed_cases"]:
            print(f"| Failed Runs | {ag['failed_cases']} |")


def main():
    parser = argparse.ArgumentParser(description="Run RoleMatch retrieval and agent evaluations.")
    parser.add_argument("--mode", choices=("all", "retrieval", "agent"), default="all")
    parser.add_argument("--skill-boost", type=float, default=DEFAULT_SKILL_BOOST_WEIGHT)
    parser.add_argument("--pace", type=float, default=6.0, help="Seconds to sleep between agent cases.")
    parser.add_argument("--output", default="evals/results.json")
    args = parser.parse_args()

    out_path = Path(args.output)
    report = {}
    if out_path.exists():
        try:
            report = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}

    ret = eval_retrieval(skill_boost_weight=args.skill_boost) if args.mode in ("all", "retrieval") else None
    ag = eval_agent(pace_seconds=args.pace) if args.mode in ("all", "agent") else None

    if ret is not None:
        report["retrieval"] = ret
    if ag is not None:
        report["agent"] = ag

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print_summary(ret, ag)
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()