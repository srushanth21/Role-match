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

DEFAULT_CASES_PATH = Path("evals/test_cases.json")


def load_test_cases(cases_path: Path = DEFAULT_CASES_PATH) -> tuple[list[dict], list[dict]]:
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    retrieval_cases = data.get("retrieval_cases", [])
    agent_cases = data.get("agent_cases", [])
    if not retrieval_cases or not agent_cases:
        raise ValueError(f"{cases_path} must contain non-empty 'retrieval_cases' and 'agent_cases' lists.")
    return retrieval_cases, agent_cases


class JudgeScore(BaseModel):
    grounding_score: int = Field(..., ge=1, le=5, description="1-5 score on whether match_reasons accurately cite real JD facts without hallucination")
    rationale: str


def is_relevant(job: dict, case: dict) -> bool:
    role_match = case["expected_role"].lower() in job["title"].lower()
    if "expected_company" in case:
        return role_match and job["company"].lower() == case["expected_company"].lower()
    return role_match


def eval_retrieval(
    retrieval_cases: list[dict],
    skill_boost_weight: float = DEFAULT_SKILL_BOOST_WEIGHT,
) -> dict:
    print(f"Running Retrieval Benchmark ({len(retrieval_cases)} queries: vector_only vs hybrid, skill_boost={skill_boost_weight})...")
    metrics = {
        "vector_only": {"hits": 0, "p5_sum": 0.0, "mrr_sum": 0.0},
        "hybrid": {"hits": 0, "p5_sum": 0.0, "mrr_sum": 0.0},
    }

    for i, case in enumerate(retrieval_cases, 1):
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
            print(f"  Completed {i}/{len(retrieval_cases)} retrieval queries...")

    n = len(retrieval_cases)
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


def eval_agent(agent_cases: list[dict], pace_seconds: float = 6.0) -> dict:
    print(f"\nRunning Agent E2E Benchmark ({len(agent_cases)} queries)...")
    valid_json = 0
    tool_hits = 0
    grounded_ids = 0
    judge_scores = []
    errors = []

    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM jobs WHERE is_active = TRUE;")
            valid_db_ids = {r["id"] for r in cur.fetchall()}

    for i, case in enumerate(agent_cases, 1):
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
            print(f"  [{i}/{len(agent_cases)}] tools={list(called_tools)} | recs={len(recs)} | judge={score}/5")
        except Exception as e:
            errors.append({"case_index": i, "message": case["message"], "error": str(e)})
            print(f"  [{i}/{len(agent_cases)}] ERROR: {e}")

        time.sleep(pace_seconds)  # Stay safely within free-tier RPM

    n = len(agent_cases)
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
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH), help="Path to JSON evaluation cases.")
    parser.add_argument("--skill-boost", type=float, default=DEFAULT_SKILL_BOOST_WEIGHT)
    parser.add_argument("--pace", type=float, default=6.0, help="Seconds to sleep between agent cases.")
    parser.add_argument("--output", default="evals/results.json")
    args = parser.parse_args()

    retrieval_cases, agent_cases = load_test_cases(Path(args.cases))

    out_path = Path(args.output)
    report = {}
    if out_path.exists():
        try:
            report = json.loads(out_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}

    ret = eval_retrieval(retrieval_cases, skill_boost_weight=args.skill_boost) if args.mode in ("all", "retrieval") else None
    ag = eval_agent(agent_cases, pace_seconds=args.pace) if args.mode in ("all", "agent") else None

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