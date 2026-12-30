import json
import sys
import types
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch
from pydantic import ValidationError


def _ensure_optional_stubs():
    """Allow offline unit tests to run even when DB/API packages are not installed."""
    if "psycopg" not in sys.modules:
        psycopg_mod = types.ModuleType("psycopg")
        psycopg_mod.connect = MagicMock()
        psycopg_rows = types.ModuleType("psycopg.rows")
        psycopg_rows.dict_row = object()
        sys.modules["psycopg"] = psycopg_mod
        sys.modules["psycopg.rows"] = psycopg_rows

    if "pgvector" not in sys.modules:
        pgvector_mod = types.ModuleType("pgvector")
        pgvector_psycopg = types.ModuleType("pgvector.psycopg")
        pgvector_psycopg.register_vector = MagicMock()
        sys.modules["pgvector"] = pgvector_mod
        sys.modules["pgvector.psycopg"] = pgvector_psycopg

    if "dotenv" not in sys.modules:
        dotenv_mod = types.ModuleType("dotenv")
        dotenv_mod.load_dotenv = MagicMock()
        sys.modules["dotenv"] = dotenv_mod

    if "google.genai" not in sys.modules:
        google_mod = sys.modules.setdefault("google", types.ModuleType("google"))
        genai_mod = types.ModuleType("google.genai")
        genai_types = types.ModuleType("google.genai.types")
        genai_errors = types.ModuleType("google.genai.errors")

        class _DummyAPIError(Exception):
            def __init__(self, code=None, message="api error"):
                super().__init__(message)
                self.code = code

        class _DummySchemaObj:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        genai_errors.APIError = _DummyAPIError
        genai_mod.Client = MagicMock()
        genai_mod.types = genai_types
        genai_types.Tool = _DummySchemaObj
        genai_types.FunctionDeclaration = _DummySchemaObj
        genai_types.Schema = _DummySchemaObj
        genai_types.Type = types.SimpleNamespace(
            OBJECT="OBJECT",
            STRING="STRING",
            INTEGER="INTEGER",
            ARRAY="ARRAY",
        )
        google_mod.genai = genai_mod
        sys.modules["google.genai"] = genai_mod
        sys.modules["google.genai.types"] = genai_types
        sys.modules["google.genai.errors"] = genai_errors


_ensure_optional_stubs()

from google.genai.errors import APIError  # noqa: E402
from app import agent, db, schemas, search  # noqa: E402


class TestSearchRanking(unittest.TestCase):
    def test_skill_boost_breaks_ties_without_overriding_strong_rrf_lead(self):
        rows = [
            {
                "id": 1,
                "score": Decimal("0.03200"),  # Strong vector + FTS rank-1 match
                "vec_sim": Decimal("0.88000"),
                "skills": ["Java", "Spring", "AWS"],
            },
            {
                "id": 2,
                "score": Decimal("0.01500"),  # Weak single-channel match
                "vec_sim": Decimal("0.55000"),
                "skills": ["Python", "FastAPI", "pgvector"],
            },
            {
                "id": 3,
                "score": Decimal("0.03150"),  # Close to #1, full skill overlap
                "vec_sim": Decimal("0.84000"),
                "skills": ["Python", "FastAPI", "pgvector"],
            },
        ]

        ranked = search.apply_skill_boost(
            rows,
            user_skills=["python", "FASTAPI", "pgvector"],
            boost_weight=search.DEFAULT_SKILL_BOOST_WEIGHT,
        )

        # #3 (0.0315 + 0.003 = 0.0345) should overtake #1 (0.0320)
        # while #2 (0.015 + 0.003 = 0.0180) must NOT overtake #1.
        self.assertEqual([r["id"] for r in ranked], [3, 1, 2])
        self.assertIsInstance(ranked[0]["score"], float)
        self.assertIsInstance(ranked[0]["vec_sim"], float)

    def test_invalid_search_mode_raises_value_error(self):
        with self.assertRaises(ValueError):
            search.search_jobs("python backend", mode="bm25_only")

    def test_search_jobs_hybrid_passes_sanitized_params_and_limits_results(self):
        fake_rows = [
            {"id": i, "score": Decimal("0.020") - Decimal(i) * Decimal("0.001"), "vec_sim": Decimal("0.8"), "skills": ["Python"]}
            for i in range(6)
        ]
        mock_cur = MagicMock()
        mock_cur.fetchall.return_value = fake_rows
        mock_conn = MagicMock()
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.cursor.return_value.__enter__.return_value = mock_cur

        with patch.object(search, "embed_query", return_value=[0.1] * 768), \
             patch.object(search, "get_db_conn", return_value=mock_conn):
            results = search.search_jobs(
                query="Elip LLM agent",
                location="  Bengaluru ",
                work_mode=" REMOTE ",
                role_type=" INTERNSHIP ",
                min_stipend=50000,
                user_skills=["Python"],
                limit=3,
                mode="hybrid",
            )

        self.assertEqual(len(results), 3)
        executed_sql, executed_params = mock_cur.execute.call_args[0]
        self.assertIn("plainto_tsquery('english'", executed_sql)
        self.assertIn("ts_rank(", executed_sql)
        self.assertEqual(executed_params["location"], "Bengaluru")
        self.assertEqual(executed_params["work_mode"], "remote")
        self.assertEqual(executed_params["role_type"], "internship")
        self.assertEqual(executed_params["min_stipend"], 50000)


class TestAgentHelpers(unittest.TestCase):
    def test_merge_unique_ci_preserves_order_and_deduplicates(self):
        merged = agent._merge_unique_ci(
            ["Python", " Bengaluru "],
            ["python", "FastAPI", "bengaluru", "   ", "pgvector"],
        )
        self.assertEqual(merged, ["Python", "Bengaluru", "FastAPI", "pgvector"])

    def test_execute_tool_filters_unexpected_profile_kwargs(self):
        with patch.object(agent, "update_profile_in_db", return_value={"skills": ["Python"]}) as mock_update:
            result, updated, ctx = agent._execute_tool(
                "update_user_profile",
                {"skills": ["Python"], "hallucinated_key": "ignored"},
                "session-1",
                {"skills": []},
                "I know Python",
            )
        mock_update.assert_called_once_with(
            "session-1",
            skills=["Python"],
            preferred_locations=None,
            work_mode=None,
            min_stipend=None,
            role_type=None,
        )
        self.assertEqual(result["status"], "updated")
        self.assertEqual(updated, {"skills": ["Python"]})
        self.assertIsNone(ctx)

    def test_execute_tool_rejects_invalid_job_id(self):
        result, _, ctx = agent._execute_tool(
            "get_job_details",
            {"job_id": "not-a-number"},
            "session-1",
            {},
            "show details",
        )
        self.assertIn("error", result)
        self.assertIsNone(ctx)


class TestRetryAndSchemas(unittest.TestCase):
    def test_call_with_retry_retries_transient_429(self):
        attempts = {"count": 0}

        def flaky():
            attempts["count"] += 1
            if attempts["count"] < 3:
                raise APIError(code=429, message="rate limited")
            return "ok"

        with patch.object(db.time, "sleep") as mock_sleep:
            self.assertEqual(db.call_with_retry(flaky, max_retries=3, base_delay=0.1), "ok")
        self.assertEqual(attempts["count"], 3)
        self.assertEqual(mock_sleep.call_count, 2)

    def test_call_with_retry_does_not_retry_400(self):
        def bad_request():
            raise APIError(code=400, message="invalid argument")

        with patch.object(db.time, "sleep") as mock_sleep:
            with self.assertRaises(APIError):
                db.call_with_retry(bad_request, max_retries=3, base_delay=0.1)
        mock_sleep.assert_not_called()

    def test_agent_response_schema_validation(self):
        payload = {
            "reply": "Found 1 matching role.",
            "recommendations": [
                {
                    "job_id": 12,
                    "external_id": "JOB-0012",
                    "title": "AI / LLM Engineer Intern",
                    "company": "Elip",
                    "location": "Remote",
                    "work_mode": "remote",
                    "min_stipend": 60000,
                    "match_reasons": ["Uses Python, FastAPI, and pgvector."],
                    "missing_skills": ["Pydantic"],
                }
            ],
            "follow_up_question": "Want full-time roles too?",
        }
        parsed = schemas.AgentResponse.model_validate(payload)
        self.assertEqual(parsed.recommendations[0].external_id, "JOB-0012")

    def test_search_request_validation_bounds(self):
        valid = schemas.SearchRequest(query="LLM backend", work_mode="remote", limit=10)
        self.assertEqual(valid.mode, "hybrid")
        with self.assertRaises(ValidationError):
            schemas.SearchRequest(query="", limit=5)
        with self.assertRaises(ValidationError):
            schemas.SearchRequest(query="LLM", limit=100)
        with self.assertRaises(ValidationError):
            schemas.SearchRequest(query="LLM", work_mode="invalid")


class TestGroundingGuardAndEvalSuite(unittest.TestCase):
    def test_extract_retrieved_job_ids_handles_list_dict_and_error(self):
        context = [
            {"tool": "search_jobs", "results": [{"id": 10}, {"id": 22}]},
            {"tool": "get_job_details", "results": {"id": 35, "title": "Backend Engineer"}},
            {"tool": "get_job_details", "results": {"error": "Job ID 99 not found."}},
        ]
        self.assertEqual(agent.extract_retrieved_job_ids(context), {10, 22, 35})

    def test_filter_grounded_recommendations_drops_hallucinated_ids(self):
        rec_valid = schemas.RecommendedJob(
            job_id=10,
            external_id="JOB-0010",
            title="AI / LLM Engineer Intern",
            company="Elip",
            location="Remote",
            work_mode="remote",
            min_stipend=60000,
            match_reasons=["Matches Python and pgvector."],
        )
        rec_hallucinated = rec_valid.model_copy(update={"job_id": 999, "external_id": "JOB-0999"})
        output = schemas.AgentResponse(
            reply="Here are matching roles.",
            recommendations=[rec_valid, rec_hallucinated],
        )
        context = [{"tool": "search_jobs", "results": [{"id": 10}]}]

        filtered, dropped = agent.filter_grounded_recommendations(output, context)
        self.assertEqual(dropped, 1)
        self.assertEqual([r.job_id for r in filtered.recommendations], [10])

    def test_eval_test_cases_json_is_valid_and_populated(self):
        cases_path = Path("evals/test_cases.json")
        data = json.loads(cases_path.read_text(encoding="utf-8"))
        self.assertEqual(len(data["retrieval_cases"]), 25)
        self.assertEqual(len(data["agent_cases"]), 10)
        for case in data["retrieval_cases"]:
            self.assertIn("query", case)
            self.assertIn("expected_role", case)
        for case in data["agent_cases"]:
            self.assertIn("message", case)
            self.assertIn("expected_tools", case)


if __name__ == "__main__":
    unittest.main()
