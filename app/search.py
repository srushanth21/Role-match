from typing import Optional
from app.db import get_db_conn, embed_query

DEFAULT_RRF_K = 60
DEFAULT_VEC_WEIGHT = 1.0
DEFAULT_FTS_WEIGHT = 1.0
# Kept smaller than a rank-1 RRF term (1/61 ~= 0.0164) so skill overlap
# re-ranks close candidates without overriding strong semantic/keyword matches.
DEFAULT_SKILL_BOOST_WEIGHT = 0.003


def apply_skill_boost(
    rows: list[dict],
    user_skills: Optional[list[str]],
    boost_weight: float = DEFAULT_SKILL_BOOST_WEIGHT,
) -> list[dict]:
    """Re-rank hybrid candidates with a bounded skill-overlap tie-breaker."""
    normalized_user_skills = {s.strip().lower() for s in (user_skills or []) if s and s.strip()}

    for r in rows:
        base_score = float(r.get("score", 0.0))
        if "vec_sim" in r and r["vec_sim"] is not None:
            r["vec_sim"] = round(float(r["vec_sim"]), 5)

        if normalized_user_skills:
            job_skills = {s.strip().lower() for s in (r.get("skills") or []) if s and s.strip()}
            overlap = len(job_skills.intersection(normalized_user_skills))
            overlap_ratio = overlap / max(len(job_skills), 1)
            r["score"] = round(base_score + boost_weight * overlap_ratio, 5)
        else:
            r["score"] = round(base_score, 5)

    rows.sort(key=lambda x: (x["score"], float(x.get("vec_sim", 0.0))), reverse=True)
    return rows


def search_jobs(
    query: str,
    location: Optional[str] = None,
    work_mode: Optional[str] = None,
    role_type: Optional[str] = None,
    min_stipend: Optional[int] = None,
    user_skills: Optional[list[str]] = None,
    limit: int = 5,
    mode: str = "hybrid",  # "hybrid" or "vector_only"
    rrf_k: int = DEFAULT_RRF_K,
    vec_weight: float = DEFAULT_VEC_WEIGHT,
    fts_weight: float = DEFAULT_FTS_WEIGHT,
    skill_boost_weight: float = DEFAULT_SKILL_BOOST_WEIGHT,
) -> list[dict]:
    """
    Hybrid semantic search combining:
      1. Hard relational SQL filters (is_active, location, work_mode, role_type, min_stipend)
      2. Dense vector similarity (pgvector cosine distance via HNSW)
      3. Full-text search (PostgreSQL length-normalized ts_rank over OR-expanded terms)
      4. Weighted Reciprocal Rank Fusion (RRF) + bounded skill-overlap re-ranking
    """
    if mode not in ("hybrid", "vector_only"):
        raise ValueError(f"Unsupported search mode: {mode!r}. Expected 'hybrid' or 'vector_only'.")

    query_emb = embed_query(query)

    where_clauses = ["is_active = TRUE"]
    params: dict = {
        "query_emb": query_emb,
        "query_text": query,
        "limit": limit,
        "candidate_k": max(limit * 6, 30),
        "rrf_k": rrf_k,
        "vec_weight": vec_weight,
        "fts_weight": fts_weight,
    }

    if location:
        where_clauses.append("LOWER(location) = LOWER(%(location)s)")
        params["location"] = location.strip()
    if work_mode:
        where_clauses.append("work_mode = %(work_mode)s")
        params["work_mode"] = work_mode.strip().lower()
    if role_type:
        where_clauses.append("role_type = %(role_type)s")
        params["role_type"] = role_type.strip().lower()
    if min_stipend is not None and min_stipend > 0:
        where_clauses.append("min_stipend >= %(min_stipend)s")
        params["min_stipend"] = min_stipend

    where_sql = " AND ".join(where_clauses)

    if mode == "vector_only":
        sql = f"""
            SELECT
                id, external_id, title, company, location, work_mode,
                role_type, min_stipend, skills, description,
                (1 - (embedding <=> %(query_emb)s::vector)) AS score
            FROM jobs
            WHERE {where_sql}
            ORDER BY embedding <=> %(query_emb)s::vector
            LIMIT %(limit)s;
        """
    else:
        sql = f"""
            WITH filtered AS (
                SELECT * FROM jobs WHERE {where_sql}
            ),
            fts_query AS (
                SELECT NULLIF(
                    regexp_replace(plainto_tsquery('english', %(query_text)s)::text, '\\s*&\\s*', ' | ', 'g'),
                    ''
                )::tsquery AS q
            ),
            vec_ranked AS (
                SELECT
                    id,
                    ROW_NUMBER() OVER (ORDER BY embedding <=> %(query_emb)s::vector) AS vec_rank,
                    (1 - (embedding <=> %(query_emb)s::vector)) AS vec_sim
                FROM filtered
                ORDER BY embedding <=> %(query_emb)s::vector
                LIMIT %(candidate_k)s
            ),
            fts_ranked AS (
                SELECT
                    f.id,
                    ROW_NUMBER() OVER (
                        ORDER BY ts_rank(f.fts_doc, fq.q, 1) DESC, f.id ASC
                    ) AS fts_rank
                FROM filtered f
                CROSS JOIN fts_query fq
                WHERE fq.q IS NOT NULL AND f.fts_doc @@ fq.q
                LIMIT %(candidate_k)s
            ),
            fused AS (
                SELECT
                    COALESCE(v.id, f.id) AS id,
                    COALESCE(%(vec_weight)s / (%(rrf_k)s + v.vec_rank), 0.0) +
                    COALESCE(%(fts_weight)s / (%(rrf_k)s + f.fts_rank), 0.0) AS rrf_score,
                    COALESCE(v.vec_sim, 0.0) AS vec_sim
                FROM vec_ranked v
                FULL OUTER JOIN fts_ranked f ON v.id = f.id
            )
            SELECT
                j.id, j.external_id, j.title, j.company, j.location, j.work_mode,
                j.role_type, j.min_stipend, j.skills, j.description,
                fused.rrf_score AS score,
                fused.vec_sim
            FROM fused
            JOIN jobs j ON j.id = fused.id
            ORDER BY fused.rrf_score DESC, fused.vec_sim DESC
            LIMIT %(candidate_k)s;
        """

    with get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    if mode == "hybrid":
        rows = apply_skill_boost(rows, user_skills, boost_weight=skill_boost_weight)
    else:
        for r in rows:
            r["score"] = round(float(r["score"]), 5)

    return rows[:limit]