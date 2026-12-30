import random
import time
from app.db import get_db_conn, embed_texts
from google.genai.errors import ClientError

random.seed(42)

COMPANIES = [
    ("Elip", "YC W25 AI career agent startup"),
    ("Razorpay", "fintech payments infrastructure leader"),
    ("Zepto", "10-minute quick-commerce platform"),
    ("Postman", "API collaboration and developer platform"),
    ("Groww", "retail investing and wealth-tech platform"),
    ("Krutrim", "full-stack Indian AI cloud and foundation model lab"),
    ("Sarvam AI", "sovereign voice and LLM startup"),
    ("CRED", "high-trust fintech and rewards ecosystem"),
    ("Atlassian", "enterprise developer collaboration software"),
    ("Swiggy", "hyperlocal food and convenience delivery"),
    ("BrowserStack", "cloud web and mobile testing platform"),
    ("Hasura", "instant GraphQL and data API engine"),
    ("Composio", "tool-calling infrastructure for AI agents"),
    ("Neysa", "AI acceleration cloud platform"),
    ("Sprinto", "automated security compliance SaaS"),
]

ROLE_TEMPLATES = [
    {
        "title": "AI / LLM Engineer",
        "skills": ["Python", "FastAPI", "LLMs", "Prompt Engineering", "Tool Use", "Pydantic", "PostgreSQL", "pgvector"],
        "desc": "Build LLM-powered conversational agents with tool use, context memory, and strict structured outputs. Run hybrid semantic search, retrieval, ranking, and automated LLM evaluation pipelines in production.",
    },
    {
        "title": "Backend Software Engineer",
        "skills": ["Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "REST APIs", "SQL"],
        "desc": "Design relational database schemas, optimize complex SQL queries, and ship low-latency backend microservices with Redis caching and automated integration tests.",
    },
    {
        "title": "Distributed Systems Engineer",
        "skills": ["Python", "Go", "gRPC", "Docker", "Kubernetes", "PostgreSQL", "Linux"],
        "desc": "Architect fault-tolerant distributed storage and messaging services with automated replication, heartbeat failure detection, and high-throughput gRPC communication.",
    },
    {
        "title": "Full-Stack Software Engineer",
        "skills": ["React", "TypeScript", "Node.js", "Express.js", "MongoDB", "Redis", "REST APIs"],
        "desc": "Build end-to-end product features across React frontends and Node.js APIs. Improve page performance, manage state cleanly, and maintain high test coverage.",
    },
    {
        "title": "Computer Vision & ML Engineer",
        "skills": ["Python", "PyTorch", "OpenCV", "Vision Transformers", "OCR", "Hugging Face", "Docker"],
        "desc": "Train and deploy deep learning models for object detection, OCR, and visual classification. Optimize inference latency and handle scarce-data regimes.",
    },
    {
        "title": "Search & Recommendations Engineer",
        "skills": ["Python", "PostgreSQL", "pgvector", "Elasticsearch", "Embeddings", "Ranking", "SQL"],
        "desc": "Develop hybrid semantic search and personalised ranking pipelines over a large, constantly changing index using dense embeddings, BM25, and Reciprocal Rank Fusion.",
    },
    {
        "title": "Data & Platform Engineer",
        "skills": ["Python", "SQL", "PostgreSQL", "Kafka", "Airflow", "Docker", "AWS"],
        "desc": "Build reliable ETL pipelines, design analytical tables and indexes, and monitor real-time data ingestion for product analytics and ML features.",
    },
]

LOCATIONS = ["Bengaluru", "Gurugram", "Hyderabad", "Pune", "Mumbai", "Noida", "Remote"]
WORK_MODES = ["remote", "onsite", "hybrid"]


def generate_jobs(n: int = 500) -> list[dict]:
    jobs = []
    for i in range(1, n + 1):
        company, comp_desc = random.choice(COMPANIES)
        tmpl = random.choice(ROLE_TEMPLATES)
        role_type = random.choices(["internship", "full_time"], weights=[0.6, 0.4])[0]
        location = random.choice(LOCATIONS)
        work_mode = "remote" if location == "Remote" else random.choice(WORK_MODES)

        if role_type == "internship":
            title = f"{tmpl['title']} Intern"
            min_stipend = random.choice([25000, 35000, 50000, 60000, 75000, 90000])
        else:
            title = f"{tmpl['title']} (New Grad)"
            min_stipend = random.choice([80000, 100000, 120000, 150000, 180000])

        # Pick 4-6 skills from template so overlap varies realistically
        k = random.randint(4, min(6, len(tmpl["skills"])))
        skills = random.sample(tmpl["skills"], k)

        description = (
            f"Join {company}, a {comp_desc}, as a {title} in {location} ({work_mode}). "
            f"{tmpl['desc']} "
            f"Required skills: {', '.join(skills)}. "
            f"Monthly compensation: INR {min_stipend}."
        )

        jobs.append({
            "external_id": f"JOB-{i:04d}",
            "title": title,
            "company": company,
            "location": location,
            "work_mode": work_mode,
            "role_type": role_type,
            "min_stipend": min_stipend,
            "skills": skills,
            "description": description,
        })
    return jobs


def ingest(batch_size: int = 50):
    jobs = generate_jobs(500)

    with get_db_conn() as conn:
        with conn.cursor() as cur:
            # Skip jobs already embedded in Postgres
            cur.execute("SELECT external_id FROM jobs WHERE embedding IS NOT NULL;")
            existing_ids = {row["external_id"] for row in cur.fetchall()}

            pending = [j for j in jobs if j["external_id"] not in existing_ids]
            print(f"Total: {len(jobs)} | Already embedded: {len(existing_ids)} | Remaining: {len(pending)}")

            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                texts = [
                    f"{j['title']} at {j['company']} ({j['location']}, {j['work_mode']}). {j['description']}"
                    for j in batch
                ]

                # Retry automatically on 429 rate limit
                while True:
                    try:
                        embeddings = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
                        break
                    except ClientError as e:
                        if e.code == 429:
                            print("Rate limit hit (100/min). Sleeping 62s...")
                            time.sleep(62)
                        else:
                            raise

                for job, emb in zip(batch, embeddings):
                    cur.execute(
                        """
                        INSERT INTO jobs (
                            external_id, title, company, location, work_mode,
                            role_type, min_stipend, skills, description, embedding, is_active, updated_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE, NOW())
                        ON CONFLICT (external_id) DO UPDATE SET
                            title = EXCLUDED.title,
                            company = EXCLUDED.company,
                            location = EXCLUDED.location,
                            work_mode = EXCLUDED.work_mode,
                            role_type = EXCLUDED.role_type,
                            min_stipend = EXCLUDED.min_stipend,
                            skills = EXCLUDED.skills,
                            description = EXCLUDED.description,
                            embedding = EXCLUDED.embedding,
                            is_active = TRUE,
                            updated_at = NOW();
                        """,
                        (
                            job["external_id"], job["title"], job["company"],
                            job["location"], job["work_mode"], job["role_type"],
                            job["min_stipend"], job["skills"], job["description"], emb,
                        ),
                    )
                conn.commit()
                done = len(existing_ids) + min(start + batch_size, len(pending))
                print(f"Upserted {done}/{len(jobs)} jobs...")

    print("Ingestion complete!")

if __name__ == "__main__":
    ingest()