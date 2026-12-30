import os
import time
from typing import Callable, TypeVar
import psycopg
from psycopg.rows import dict_row
from pgvector.psycopg import register_vector
from google import genai
from google.genai import types
from google.genai.errors import APIError
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

_genai_client = None
T = TypeVar("T")


def call_with_retry(
    fn: Callable[[], T],
    max_retries: int = 3,
    base_delay: float = 2.0,
) -> T:
    """Retry transient Gemini API errors (rate limits / 5xx) with exponential backoff."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except APIError as exc:
            code = getattr(exc, "code", None)
            if code not in RETRYABLE_STATUS_CODES or attempt == max_retries:
                raise
            delay = base_delay * (2 ** attempt)
            time.sleep(delay)
    raise RuntimeError("Unreachable retry state")


def get_genai_client() -> genai.Client:
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client()  # Reads GEMINI_API_KEY from .env
    return _genai_client


def get_db_conn():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set. Copy .env.example to .env and configure it.")
    conn = psycopg.connect(DATABASE_URL, row_factory=dict_row)
    register_vector(conn)
    return conn


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    client = get_genai_client()
    res = call_with_retry(
        lambda: client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBED_DIM,
            ),
        )
    )
    return [emb.values for emb in res.embeddings]


def embed_query(query: str) -> list[float]:
    return embed_texts([query], task_type="RETRIEVAL_QUERY")[0]