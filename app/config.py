"""All settings come from environment variables, so the same image runs locally,
in CI and on Cloud Run. Defaults are pinned so runs are repeatable."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Local runs: read .env from the repo root. Real environment variables win,
# so Cloud Run settings are never overridden. No .env file -> no-op.
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

# ADK builds its Gemini client from these environment variables, not from Settings.
# Default to Vertex AI on the global endpoint, so a missing .env line can't make
# ADK fall back to the Gemini API and fail with "No API key was provided".
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")


def _env(name: str, default: str) -> str:
    return (os.getenv(name) or "").strip() or default  # empty value -> default


@dataclass(frozen=True)
class Settings:
    # GCP
    project: str
    location: str  # Gemini chat model endpoint (ADK reads GOOGLE_CLOUD_LOCATION)
    embed_location: str  # embedding model endpoint
    # Buckets / paths
    docs_bucket: str
    docs_prefix: str
    index_bucket: str
    index_prefix: str
    local_index_dir: str
    collection: str
    # Models (pinned versions)
    chat_model: str
    embed_model: str
    embed_dim: int
    embed_batch_size: int
    temperature: float
    seed: int
    max_output_tokens: int
    thinking_level: str  # minimal | low | medium | high | "" (model default)
    # Retrieval
    top_k: int
    min_score: float
    chunk_size: int
    chunk_overlap: int
    # Serving
    index_refresh_seconds: int
    # Health checks / evals
    eval_bucket: str
    local_eval_dir: str
    eval_executor: str  # inprocess | cloudrun_job
    eval_job: str
    run_region: str
    admin_token: str

    @property
    def index_uri(self) -> str:
        return f"gs://{self.index_bucket}/{self.index_prefix}"


@lru_cache
def get_settings() -> Settings:
    project = _env("GOOGLE_CLOUD_PROJECT", "")
    return Settings(
        project=project,
        location=_env("GOOGLE_CLOUD_LOCATION", "global"),
        embed_location=_env("EMBED_LOCATION", "us-central1"),
        docs_bucket=_env("DOCS_BUCKET", f"{project}-policy-docs"),
        docs_prefix=_env("DOCS_PREFIX", "policies/"),
        index_bucket=_env("INDEX_BUCKET", f"{project}-policy-index"),
        index_prefix=_env("INDEX_PREFIX", "chroma"),
        local_index_dir=_env("LOCAL_INDEX_DIR", "/tmp/chroma"),
        collection=_env("CHROMA_COLLECTION", "policies"),
        chat_model=_env("CHAT_MODEL", "gemini-3.5-flash"),
        embed_model=_env("EMBED_MODEL", "gemini-embedding-001"),
        embed_dim=int(_env("EMBED_DIM", "768")),
        embed_batch_size=int(_env("EMBED_BATCH_SIZE", "1")),
        temperature=float(_env("TEMPERATURE", "0")),
        seed=int(_env("SEED", "42")),
        max_output_tokens=int(_env("MAX_OUTPUT_TOKENS", "1024")),
        thinking_level=_env("THINKING_LEVEL", "low").lower(),
        top_k=int(_env("TOP_K", "5")),
        min_score=float(_env("MIN_SCORE", "0.35")),
        chunk_size=int(_env("CHUNK_SIZE", "1200")),
        chunk_overlap=int(_env("CHUNK_OVERLAP", "200")),
        index_refresh_seconds=int(_env("INDEX_REFRESH_SECONDS", "300")),
        eval_bucket=_env("EVAL_BUCKET", f"{project}-policy-evals"),
        local_eval_dir=_env("LOCAL_EVAL_DIR", "/tmp/policy-evals"),
        eval_executor=_env("EVAL_EXECUTOR", "inprocess"),
        eval_job=_env("EVAL_JOB", "policy-evals"),
        run_region=_env("RUN_REGION", "us-central1"),
        admin_token=_env("ADMIN_TOKEN", ""),
    )
