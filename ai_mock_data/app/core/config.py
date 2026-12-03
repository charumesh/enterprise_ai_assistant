"""Application settings, read once from the environment (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    """All tunables in one place. Secrets are read here and never logged."""

    pinecone_api_key: str
    pinecone_index: str
    pinecone_namespace: str
    embed_model: str
    embed_dimension: int
    # Hybrid search: weighted Reciprocal Rank Fusion.
    rrf_k: int
    rrf_dense_weight: float
    rrf_bm25_weight: float
    candidate_k: int  # results fetched from each leg before fusion
    # Reliability
    vector_timeout_s: float
    vector_max_retries: int
    # Paths
    docs_dir: Path
    catalog_path: Path
    # Chunking
    chunk_max_words: int
    chunk_overlap_words: int
    # The data set's notion of "today" (data/README.md), for relative date questions.
    reference_date: str
    # LLM
    llm_provider: str
    llm_model: str
    llm_api_key: str
    llm_timeout_s: float
    llm_max_retries: int
    # Graph
    checkpoint_path: Path
    max_steps: int
    max_evidence_chunks: int
    snippet_chars: int
    min_evidence_hits: int
    max_input_chars: int
    tool_timeout_s: float
    # LLM rate limiting (Groq free tier: ~8k tokens/minute per model)
    sub_llm_model: str
    llm_rate_limit_retries: int
    llm_max_wait_s: float
    # RLM (research agent)
    rlm_max_rounds: int
    rlm_max_depth: int
    rlm_max_sub_calls: int
    rlm_max_tokens: int
    rlm_timeout_s: float
    rlm_max_helper_calls: int
    rlm_max_iterations: int
    rlm_max_output_chars: int
    rlm_docs_per_sub: int
    rlm_chunk_chars: int
    rlm_dev_docs: int  # 0 = off; N = analyse only the first N candidate documents
    rlm_cache_enabled: bool
    rlm_cache_dir: Path
    # API / security (step 5)
    auth_secret: str
    auth_token_ttl_s: int
    rate_capacity: float
    rate_refill_per_s: float
    rate_rlm_extra_cost: float
    max_tool_calls_per_question: int
    audit_path: Path
    canaries_path: Path
    memory_max_messages: int
    max_answer_chars: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    return Settings(
        pinecone_api_key=os.getenv("PINECONE_API_KEY", ""),
        pinecone_index=os.getenv("PINECONE_INDEX", "zentara-docs"),
        pinecone_namespace=os.getenv("PINECONE_NAMESPACE", "zentara-docs"),
        embed_model=os.getenv("EMBED_MODEL", "llama-text-embed-v2"),
        embed_dimension=_int("EMBED_DIMENSION", 1024),
        rrf_k=_int("RRF_K", 60),
        rrf_dense_weight=_float("RRF_DENSE_WEIGHT", 1.0),
        rrf_bm25_weight=_float("RRF_BM25_WEIGHT", 1.0),
        candidate_k=_int("SEARCH_CANDIDATE_K", 20),
        vector_timeout_s=_float("VECTOR_TIMEOUT_S", 10.0),
        vector_max_retries=_int("VECTOR_MAX_RETRIES", 2),
        docs_dir=PROJECT_ROOT / os.getenv("DOCS_DIR", "data/docs"),
        catalog_path=PROJECT_ROOT / os.getenv("CATALOG_PATH", "storage/catalog.db"),
        chunk_max_words=_int("CHUNK_MAX_WORDS", 300),
        chunk_overlap_words=_int("CHUNK_OVERLAP_WORDS", 40),
        reference_date=os.getenv("REFERENCE_DATE", "2026-12-01"),
        llm_provider=os.getenv("LLM_PROVIDER", "groq"),
        llm_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        llm_api_key=os.getenv("GROQ_API_KEY", ""),
        llm_timeout_s=_float("LLM_TIMEOUT_S", 30.0),
        llm_max_retries=_int("LLM_MAX_RETRIES", 2),
        checkpoint_path=PROJECT_ROOT / os.getenv("CHECKPOINT_PATH", "storage/checkpoints.db"),
        max_steps=_int("GRAPH_MAX_STEPS", 6),
        max_evidence_chunks=_int("MAX_EVIDENCE_CHUNKS", 5),
        snippet_chars=_int("SNIPPET_CHARS", 1500),
        min_evidence_hits=_int("MIN_EVIDENCE_HITS", 1),
        max_input_chars=_int("MAX_INPUT_CHARS", 2000),
        tool_timeout_s=_float("TOOL_TIMEOUT_S", 30.0),
        sub_llm_model=os.getenv("SUB_LLM_MODEL") or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        llm_rate_limit_retries=_int("LLM_RATE_LIMIT_RETRIES", 8),
        llm_max_wait_s=_float("LLM_MAX_WAIT_S", 60.0),
        rlm_max_rounds=_int("RLM_MAX_ROUNDS", 3),
        rlm_max_depth=_int("RLM_MAX_DEPTH", 2),
        rlm_max_sub_calls=_int("RLM_MAX_SUB_CALLS", 25),
        rlm_max_tokens=_int("RLM_MAX_TOKENS", 60000),
        rlm_timeout_s=_float("RLM_TIMEOUT_S", 600.0),
        rlm_max_helper_calls=_int("RLM_MAX_HELPER_CALLS", 200),
        rlm_max_iterations=_int("RLM_MAX_ITERATIONS", 5000),
        rlm_max_output_chars=_int("RLM_MAX_OUTPUT_CHARS", 20000),
        rlm_docs_per_sub=_int("RLM_DOCS_PER_SUB", 4),
        rlm_chunk_chars=_int("RLM_CHUNK_CHARS", 2500),
        rlm_dev_docs=_int("RLM_DEV_DOCS", 0),
        rlm_cache_enabled=os.getenv("RLM_CACHE_ENABLED", "true").lower() == "true",
        rlm_cache_dir=PROJECT_ROOT / os.getenv("RLM_CACHE_DIR", "storage/rlm_cache"),
        auth_secret=os.getenv("AUTH_SECRET", ""),
        auth_token_ttl_s=_int("AUTH_TOKEN_TTL_S", 3600),
        rate_capacity=_float("RATE_CAPACITY", 10),
        rate_refill_per_s=_float("RATE_REFILL_PER_S", 0.2),  # one request every 5 s
        rate_rlm_extra_cost=_float("RATE_RLM_EXTRA_COST", 4),
        max_tool_calls_per_question=_int("MAX_TOOL_CALLS_PER_QUESTION", 120),
        audit_path=PROJECT_ROOT / os.getenv("AUDIT_PATH", "storage/audit.jsonl"),
        canaries_path=PROJECT_ROOT / os.getenv("CANARIES_PATH", "config/canaries.json"),
        memory_max_messages=_int("MEMORY_MAX_MESSAGES", 12),
        max_answer_chars=_int("MAX_ANSWER_CHARS", 5000),
    )
