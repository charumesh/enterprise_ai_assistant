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
    )
