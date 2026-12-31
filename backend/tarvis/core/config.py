"""Application settings, read once from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

BACKEND_DIR: Final[Path] = Path(__file__).resolve().parents[2]
PROJECT_ROOT: Final[Path] = BACKEND_DIR.parent

# Load backend/.env first, then optional project-root .env without overriding
# environment variables already provided by the shell or test runner.
load_dotenv(BACKEND_DIR / ".env", override=False)
load_dotenv(PROJECT_ROOT / ".env", override=False)

ALLOWED_SEARCH_MODES: Final[tuple[str, ...]] = ("keyword", "ai")


def _parse_search_mode(raw: str | None) -> str:
    mode = (raw or "keyword").strip().lower()
    if mode not in ALLOWED_SEARCH_MODES:
        allowed = ", ".join(ALLOWED_SEARCH_MODES)
        raise ValueError(f"Invalid SEARCH_MODE {mode!r}. Allowed values: {allowed}.")
    return mode


def _parse_positive_int(name: str, default: int, *, allow_zero: bool = False) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}.")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}.")
    return value


def _parse_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_float(name: str, default: float, *, allow_zero: bool = False) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}.")
    elif value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}.")
    return value


def _parse_positive_float(name: str, default: float) -> float:
    return _parse_float(name, default, allow_zero=False)


def _parse_origins(raw: str | None) -> list[str]:
    """Unset means local development. An empty value means same-origin only."""
    if raw is None:
        return ["http://localhost:3000", "http://127.0.0.1:3000"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


# Operating mode
SEARCH_MODE: str = _parse_search_mode(os.getenv("SEARCH_MODE"))

# Database configuration
DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    "postgresql://tarvis:tarvis@localhost:5439/tarvis",
).strip()

# Upload, chunking, and search constants
MAX_FILE_SIZE_MB: int = _parse_positive_int("MAX_FILE_SIZE_MB", 25)
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
CHUNK_SIZE: int = _parse_positive_int("CHUNK_SIZE", 1200)
CHUNK_OVERLAP: int = _parse_positive_int("CHUNK_OVERLAP", 150, allow_zero=True)
SEARCH_TOP_K: int = _parse_positive_int("SEARCH_TOP_K", 5)

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        f"CHUNK_OVERLAP ({CHUNK_OVERLAP}) must be strictly less than CHUNK_SIZE ({CHUNK_SIZE})."
    )

# CORS
CORS_ORIGINS: list[str] = _parse_origins(os.getenv("CORS_ORIGINS"))

# Hybrid & Vector Search settings.
# Vectors live in PostgreSQL (pgvector) and are fused with full-text results (RRF).
ENABLE_HYBRID_SEARCH: bool = _parse_bool("ENABLE_HYBRID_SEARCH", default=True)
# When false in AI mode, keeps hybrid retrieval + instant contact extraction but
# skips LLM answer rewriting (instant, offline, zero hallucinations).
ENABLE_LLM_ANSWERS: bool = _parse_bool("ENABLE_LLM_ANSWERS", default=True)
HYBRID_RRF_K: int = _parse_positive_int("HYBRID_RRF_K", 60)
HYBRID_MIN_SEMANTIC_SCORE: float = _parse_positive_float("HYBRID_MIN_SEMANTIC_SCORE", 0.36)
EMBEDDING_BATCH_SIZE: int = _parse_positive_int("EMBEDDING_BATCH_SIZE", 16)

OLLAMA_BASE_URL: str = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip()
OLLAMA_MODEL: str = (os.getenv("OLLAMA_MODEL") or "gemma4:e2b").strip()
OLLAMA_THINK: bool = _parse_bool("OLLAMA_THINK", default=False)
OLLAMA_TEMPERATURE: float = _parse_float("OLLAMA_TEMPERATURE", 0.1, allow_zero=True)
OLLAMA_TOP_P: float = _parse_positive_float("OLLAMA_TOP_P", 0.85)
OLLAMA_REPEAT_PENALTY: float = _parse_positive_float("OLLAMA_REPEAT_PENALTY", 1.08)
OLLAMA_TIMEOUT_SECONDS: float = _parse_positive_float("OLLAMA_TIMEOUT_SECONDS", 120.0)
OLLAMA_KEEP_ALIVE: str = (os.getenv("OLLAMA_KEEP_ALIVE") or "30m").strip()
OLLAMA_NUM_CTX: int = _parse_positive_int("OLLAMA_NUM_CTX", 8192)
OLLAMA_NUM_PREDICT: int = _parse_positive_int("OLLAMA_NUM_PREDICT", 768)

# Retrieval, reranking, expansion, validation & debug settings
ENABLE_QUERY_EXPANSION: bool = _parse_bool("ENABLE_QUERY_EXPANSION", default=True)
ENABLE_RERANKING: bool = _parse_bool("ENABLE_RERANKING", default=True)
RETRIEVAL_TOP_K: int = _parse_positive_int("RETRIEVAL_TOP_K", 20)
RERANK_TOP_K: int = _parse_positive_int("RERANK_TOP_K", 10)
AI_MAX_CONTEXT_PASSAGES: int = _parse_positive_int("AI_MAX_CONTEXT_PASSAGES", 6)
ENABLE_RESPONSE_VALIDATION: bool = _parse_bool("ENABLE_RESPONSE_VALIDATION", default=True)
ENABLE_RAG_DEBUG: bool = _parse_bool("ENABLE_RAG_DEBUG", default=False)
# Language mode for responses to Amharic queries:
#   "auto"    -> match the question language on any model
#   "amharic" -> always force Amharic output
#   "english" -> always answer in clear English
ALLOWED_AMHARIC_ANSWER_MODES: Final[tuple[str, ...]] = ("auto", "amharic", "english")


def _parse_amharic_answer_mode(raw: str | None) -> str:
    mode = (raw or "auto").strip().lower()
    if mode not in ALLOWED_AMHARIC_ANSWER_MODES:
        allowed = ", ".join(ALLOWED_AMHARIC_ANSWER_MODES)
        raise ValueError(f"Invalid AMHARIC_ANSWER_MODE {mode!r}. Allowed values: {allowed}.")
    return mode


AMHARIC_ANSWER_MODE: str = _parse_amharic_answer_mode(os.getenv("AMHARIC_ANSWER_MODE"))
EMBEDDING_MODEL: str = (os.getenv("EMBEDDING_MODEL") or "bge-m3").strip()
EMBEDDING_DIM: int = _parse_positive_int("EMBEDDING_DIM", 1024)

# Storage for durable original files (gitignored) & extraction versioning
DATA_DIR: Path = Path(
    (os.getenv("DATA_DIR") or str(BACKEND_DIR / "storage")).strip()
)
ORIGINALS_DIR: Path = DATA_DIR / "originals"
PDF_EXTRACTION_VERSION: Final[str] = "pdfplumber-v3"
DOCX_EXTRACTION_VERSION: Final[str] = "docx-v5"

# Optional multi-user authentication & workspace isolation (false for single-user local dev)
AUTH_ENABLED: bool = _parse_bool("AUTH_ENABLED", default=False)
AUTH_SESSION_TTL_HOURS: int = _parse_positive_int("AUTH_SESSION_TTL_HOURS", 168)
DEFAULT_WORKSPACE: str = (os.getenv("DEFAULT_WORKSPACE") or "default").strip() or "default"
SESSION_COOKIE_NAME: Final[str] = "tarvis_session"
# Must be true whenever the site is served over HTTPS.
COOKIE_SECURE: bool = _parse_bool("COOKIE_SECURE", default=False)
MIN_PASSWORD_LENGTH: Final[int] = 10
LOGIN_WINDOW_MINUTES: int = _parse_positive_int("LOGIN_WINDOW_MINUTES", 15)
LOGIN_MAX_FAILURES: int = _parse_positive_int("LOGIN_MAX_FAILURES", 10)

# Database connection pool, per process
DB_POOL_MIN_SIZE: int = _parse_positive_int("DB_POOL_MIN_SIZE", 1)
DB_POOL_MAX_SIZE: int = _parse_positive_int("DB_POOL_MAX_SIZE", 10)
DB_STATEMENT_TIMEOUT_MS: int = _parse_positive_int("DB_STATEMENT_TIMEOUT_MS", 60_000)

# Answer generation limits, per API process
LLM_MAX_CONCURRENT: int = _parse_positive_int("LLM_MAX_CONCURRENT", 2)
LLM_MAX_WAITING: int = _parse_positive_int("LLM_MAX_WAITING", 12, allow_zero=True)
LLM_MAX_PER_USER: int = _parse_positive_int("LLM_MAX_PER_USER", 2)

# Background worker
WORKER_POLL_SECONDS: float = _parse_positive_float("WORKER_POLL_SECONDS", 1.0)
JOB_LEASE_SECONDS: int = _parse_positive_int("JOB_LEASE_SECONDS", 60)
JOB_TIMEOUT_SECONDS: int = _parse_positive_int("JOB_TIMEOUT_SECONDS", 1800)
JOB_MAX_ATTEMPTS: int = _parse_positive_int("JOB_MAX_ATTEMPTS", 5)

LOG_FORMAT: str = (os.getenv("LOG_FORMAT") or "text").strip().lower()  # text | json
LOG_LEVEL: str = (os.getenv("LOG_LEVEL") or "INFO").strip().upper()

# Optional local Tesseract OCR hook (requires Tesseract + amh/eng traineddata installed)
ENABLE_OCR: bool = _parse_bool("ENABLE_OCR", default=False)
OCR_LANG: str = (os.getenv("OCR_LANG") or "amh+eng").strip()


def is_ai_mode() -> bool:
    """Return True only when the app is explicitly running in AI mode."""
    return SEARCH_MODE == "ai"


def is_hybrid_search_enabled() -> bool:
    """Return True when PostgreSQL FTS + pgvector RRF is active."""
    return is_ai_mode() and ENABLE_HYBRID_SEARCH

