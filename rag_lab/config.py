"""Configuration loader with zero external dependencies (.env + env vars)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CORPUS_DIR = DATA_DIR / "corpus"
INDEX_PATH = DATA_DIR / "index.sqlite"
EVAL_SET_PATH = DATA_DIR / "eval_set.json"


def load_dotenv(env_path: Path | None = None) -> None:
    """Minimal .env loader (does not overwrite existing OS environment variables)."""
    path = env_path or (ROOT_DIR / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class RAGConfig:
    # Providers: "auto" | "gemini" | "openai" | "anthropic" | "mock"
    llm_provider: str = "auto"
    # Embeddings: "auto" | "gemini" | "openai" | "onnx" | "ollama" | "local"
    embedding_provider: str = "auto"

    # Model names (override via env vars)
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_embed_model: str = "gemini-embedding-001"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-small"
    anthropic_chat_model: str = "claude-sonnet-4-5"
    onnx_embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ollama_base_url: str = "http://localhost:11434"
    ollama_embed_model: str = "nomic-embed-text"

    # Chunking hyperparameters (experiment with these!)
    chunk_size_chars: int = 800
    chunk_overlap_chars: int = 120

    # Retrieval hyperparameters
    top_k: int = 5
    rrf_k: int = 60
    min_dense_score: float | None = None  # None = auto-calibrate per embedder (0.60 neural, 0.20 local)
    min_bm25_score: float = 1.25

    # Two-stage Reranker hyperparameters
    rerank_fetch_k: int = 12
    rerank_min_score: float = 4.0  # 0-10 relevance scale

    # Paths
    corpus_dir: Path = CORPUS_DIR
    index_path: Path = INDEX_PATH

    def effective_min_dense_score(self, embedder_name: str) -> float:
        if self.min_dense_score is not None:
            return self.min_dense_score
        return 0.20 if embedder_name == "local" else 0.60

    @classmethod
    def from_env(cls) -> "RAGConfig":
        load_dotenv()
        raw_min_dense = os.getenv("MIN_DENSE_SCORE", "").strip()
        min_dense = float(raw_min_dense) if raw_min_dense else None
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "auto").lower(),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "auto").lower(),
            gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
            gemini_embed_model=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
            openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            openai_embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
            anthropic_chat_model=os.getenv("ANTHROPIC_CHAT_MODEL", "claude-sonnet-4-5"),
            onnx_embed_model=os.getenv(
                "ONNX_EMBED_MODEL",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            ),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            chunk_size_chars=int(os.getenv("CHUNK_SIZE_CHARS", "800")),
            chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "120")),
            top_k=int(os.getenv("TOP_K", "5")),
            rrf_k=int(os.getenv("RRF_K", "60")),
            min_dense_score=min_dense,
            min_bm25_score=float(os.getenv("MIN_BM25_SCORE", "1.25")),
            rerank_fetch_k=int(os.getenv("RERANK_FETCH_K", "12")),
            rerank_min_score=float(os.getenv("RERANK_MIN_SCORE", "4.0")),
        )
