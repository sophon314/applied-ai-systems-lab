"""From-scratch persistent SQLite Hybrid Store (Dense Cosine + BM25 + RRF).

Why build this from scratch first?
1. You see the exact math behind vector similarity, BM25 term saturation (k1, b),
   and Reciprocal Rank Fusion (RRF).
2. You understand metadata pre-filtering and vector-space compatibility checks.
3. For SMB datasets (<50k chunks), SQLite or Postgres+pgvector often beats standing up
   a dedicated vector DB cluster in cost, ops simplicity, and transactional consistency.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ingest import Chunk

TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0600-\u06FF]+")

# Minimal English stopword list so BM25 focuses on discriminative domain terms
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from",
    "has", "have", "how", "if", "in", "is", "it", "its", "may", "must", "of",
    "on", "or", "per", "that", "the", "their", "they", "this", "to", "was",
    "what", "when", "where", "which", "who", "why", "will", "with", "would",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def dot_product(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None
    rerank_reason: str | None = None


class SQLiteHybridStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    section TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    tokens_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_type ON chunks(doc_type);
                """
            )

    def get_index_meta(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM index_meta").fetchall()
            return {row["key"]: row["value"] for row in rows}

    def get_corpus_catalog(self) -> list[dict[str, object]]:
        """Dynamically list indexed documents, doc_types, and top section headings."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source, doc_type, COUNT(*) AS chunks
                FROM chunks
                GROUP BY source, doc_type
                ORDER BY source
                """
            ).fetchall()
            catalog = []
            for row in rows:
                secs = conn.execute(
                    "SELECT DISTINCT section FROM chunks WHERE source = ? ORDER BY chunk_index LIMIT 5",
                    (row["source"],),
                ).fetchall()
                headings = [s["section"].split(" > ")[-1] for s in secs]
                catalog.append(
                    {
                        "source": row["source"],
                        "doc_type": row["doc_type"],
                        "chunks": row["chunks"],
                        "topics": headings,
                    }
                )
            return catalog

    def rebuild(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        embedding_provider: str,
        embedding_model: str,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings counts must match.")
        dim = len(embeddings[0]) if embeddings else 0
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM index_meta")
            conn.executemany(
                "INSERT INTO index_meta(key, value) VALUES (?, ?)",
                [
                    ("embedding_provider", embedding_provider),
                    ("embedding_model", embedding_model),
                    ("embedding_dim", str(dim)),
                    ("chunk_count", str(len(chunks))),
                ],
            )
            rows = []
            for chunk, vec in zip(chunks, embeddings):
                tokens = tokenize(chunk.text)
                rows.append(
                    (
                        chunk.chunk_id,
                        chunk.source,
                        chunk.doc_type,
                        chunk.section,
                        chunk.chunk_index,
                        chunk.text,
                        json.dumps(chunk.metadata),
                        json.dumps(vec),
                        json.dumps(tokens),
                    )
                )
            conn.executemany(
                """
                INSERT INTO chunks(
                    chunk_id, source, doc_type, section, chunk_index,
                    text, metadata_json, embedding_json, tokens_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def _load_candidates(
        self,
        doc_type: str | None = None,
        source: str | None = None,
    ) -> list[tuple[Chunk, list[float], list[str]]]:
        clauses: list[str] = []
        params: list[Any] = []
        if doc_type:
            clauses.append("doc_type = ?")
            params.append(doc_type)
        if source:
            clauses.append("source = ?")
            params.append(source)

        sql = "SELECT * FROM chunks"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[tuple[Chunk, list[float], list[str]]] = []
        for row in rows:
            chunk = Chunk(
                chunk_id=row["chunk_id"],
                source=row["source"],
                doc_type=row["doc_type"],
                section=row["section"],
                chunk_index=row["chunk_index"],
                text=row["text"],
                metadata=json.loads(row["metadata_json"]),
            )
            results.append((chunk, json.loads(row["embedding_json"]), json.loads(row["tokens_json"])))
        return results

    def _score_bm25(
        self,
        query_tokens: list[str],
        docs_tokens: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> list[float]:
        """Okapi BM25 from scratch."""
        n_docs = len(docs_tokens)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs

        avg_dl = sum(len(t) for t in docs_tokens) / n_docs
        if avg_dl == 0:
            return [0.0] * n_docs

        # Document frequency per unique query term
        q_terms = set(query_tokens)
        df: dict[str, int] = {t: 0 for t in q_terms}
        tfs: list[Counter[str]] = []
        for tokens in docs_tokens:
            counts = Counter(tokens)
            tfs.append(counts)
            for term in q_terms:
                if counts[term] > 0:
                    df[term] += 1

        scores: list[float] = []
        for tokens, counts in zip(docs_tokens, tfs):
            dl = len(tokens)
            score = 0.0
            for term in q_terms:
                tf = counts[term]
                if tf == 0:
                    continue
                # Robertson-Sparck Jones IDF with +1 smoothing to stay non-negative
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * ((tf * (k1 + 1.0)) / denom)
            scores.append(score)
        return scores

    def search(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int = 5,
        mode: str = "hybrid",
        rrf_k: int = 60,
        doc_type: str | None = None,
        source: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k chunks using 'dense', 'bm25', or 'hybrid' (RRF)."""
        candidates = self._load_candidates(doc_type=doc_type, source=source)
        if not candidates:
            return []

        chunks = [c[0] for c in candidates]
        vecs = [c[1] for c in candidates]
        docs_tokens = [c[2] for c in candidates]

        # 1. Dense cosine similarity (vectors are L2-normalized at ingest/query time)
        dense_scores = [dot_product(query_embedding, v) for v in vecs]

        # 2. BM25 lexical score
        query_tokens = tokenize(query)
        bm25_scores = self._score_bm25(query_tokens, docs_tokens)

        # Compute 1-based rankings for RRF
        dense_order = sorted(range(len(chunks)), key=lambda i: dense_scores[i], reverse=True)
        bm25_order = sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)

        dense_rank = {idx: rank for rank, idx in enumerate(dense_order, start=1)}
        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}

        scored: list[RetrievedChunk] = []
        for idx, chunk in enumerate(chunks):
            d_s = dense_scores[idx]
            b_s = bm25_scores[idx]
            d_r = dense_rank[idx]
            b_r = bm25_rank[idx] if b_s > 0 else None

            if mode == "dense":
                final = d_s
            elif mode == "bm25":
                final = b_s
            elif mode == "hybrid":
                # Reciprocal Rank Fusion: only fuse BM25 when there is an actual lexical match
                rrf = 1.0 / (rrf_k + d_r)
                if b_r is not None:
                    rrf += 1.0 / (rrf_k + b_r)
                final = rrf
            else:
                raise ValueError(f"Invalid retrieval mode: {mode}. Use dense | bm25 | hybrid.")

            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=final,
                    dense_score=d_s,
                    bm25_score=b_s,
                    dense_rank=d_r,
                    bm25_rank=b_r,
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
