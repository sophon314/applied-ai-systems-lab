"""Two-Stage Retrieval: Listwise LLM Reranker.

Why a Reranker?
Bi-encoders (embeddings) encode the query and each chunk *independently*, and BM25
only counts exact words — which causes false positives like matching "maintenance visit"
to "can a landlord visit the premises in Mumbai?", or matching "Dubai Ejari fee" to
"Abu Dhabi Tawtheeq fee".

A reranker reads the (query, candidate_chunks) *jointly* and scores true relevance
from 0 to 10 (strictly checking jurisdiction, entity, and intent), throwing out
false keyword collisions before the generation LLM ever sees them.
"""

from __future__ import annotations

import json
import re
import time

from .providers import LLMProvider
from .store import RetrievedChunk

RERANK_RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "chunk_id": {"type": "STRING"},
            "score": {"type": "NUMBER"},
            "reason": {"type": "STRING"},
        },
        "required": ["chunk_id", "score", "reason"],
    },
}

RERANK_SYSTEM_PROMPT = """You are a strict relevance reranker for Al Noor Property Management LLC (Dubai, UAE).

Given a USER QUESTION and a list of CANDIDATE CHUNKS, score EACH chunk from 0 to 10 based on how directly it helps answer the SPECIFIC question:
- 9-10: Directly states the exact rule, fee, SLA, or clause needed to answer the question.
- 6-8: Contains useful supporting facts, related thresholds, or partial context for a multi-part question.
- 3-5: Tangentially related topic, but does NOT answer the actual question.
- 0-2: Wrong jurisdiction (e.g., question asks about Abu Dhabi/Mumbai/Sharjah but chunk is Dubai-only), keyword collision (e.g., "maintenance visit" vs "landlord property inspection"), or unrelated.

Return ONLY valid JSON (no markdown fences, no extra prose) as a JSON array of objects:
[{"chunk_id": "...", "score": 0, "reason": "short 1-sentence justification"}]
"""


def _extract_json_array(raw: str) -> list[dict]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Reranker did not return a JSON array: {raw[:200]}")
    return json.loads(cleaned[start : end + 1])


class LLMReranker:
    """Listwise reranker using the configured LLM provider (1 fast JSON call)."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
        min_score: float = 4.0,
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk], float]:
        """Returns (kept_top_k, dropped_candidates, elapsed_ms)."""
        if not candidates:
            return [], [], 0.0

        # Offline mock mode: pass through without calling a network model
        if self.llm.name == "mock":
            for c in candidates:
                c.rerank_score = round(c.dense_score * 10, 1)
                c.rerank_reason = "mock reranker passthrough"
            return candidates[:top_k], candidates[top_k:], 0.0

        blocks = []
        for idx, hit in enumerate(candidates, start=1):
            blocks.append(f"[{idx}] chunk_id={hit.chunk.chunk_id}\n{hit.chunk.text}")

        user_prompt = (
            f"USER QUESTION: {query}\n\n"
            f"CANDIDATE CHUNKS:\n\n" + "\n\n---\n\n".join(blocks)
        )

        t0 = time.perf_counter()
        res = self.llm.generate(
            RERANK_SYSTEM_PROMPT,
            user_prompt,
            temperature=0.0,
            json_mode=True,
            response_schema=RERANK_RESPONSE_SCHEMA,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        parsed = _extract_json_array(res.text)
        score_map: dict[str, tuple[float, str]] = {}
        for item in parsed:
            cid = str(item.get("chunk_id", "")).strip()
            try:
                sc = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                sc = 0.0
            reason = str(item.get("reason", "")).strip()
            if cid:
                score_map[cid] = (sc, reason)

        for hit in candidates:
            sc, reason = score_map.get(hit.chunk.chunk_id, (0.0, "not scored"))
            hit.rerank_score = sc
            hit.rerank_reason = reason

        ranked = sorted(
            candidates,
            key=lambda h: (h.rerank_score or 0.0, h.score),
            reverse=True,
        )
        kept = [h for h in ranked if (h.rerank_score or 0.0) >= min_score][:top_k]
        kept_ids = {h.chunk.chunk_id for h in kept}
        dropped = [h for h in ranked if h.chunk.chunk_id not in kept_ids]
        return kept, dropped, round(elapsed_ms, 1)
