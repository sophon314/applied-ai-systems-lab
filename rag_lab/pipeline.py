"""End-to-end RAG Pipeline with two-stage reranking, citation grounding, abstention, and prompt inspection."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .config import RAGConfig
from .ingest import load_and_chunk_corpus
from .privacy import PIIVault
from .providers import (
    EmbeddingProvider,
    LLMProvider,
    build_embedding_provider,
    build_llm_provider,
)
from .reranker import LLMReranker
from .store import RetrievedChunk, SQLiteHybridStore

SYSTEM_PROMPT = """You are an AI Property Operations Assistant for Al Noor Property Management LLC (Dubai, UAE).

STRICT GROUNDING RULES:
1. Answer ONLY using facts explicitly stated in the provided CONTEXT CHUNKS.
2. Every factual claim, number, SLA, fee, or legal rule MUST cite its source chunk inline using exact brackets like [chunk_id].
3. If the context does not contain enough information to answer the question (for example, questions about other Emirates like Abu Dhabi/Tawtheeq or policies not covered in the chunks), clearly state that the Al Noor knowledge base does not contain this information. NEVER guess or invent numbers or legal rules.
4. Reply in the same language as the user's question (e.g., Arabic if the user asks in Arabic, English if in English), while keeping [chunk_id] citations exact.
5. Keep answers structured, concise, and actionable for a property manager.
"""


@dataclass
class RAGResponse:
    query: str
    answer: str
    mode: str
    abstained: bool
    abstain_reason: str | None
    retrieved: list[RetrievedChunk]
    dropped_by_reranker: list[RetrievedChunk]
    citations_found: list[str]
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    reranked: bool
    embedding_model: str
    llm_model: str
    system_prompt: str | None = None
    user_prompt: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    pii_audit: dict[str, int] = field(default_factory=dict)
    pii_rehydrated: bool = False
    warnings: list[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(
        self,
        config: RAGConfig | None = None,
        embedder: EmbeddingProvider | None = None,
        llm: LLMProvider | None = None,
    ) -> None:
        self.config = config or RAGConfig.from_env()
        self.embedder = embedder or build_embedding_provider(self.config)
        self.llm = llm or build_llm_provider(self.config)
        self.reranker = LLMReranker(self.llm)
        self.store = SQLiteHybridStore(self.config.index_path)

    def ingest(self) -> dict[str, object]:
        t0 = time.perf_counter()
        chunks = load_and_chunk_corpus(
            self.config.corpus_dir,
            chunk_size_chars=self.config.chunk_size_chars,
            chunk_overlap_chars=self.config.chunk_overlap_chars,
        )
        if not chunks:
            raise RuntimeError(f"No supported documents found in {self.config.corpus_dir}")

        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.store.rebuild(
            chunks=chunks,
            embeddings=embeddings,
            embedding_provider=self.embedder.name,
            embedding_model=self.embedder.model,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        sources = sorted({c.source for c in chunks})
        return {
            "files": len(sources),
            "sources": sources,
            "chunks": len(chunks),
            "embedding_provider": self.embedder.name,
            "embedding_model": self.embedder.model,
            "embedding_dim": len(embeddings[0]),
            "elapsed_ms": round(elapsed_ms, 1),
        }

    def _assert_index_compatible(self) -> None:
        meta = self.store.get_index_meta()
        if not meta:
            raise RuntimeError("Index is empty. Run `python3 cli.py ingest` first.")
        idx_provider = meta.get("embedding_provider")
        idx_model = meta.get("embedding_model")
        if idx_provider != self.embedder.name or idx_model != self.embedder.model:
            raise RuntimeError(
                f"Vector space mismatch! Index was built with {idx_provider}:{idx_model}, "
                f"but active embedder is {self.embedder.name}:{self.embedder.model}. "
                f"Re-run `python3 cli.py ingest` to rebuild embeddings in the same space."
            )

    def _passes_relevance_gate(self, retrieved: list[RetrievedChunk], mode: str) -> bool:
        """Layer-1 numeric abstention gate: catches off-topic noise at zero LLM cost."""
        if not retrieved:
            return False
        min_dense = self.config.effective_min_dense_score(self.embedder.name)
        best_dense = max(r.dense_score for r in retrieved)
        best_bm25 = max(r.bm25_score for r in retrieved)
        if mode == "dense":
            return best_dense >= min_dense
        if mode == "bm25":
            return best_bm25 >= self.config.min_bm25_score
        return (best_dense >= min_dense) or (best_bm25 >= self.config.min_bm25_score)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        mode: str = "hybrid",
        doc_type: str | None = None,
        source: str | None = None,
    ) -> tuple[list[RetrievedChunk], float]:
        self._assert_index_compatible()
        t0 = time.perf_counter()
        q_vec = self.embedder.embed_query(query)
        hits = self.store.search(
            query=query,
            query_embedding=q_vec,
            top_k=top_k or self.config.top_k,
            mode=mode,
            rrf_k=self.config.rrf_k,
            doc_type=doc_type,
            source=source,
        )
        return hits, (time.perf_counter() - t0) * 1000

    def query(
        self,
        question: str,
        top_k: int | None = None,
        mode: str = "hybrid",
        doc_type: str | None = None,
        source: str | None = None,
        rerank: bool = False,
        redact_pii: bool = False,
        rehydrate_pii: bool = True,
    ) -> RAGResponse:
        vault = PIIVault() if redact_pii else None
        safe_question = vault.redact(question) if vault else question

        final_k = top_k or self.config.top_k
        fetch_k = max(self.config.rerank_fetch_k, final_k) if rerank else final_k

        hits, retrieval_ms = self.retrieve(
            query=safe_question,
            top_k=fetch_k,
            mode=mode,
            doc_type=doc_type,
            source=source,
        )

        # Layer 1: Deterministic numeric relevance gate (before any LLM spend)
        if not self._passes_relevance_gate(hits, mode):
            min_dense = self.config.effective_min_dense_score(self.embedder.name)
            return RAGResponse(
                query=question,
                answer=(
                    "I cannot answer this question from the Al Noor Property Management "
                    "knowledge base — no sufficiently relevant policy or regulation chunk "
                    "was retrieved. Please verify with official DLD/RERA guidance or "
                    "add the relevant document to `data/corpus/`."
                ),
                mode=mode,
                abstained=True,
                abstain_reason=(
                    f"Layer-1 retrieval gate: max dense={max((h.dense_score for h in hits), default=0):.3f} "
                    f"(< {min_dense}) and max bm25={max((h.bm25_score for h in hits), default=0):.2f} "
                    f"(< {self.config.min_bm25_score})"
                ),
                retrieved=hits[:final_k],
                dropped_by_reranker=[],
                citations_found=[],
                retrieval_ms=round(retrieval_ms, 1),
                rerank_ms=0.0,
                generation_ms=0.0,
                reranked=False,
                embedding_model=f"{self.embedder.name}:{self.embedder.model}",
                llm_model=f"{self.llm.name}:{self.llm.model}",
            )

        # Stage B (optional): Two-stage reranking
        rerank_ms = 0.0
        dropped: list[RetrievedChunk] = []
        if rerank:
            kept, dropped, rerank_ms = self.reranker.rerank(
                query=safe_question,
                candidates=hits,
                top_k=final_k,
                min_score=self.config.rerank_min_score,
            )
            if not kept:
                return RAGResponse(
                    query=question,
                    answer=(
                        "I cannot answer this question from the Al Noor Property Management "
                        "knowledge base — our relevance reranker determined that none of the "
                        "retrieved Dubai documents actually cover this question."
                    ),
                    mode=mode,
                    abstained=True,
                    abstain_reason=(
                        f"Layer-2 reranker gate: all {len(hits)} candidates scored below "
                        f"{self.config.rerank_min_score}/10"
                    ),
                    retrieved=[],
                    dropped_by_reranker=dropped,
                    citations_found=[],
                    retrieval_ms=round(retrieval_ms, 1),
                    rerank_ms=rerank_ms,
                    generation_ms=0.0,
                    reranked=True,
                    embedding_model=f"{self.embedder.name}:{self.embedder.model}",
                    llm_model=f"{self.llm.name}:{self.llm.model}",
                )
            selected = kept
        else:
            min_dense = self.config.effective_min_dense_score(self.embedder.name)
            filtered = [
                h
                for h in hits[:final_k]
                if h.dense_score >= min_dense * 0.65 or h.bm25_score > 0.5
            ]
            selected = filtered or hits[:final_k]

        context_blocks = []
        valid_ids = set()
        for h in selected:
            valid_ids.add(h.chunk.chunk_id)
            chunk_text = vault.redact(h.chunk.text) if vault else h.chunk.text
            context_blocks.append(f"[CHUNK {h.chunk.chunk_id}]\n{chunk_text}")

        user_prompt = (
            "CONTEXT CHUNKS:\n\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\nQUESTION: {safe_question}\n\n"
            "Answer concisely using only the context above, with inline [chunk_id] citations."
        )
        if vault:
            user_prompt += (
                "\nPreserve any privacy placeholders like <EMIRATES_ID_1>, <UAE_PHONE_1>, "
                "<PERSON_1>, <UAE_IBAN_1> verbatim."
            )
            vault.assert_no_raw_pii(user_prompt)

        t1 = time.perf_counter()
        llm_res = self.llm.generate(SYSTEM_PROMPT, user_prompt, temperature=0.0)
        generation_ms = (time.perf_counter() - t1) * 1000

        final_answer = (
            vault.rehydrate(llm_res.text) if (vault and rehydrate_pii) else llm_res.text
        )

        cited = re.findall(r"\[([a-zA-Z0-9_\-]+)\]", final_answer)
        valid_citations = [c for c in dict.fromkeys(cited) if c in valid_ids]
        hallucinated_citations = [c for c in dict.fromkeys(cited) if c not in valid_ids and "_" in c]

        warnings: list[str] = []
        if hallucinated_citations:
            warnings.append(f"Hallucinated chunk IDs detected: {hallucinated_citations}")

        return RAGResponse(
            query=question,
            answer=final_answer,
            mode=mode,
            abstained=False,
            abstain_reason=None,
            retrieved=selected,
            dropped_by_reranker=dropped,
            citations_found=valid_citations,
            retrieval_ms=round(retrieval_ms, 1),
            rerank_ms=rerank_ms,
            generation_ms=round(generation_ms, 1),
            reranked=rerank,
            embedding_model=f"{self.embedder.name}:{self.embedder.model}",
            llm_model=f"{llm_res.provider}:{llm_res.model}",
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            input_tokens=llm_res.input_tokens,
            output_tokens=llm_res.output_tokens,
            pii_audit=vault.audit_summary() if vault else {},
            pii_rehydrated=bool(vault and rehydrate_pii and vault.audit_summary()),
            warnings=warnings,
        )
