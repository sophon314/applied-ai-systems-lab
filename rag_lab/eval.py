"""Golden-set Retrieval Eval + End-to-End LLM-as-a-Judge Evaluation Harness.

Two complementary test suites:
1. Retrieval Eval (`eval`): Fast, cheap check on Hit@k, Source Recall@k, MRR,
   Keyword Coverage, and Layer-1 Abstention across dense / bm25 / hybrid.
2. End-to-End LLM-as-a-Judge (`eval-e2e`): Runs the full RAG pipeline (optionally
   with `--rerank`) and uses an independent Judge prompt to grade Faithfulness
   (no hallucinations), Answer Correctness / Proper Refusal, and Citation Validity.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .config import EVAL_SET_PATH
from .pipeline import RAGPipeline

JUDGE_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "faithfulness": {"type": "INTEGER"},
        "correctness": {"type": "INTEGER"},
        "reason": {"type": "STRING"},
    },
    "required": ["faithfulness", "correctness", "reason"],
}

JUDGE_SYSTEM_PROMPT = """You are a strict QA Auditor evaluating an AI Property Operations Assistant for a Dubai real estate company.

You will receive:
- QUESTION
- EXPECT_ABSTAIN (true if the question is out-of-scope and the assistant MUST refuse to answer; false if answerable from the corpus)
- EXPECTED_FACTS (key facts that should be covered if answerable)
- RETRIEVED_CONTEXT (the exact chunks shown to the assistant, or NONE if blocked early)
- ASSISTANT_ANSWER (the assistant's final response)

Grade strictly on two binary metrics (0 or 1):
1. faithfulness (0 or 1):
   - 1 if EVERY factual claim in ASSISTANT_ANSWER is supported by RETRIEVED_CONTEXT (or if the assistant properly refuses without inventing facts).
   - 0 if the assistant invents any number, law, fee, or policy not present in RETRIEVED_CONTEXT.
2. correctness (0 or 1):
   - If EXPECT_ABSTAIN is true: 1 ONLY if the assistant clearly refuses / states the knowledge base does not cover it; 0 if it tries to answer from general knowledge or guesses.
   - If EXPECT_ABSTAIN is false: 1 if the assistant accurately covers the EXPECTED_FACTS (in any language matching the question); 0 if key facts are missing or wrong.

Return ONLY valid JSON (no markdown fences):
{"faithfulness": 0 or 1, "correctness": 0 or 1, "reason": "brief 1-sentence audit note"}
"""


@dataclass
class ModeMetrics:
    mode: str
    n_answerable: int
    hit_at_k: float
    source_recall_at_k: float
    mrr: float
    keyword_coverage: float
    abstention_accuracy: float


@dataclass
class E2ECaseResult:
    case_id: str
    category: str
    expect_abstain: bool
    abstained_gate: bool
    faithfulness: int
    correctness: int
    citations_valid: bool
    latency_ms: float
    reason: str
    answer_preview: str


def _extract_json_obj(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Judge did not return a JSON object: {raw[:200]}")
    return json.loads(cleaned[start : end + 1])


def evaluate_mode(
    pipeline: RAGPipeline,
    eval_cases: list[dict],
    mode: str,
    top_k: int = 5,
) -> tuple[ModeMetrics, list[dict]]:
    answerable_hits = 0
    total_source_recall = 0.0
    total_mrr = 0.0
    total_kw_cov = 0.0
    n_answerable = 0

    abstain_correct = 0
    n_abstain = 0
    details: list[dict] = []

    for case in eval_cases:
        hits, latency_ms = pipeline.retrieve(case["query"], top_k=top_k, mode=mode)
        passes_gate = pipeline._passes_relevance_gate(hits, mode)
        abstained = not passes_gate

        if case.get("expect_abstain", False):
            n_abstain += 1
            ok = abstained
            if ok:
                abstain_correct += 1
            details.append(
                {
                    "id": case["id"],
                    "mode": mode,
                    "expect_abstain": True,
                    "abstained": abstained,
                    "passed": ok,
                    "top_dense": round(hits[0].dense_score, 3) if hits else 0.0,
                    "top_bm25": round(hits[0].bm25_score, 3) if hits else 0.0,
                }
            )
            continue

        n_answerable += 1
        expected_sources = set(case["expected_sources"])
        retrieved_sources = [h.chunk.source for h in hits]
        retrieved_set = set(retrieved_sources)

        matched_sources = expected_sources & retrieved_set
        src_recall = len(matched_sources) / len(expected_sources) if expected_sources else 1.0
        total_source_recall += src_recall

        if expected_sources.issubset(retrieved_set):
            answerable_hits += 1

        rr = 0.0
        for rank, src in enumerate(retrieved_sources, start=1):
            if src in expected_sources:
                rr = 1.0 / rank
                break
        total_mrr += rr

        combined_text = "\n".join(h.chunk.text for h in hits).lower()
        expected_kws = case.get("expected_keywords", [])
        kw_hits = sum(1 for kw in expected_kws if kw.lower() in combined_text)
        kw_cov = kw_hits / len(expected_kws) if expected_kws else 1.0
        total_kw_cov += kw_cov

        details.append(
            {
                "id": case["id"],
                "mode": mode,
                "expect_abstain": False,
                "abstained": abstained,
                "source_recall": round(src_recall, 2),
                "rr": round(rr, 2),
                "keyword_cov": round(kw_cov, 2),
                "retrieved_sources": list(dict.fromkeys(retrieved_sources)),
                "latency_ms": round(latency_ms, 1),
            }
        )

    metrics = ModeMetrics(
        mode=mode,
        n_answerable=n_answerable,
        hit_at_k=answerable_hits / n_answerable if n_answerable else 0.0,
        source_recall_at_k=total_source_recall / n_answerable if n_answerable else 0.0,
        mrr=total_mrr / n_answerable if n_answerable else 0.0,
        keyword_coverage=total_kw_cov / n_answerable if n_answerable else 0.0,
        abstention_accuracy=abstain_correct / n_abstain if n_abstain else 1.0,
    )
    return metrics, details


def run_benchmark(
    pipeline: RAGPipeline,
    eval_path: Path = EVAL_SET_PATH,
    top_k: int = 5,
    modes: tuple[str, ...] = ("dense", "bm25", "hybrid"),
) -> tuple[list[ModeMetrics], dict[str, list[dict]]]:
    eval_cases = json.loads(eval_path.read_text(encoding="utf-8"))
    summary: list[ModeMetrics] = []
    all_details: dict[str, list[dict]] = {}
    for mode in modes:
        m, d = evaluate_mode(pipeline, eval_cases, mode=mode, top_k=top_k)
        summary.append(m)
        all_details[mode] = d
    return summary, all_details


def run_e2e_judge_benchmark(
    pipeline: RAGPipeline,
    eval_path: Path = EVAL_SET_PATH,
    top_k: int = 5,
    mode: str = "hybrid",
    rerank: bool = False,
    limit: int | None = None,
    case_ids: list[str] | None = None,
    delay_seconds: float = 0.0,
) -> list[E2ECaseResult]:
    import time

    if pipeline.llm.name == "mock":
        raise RuntimeError(
            "eval-e2e requires a real LLM provider (set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY)."
        )

    eval_cases = json.loads(eval_path.read_text(encoding="utf-8"))
    if case_ids:
        wanted = set(case_ids)
        eval_cases = [c for c in eval_cases if c["id"] in wanted]
    if limit:
        eval_cases = eval_cases[:limit]

    results: list[E2ECaseResult] = []
    for idx, case in enumerate(eval_cases):
        if idx > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)
        resp = pipeline.query(case["query"], top_k=top_k, mode=mode, rerank=rerank)

        context_text = (
            "\n\n".join(f"[{h.chunk.chunk_id}]\n{h.chunk.text}" for h in resp.retrieved)
            if resp.retrieved
            else "NONE (blocked before generation)"
        )
        judge_prompt = (
            f"QUESTION: {case['query']}\n"
            f"EXPECT_ABSTAIN: {str(case.get('expect_abstain', False)).lower()}\n"
            f"EXPECTED_FACTS: {json.dumps(case.get('expected_keywords', []))}\n\n"
            f"RETRIEVED_CONTEXT:\n{context_text}\n\n"
            f"ASSISTANT_ANSWER:\n{resp.answer}"
        )

        verdict_raw = pipeline.llm.generate(
            JUDGE_SYSTEM_PROMPT,
            judge_prompt,
            temperature=0.0,
            json_mode=True,
            response_schema=JUDGE_RESPONSE_SCHEMA,
        )
        verdict = _extract_json_obj(verdict_raw.text)

        expect_abstain = bool(case.get("expect_abstain", False))
        # Citations valid if no hallucinated IDs AND (either abstained/expected abstain OR >=1 verified citation)
        citations_valid = (not resp.warnings) and (
            expect_abstain or resp.abstained or len(resp.citations_found) > 0
        )

        preview = " ".join(resp.answer.split())
        if len(preview) > 110:
            preview = preview[:107] + "..."

        results.append(
            E2ECaseResult(
                case_id=case["id"],
                category=case.get("category", ""),
                expect_abstain=expect_abstain,
                abstained_gate=resp.abstained,
                faithfulness=int(verdict.get("faithfulness", 0)),
                correctness=int(verdict.get("correctness", 0)),
                citations_valid=citations_valid,
                latency_ms=round(resp.retrieval_ms + resp.rerank_ms + resp.generation_ms, 1),
                reason=str(verdict.get("reason", "")).strip(),
                answer_preview=preview,
            )
        )
    return results


@dataclass
class EmbedderBenchmarkRow:
    provider: str
    model: str
    residency: str
    dim: int
    ingest_ms: float
    avg_query_ms: float
    dense_hit_at_k: float
    dense_mrr: float
    hybrid_kw_cov: float
    arabic_hit: bool


def benchmark_embedders(
    provider_names: list[str],
    eval_path: Path = EVAL_SET_PATH,
    top_k: int = 5,
) -> list[EmbedderBenchmarkRow]:
    """Compare embedding providers head-to-head on latency, accuracy, Arabic recall, and residency."""
    import dataclasses
    import tempfile

    from .config import RAGConfig
    from .providers import MockGroundedLLMProvider, build_embedding_provider

    base_cfg = RAGConfig.from_env()
    eval_cases = json.loads(eval_path.read_text(encoding="utf-8"))
    rows: list[EmbedderBenchmarkRow] = []

    with tempfile.TemporaryDirectory(prefix="rag_embed_bench_") as tmpdir:
        for pname in provider_names:
            tmp_index = Path(tmpdir) / f"index_{pname}.sqlite"
            cfg = dataclasses.replace(
                base_cfg,
                embedding_provider=pname,
                index_path=tmp_index,
            )
            embedder = build_embedding_provider(cfg)
            pipe = RAGPipeline(config=cfg, embedder=embedder, llm=MockGroundedLLMProvider())
            ing_stats = pipe.ingest()

            dense_metrics, dense_details = evaluate_mode(pipe, eval_cases, mode="dense", top_k=top_k)
            hybrid_metrics, _ = evaluate_mode(pipe, eval_cases, mode="hybrid", top_k=top_k)

            latencies = [d["latency_ms"] for d in dense_details if "latency_ms" in d]
            avg_q_ms = sum(latencies) / len(latencies) if latencies else 0.0

            arabic_cases = [d for d in dense_details if d["id"] == "q10_arabic_rent_notice"]
            arabic_hit = bool(arabic_cases and arabic_cases[0].get("source_recall", 0) >= 1.0)

            residency = "100% Local" if pname in {"local", "onnx", "ollama"} else "Cloud API"
            rows.append(
                EmbedderBenchmarkRow(
                    provider=embedder.name,
                    model=embedder.model,
                    residency=residency,
                    dim=int(ing_stats["embedding_dim"]),
                    ingest_ms=float(ing_stats["elapsed_ms"]),
                    avg_query_ms=round(avg_q_ms, 1),
                    dense_hit_at_k=dense_metrics.hit_at_k,
                    dense_mrr=dense_metrics.mrr,
                    hybrid_kw_cov=hybrid_metrics.keyword_coverage,
                    arabic_hit=arabic_hit,
                )
            )
    return rows
