#!/usr/bin/env python3
"""CLI for the UAE Real Estate From-Scratch RAG Lab."""

from __future__ import annotations

import argparse
import sys

from rag_lab.config import RAGConfig
from rag_lab.eval import benchmark_embedders, run_benchmark, run_e2e_judge_benchmark
from rag_lab.finetune.dataset_gen import (
    generate_and_validate_dataset,
    generate_local_curated_dataset,
)
from rag_lab.finetune.distill_eval import run_distillation_benchmark
from rag_lab.ops_db import format_sql_table, seed_ops_db
from rag_lab.pipeline import RAGPipeline
from rag_lab.router import AgenticOrchestrator


def _print_chunks(response) -> None:
    print("\n--- Retrieved Chunks (Sent to LLM) ---")
    if not response.retrieved:
        print("  (none)")
    for rank, hit in enumerate(response.retrieved, start=1):
        snippet = " ".join(hit.chunk.text.splitlines()[:4])
        if len(snippet) > 140:
            snippet = snippet[:137] + "..."
        rerank_info = ""
        if hit.rerank_score is not None:
            rerank_info = f" | rerank={hit.rerank_score:.1f}/10"
        print(
            f"#{rank} [{hit.chunk.chunk_id}] ({hit.chunk.doc_type}) "
            f"rrf={hit.score:.4f} | dense={hit.dense_score:.3f} (r{hit.dense_rank}) | "
            f"bm25={hit.bm25_score:.2f} (r{hit.bm25_rank or '-'}){rerank_info}"
        )
        if hit.rerank_reason:
            print(f"    rerank_reason: {hit.rerank_reason}")
        print(f"    {snippet}")

    if response.dropped_by_reranker:
        print("\n--- Dropped by Reranker (NOT Sent to LLM) ---")
        for hit in response.dropped_by_reranker[:5]:
            print(
                f"  [x] [{hit.chunk.chunk_id}] rerank={hit.rerank_score:.1f}/10 "
                f"(was dense={hit.dense_score:.3f}, bm25={hit.bm25_score:.2f}) — {hit.rerank_reason}"
            )


def _print_prompt(response) -> None:
    if getattr(response, "router_system_prompt", None):
        print("\n================ CALL 1: ROUTER (CONSTRAINED DECODING) ================")
        print("--- [ROUTER SYSTEM PROMPT (DYNAMICALLY INTROSPECTED)] ---")
        print(response.router_system_prompt.strip())
        print("\n--- [ROUTER RAW JSON RESPONSE] ---")
        print((response.router_raw_json or "").strip())
    print("\n================ FINAL SYNTHESIS PAYLOAD SENT TO LLM ================")
    if response.system_prompt is None or response.user_prompt is None:
        print(f"(No synthesis LLM call was made — blocked early: {response.abstain_reason})")
    else:
        print("--- [SYSTEM PROMPT] ---")
        print(response.system_prompt.strip())
        print("\n--- [USER PROMPT] ---")
        print(response.user_prompt.strip())
    print("=====================================================================")


def cmd_ingest(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline(RAGConfig.from_env())
    stats = pipeline.ingest()
    print("Ingestion complete:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return 0


def cmd_seed_db(args: argparse.Namespace) -> int:
    counts = seed_ops_db()
    print("Seeded operations database (data/ops.sqlite):")
    for table, count in counts.items():
        print(f"  {table}: {count} rows")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline(RAGConfig.from_env())
    orch = AgenticOrchestrator(pipeline)
    resp = orch.ask(
        question=args.question,
        top_k=args.top_k,
        mode=args.mode,
        rerank=args.rerank,
        redact_pii=args.redact_pii,
        rehydrate_pii=not args.no_rehydrate,
    )
    print(f"Route: {resp.plan.route.upper()} | Reason: {resp.plan.reasoning}")
    tok_info = ""
    if resp.input_tokens is not None:
        tok_info = f" | tokens(in/out)={resp.input_tokens}/{resp.output_tokens}"
    print(
        f"Latency: plan={resp.plan_ms}ms, sql={resp.sql_ms}ms, "
        f"retrieve={resp.retrieval_ms}ms, rerank={resp.rerank_ms}ms, "
        f"generate={resp.generation_ms}ms{tok_info}"
    )
    if args.redact_pii:
        print(
            f"UAE PDPL Privacy Vault: redacted={resp.pii_audit or 'none'} "
            f"| rehydrated_locally={resp.pii_rehydrated}"
        )

    if resp.sql_result is not None:
        repair_tag = " (auto-repaired)" if resp.sql_repaired else ""
        print(f"\n--- Executed SQL{repair_tag} ---")
        print(resp.sql_result.sql)
        print(f"\n--- SQL Result ({resp.sql_result.row_count} rows) ---")
        print(format_sql_table(resp.sql_result))
    elif resp.sql_error:
        print(f"\nSQL ERROR: {resp.sql_error}")

    print("\n=== Answer ===")
    print(resp.answer)
    if resp.citations_found:
        print(f"\nVerified citations: {', '.join(resp.citations_found)}")

    if args.show_chunks and (resp.retrieved or resp.dropped_by_reranker):
        _print_chunks(resp)
    if args.show_prompt:
        _print_prompt(resp)
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline(RAGConfig.from_env())
    resp = pipeline.query(
        question=args.question,
        top_k=args.top_k,
        mode=args.mode,
        doc_type=args.doc_type,
        source=args.source,
        rerank=args.rerank,
        redact_pii=args.redact_pii,
        rehydrate_pii=not args.no_rehydrate,
    )
    print(
        f"Embedder: {resp.embedding_model} | LLM: {resp.llm_model} "
        f"| Mode: {resp.mode} | Rerank: {resp.reranked}"
    )
    tok_info = ""
    if resp.input_tokens is not None:
        tok_info = f" | tokens(in/out)={resp.input_tokens}/{resp.output_tokens}"
    print(
        f"Latency: retrieve={resp.retrieval_ms}ms, rerank={resp.rerank_ms}ms, "
        f"generate={resp.generation_ms}ms{tok_info} | abstained={resp.abstained}"
    )
    if args.redact_pii:
        print(
            f"UAE PDPL Privacy Vault: redacted={resp.pii_audit or 'none'} "
            f"| rehydrated_locally={resp.pii_rehydrated}"
        )
    if resp.abstain_reason:
        print(f"Abstain gate: {resp.abstain_reason}")
    print("\n=== Answer ===")
    print(resp.answer)
    if resp.citations_found:
        print(f"\nVerified citations: {', '.join(resp.citations_found)}")
    for w in resp.warnings:
        print(f"WARNING: {w}")
    if args.show_chunks:
        _print_chunks(resp)
    if args.show_prompt:
        _print_prompt(resp)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline(RAGConfig.from_env())
    summary, details = run_benchmark(pipeline, top_k=args.top_k)
    min_d = pipeline.config.effective_min_dense_score(pipeline.embedder.name)
    print(
        f"Retrieval Benchmark (top_k={args.top_k}, embedder={pipeline.embedder.name}:{pipeline.embedder.model}, "
        f"min_dense={min_d}, min_bm25={pipeline.config.min_bm25_score})"
    )
    print("-" * 82)
    print(
        f"{'Mode':<10} {'Hit@k':>10} {'SrcRecall@k':>14} {'MRR':>10} "
        f"{'KeywdCov':>12} {'AbstainAcc':>14}"
    )
    print("-" * 82)
    for m in summary:
        print(
            f"{m.mode:<10} {m.hit_at_k:>9.0%} {m.source_recall_at_k:>13.0%} "
            f"{m.mrr:>10.3f} {m.keyword_coverage:>11.0%} {m.abstention_accuracy:>13.0%}"
        )
    print("-" * 82)

    if args.verbose:
        print("\nPer-query breakdown (hybrid):")
        for row in details["hybrid"]:
            print(" ", row)
    return 0


def cmd_eval_e2e(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline(RAGConfig.from_env())
    case_ids = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
    results = run_e2e_judge_benchmark(
        pipeline,
        top_k=args.top_k,
        mode=args.mode,
        rerank=args.rerank,
        limit=args.limit,
        case_ids=case_ids,
        delay_seconds=args.delay,
    )
    n = len(results)
    faith = sum(r.faithfulness for r in results) / n
    corr = sum(r.correctness for r in results) / n
    cites = sum(1 for r in results if r.citations_valid) / n
    avg_ms = sum(r.latency_ms for r in results) / n

    print(
        f"End-to-End LLM-as-a-Judge Eval (n={n}, mode={args.mode}, rerank={args.rerank}, "
        f"llm={pipeline.llm.name}:{pipeline.llm.model})"
    )
    print("-" * 96)
    print(
        f"{'Case ID':<26} {'GateAbst':>8} {'Faith':>7} {'Corr':>6} {'CiteOK':>7} {'ms':>8}  Judge Note"
    )
    print("-" * 96)
    for r in results:
        print(
            f"{r.case_id:<26} {str(r.abstained_gate):>8} {r.faithfulness:>7} "
            f"{r.correctness:>6} {str(r.citations_valid):>7} {r.latency_ms:>8.0f}  {r.reason}"
        )
    print("-" * 96)
    print(
        f"SUMMARY: Faithfulness={faith:.0%} | Correctness={corr:.0%} | "
        f"CitationValidity={cites:.0%} | AvgLatency={avg_ms:.0f}ms"
    )
    return 0


def cmd_benchmark_embedders(args: argparse.Namespace) -> int:
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    rows = benchmark_embedders(providers, top_k=args.top_k)
    print(f"Embedding Provider Head-to-Head Benchmark (top_k={args.top_k})")
    print("-" * 116)
    print(
        f"{'Provider':<10} {'Model':<36} {'Residency':<11} {'Dim':>5} "
        f"{'IngestMs':>9} {'QueryMs':>8} {'Hit@k':>7} {'MRR':>7} {'HybKW':>7} {'Arabic':>7}"
    )
    print("-" * 116)
    for r in rows:
        m_short = r.model if len(r.model) <= 35 else "..." + r.model[-32:]
        print(
            f"{r.provider:<10} {m_short:<36} {r.residency:<11} {r.dim:>5} "
            f"{r.ingest_ms:>9.1f} {r.avg_query_ms:>8.1f} {r.dense_hit_at_k:>6.0%} "
            f"{r.dense_mrr:>7.3f} {r.hybrid_kw_cov:>6.0%} {str(r.arabic_hit):>7}"
        )
    print("-" * 116)
    return 0


def cmd_ft_generate(args: argparse.Namespace) -> int:
    if args.local_synthetic:
        stats = generate_local_curated_dataset(
            target_count=args.count, eval_ratio=args.eval_ratio
        )
    else:
        stats = generate_and_validate_dataset(
            target_count=args.count, eval_ratio=args.eval_ratio
        )
    print("Synthetic SFT Dataset Generated & Deterministically Verified:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return 0


def cmd_ft_distill_eval(args: argparse.Namespace) -> int:
    rows, cases = run_distillation_benchmark(include_cloud_teacher=not args.local_only)
    print("Model Distillation Benchmark (Held-Out eval.jsonl)")
    print("-" * 120)
    print(
        f"{'Model':<44} {'Residency':<15} {'TrainMs':>8} {'InferMs':>8} "
        f"{'PrioAcc':>8} {'FinAcc':>8} {'ExactAll':>9}  Cost"
    )
    print("-" * 120)
    for r in rows:
        print(
            f"{r.model_label:<44} {r.residency:<15} {r.train_ms:>8.1f} {r.avg_infer_ms:>8.1f} "
            f"{r.priority_acc:>7.0%} {r.payer_tier_acc:>7.0%} {r.exact_all_acc:>8.0%}  {r.est_cost_per_10k}"
        )
    print("-" * 120)
    if args.verbose:
        print("\nHeld-out eval predictions (Local Distilled Student):")
        for c in cases:
            mark = "OK " if c["ok"] else "ERR"
            print(f"  [{mark}] ({c['ms']}ms) truth={c['truth']} | pred={c['student']} | {c['msg']}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    pipeline = RAGPipeline(RAGConfig.from_env())
    print(
        f"Interactive RAG Lab | embedder={pipeline.embedder.name}:{pipeline.embedder.model} "
        f"| llm={pipeline.llm.name}:{pipeline.llm.model} | mode={args.mode} "
        f"| rerank={args.rerank} | redact_pii={args.redact_pii}"
    )
    print("Type a question (or 'quit' to exit).\n")
    while True:
        try:
            q = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in {"quit", "exit"}:
            break
        resp = pipeline.query(
            q,
            top_k=args.top_k,
            mode=args.mode,
            doc_type=args.doc_type,
            rerank=args.rerank,
            redact_pii=args.redact_pii,
            rehydrate_pii=not args.no_rehydrate,
        )
        print(
            f"\nAssistant ({resp.retrieval_ms}ms ret / {resp.rerank_ms}ms rerank / {resp.generation_ms}ms gen):\n"
            f"{resp.answer}\n"
        )
        if args.redact_pii and resp.pii_audit:
            print(f"[PDPL Vault] redacted={resp.pii_audit} | rehydrated={resp.pii_rehydrated}\n")
        if resp.abstain_reason:
            print(f"[Gate] {resp.abstain_reason}\n")
        if args.show_chunks:
            _print_chunks(resp)
            print()
        if args.show_prompt:
            _print_prompt(resp)
            print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="UAE Real Estate From-Scratch RAG Lab")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Chunk & embed data/corpus/ into SQLite")
    p_ing.set_defaults(func=cmd_ingest)

    p_seed = sub.add_parser("seed-db", help="Create & seed live operations DB (data/ops.sqlite)")
    p_seed.set_defaults(func=cmd_seed_db)

    p_ask = sub.add_parser("ask", help="Agentic router: automatically routes to SQL, RAG, or Hybrid SQL+RAG")
    p_ask.add_argument("question", help="Operational or policy question")
    p_ask.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--rerank", action="store_true", help="Enable two-stage reranking on RAG leg")
    p_ask.add_argument("--redact-pii", action="store_true", help="Enable UAE PDPL local PII redaction vault before external LLM calls")
    p_ask.add_argument("--no-rehydrate", action="store_true", help="Keep PII masked in final output (for external bots/logs)")
    p_ask.add_argument("--show-chunks", action="store_true", help="Print retrieved & dropped RAG chunks")
    p_ask.add_argument("--show-prompt", action="store_true", help="Print exact final prompt sent to the LLM")
    p_ask.set_defaults(func=cmd_ask)

    p_q = sub.add_parser("query", help="Run a single RAG query")
    p_q.add_argument("question", help="User question")
    p_q.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p_q.add_argument("--top-k", type=int, default=5)
    p_q.add_argument("--doc-type", choices=["regulation", "contract", "internal_sop", "general"])
    p_q.add_argument("--source", help="Filter to a single filename (e.g. rera_tenancy_rules.md)")
    p_q.add_argument("--rerank", action="store_true", help="Enable two-stage LLM reranking")
    p_q.add_argument("--redact-pii", action="store_true", help="Enable UAE PDPL local PII redaction vault before external LLM calls")
    p_q.add_argument("--no-rehydrate", action="store_true", help="Keep PII masked in final output")
    p_q.add_argument("--show-chunks", action="store_true", help="Print retrieved & dropped chunks")
    p_q.add_argument("--show-prompt", action="store_true", help="Print the exact system & user prompt sent to the LLM")
    p_q.set_defaults(func=cmd_query)

    p_ev = sub.add_parser("eval", help="Compare dense vs bm25 vs hybrid retrieval on golden eval set")
    p_ev.add_argument("--top-k", type=int, default=5)
    p_ev.add_argument("--verbose", action="store_true", help="Print per-query hybrid diagnostics")
    p_ev.set_defaults(func=cmd_eval)

    p_e2e = sub.add_parser("eval-e2e", help="Run full RAG + LLM-as-a-Judge faithfulness & correctness audit")
    p_e2e.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p_e2e.add_argument("--top-k", type=int, default=5)
    p_e2e.add_argument("--rerank", action="store_true", help="Evaluate with two-stage reranking enabled")
    p_e2e.add_argument("--limit", type=int, help="Optional cap on number of cases to run")
    p_e2e.add_argument("--cases", help="Comma-separated case IDs to run (e.g. q03_ac_summer_cross_doc,q08_near_domain_abudhabi)")
    p_e2e.add_argument("--delay", type=float, default=1.5, help="Seconds to pause between cases (helps avoid free-tier RPM limits)")
    p_e2e.set_defaults(func=cmd_eval_e2e)

    p_be = sub.add_parser("benchmark-embedders", help="Head-to-head benchmark of local vs cloud embedding providers")
    p_be.add_argument(
        "--providers",
        default="local,onnx,gemini",
        help="Comma-separated embedders to compare (local,onnx,ollama,gemini,openai)",
    )
    p_be.add_argument("--top-k", type=int, default=5)
    p_be.set_defaults(func=cmd_benchmark_embedders)

    p_ftg = sub.add_parser("ft-generate", help="Generate & validate synthetic SFT JSONL dataset (train/eval)")
    p_ftg.add_argument("--count", type=int, default=32, help="Target number of verified examples")
    p_ftg.add_argument("--eval-ratio", type=float, default=0.25, help="Fraction held out for eval.jsonl")
    p_ftg.add_argument("--local-synthetic", action="store_true", help="Generate realistic Dubai SFT dataset offline (zero API quota)")
    p_ftg.set_defaults(func=cmd_ft_generate)

    p_ftd = sub.add_parser("ft-distill-eval", help="Train local distilled student on train.jsonl & benchmark on eval.jsonl")
    p_ftd.add_argument("--local-only", action="store_true", help="Skip cloud teacher eval calls")
    p_ftd.add_argument("--verbose", action="store_true", help="Print per-example held-out predictions")
    p_ftd.set_defaults(func=cmd_ft_distill_eval)

    p_chat = sub.add_parser("chat", help="Interactive REPL")
    p_chat.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    p_chat.add_argument("--top-k", type=int, default=5)
    p_chat.add_argument("--doc-type", choices=["regulation", "contract", "internal_sop", "general"])
    p_chat.add_argument("--rerank", action="store_true", help="Enable two-stage LLM reranking")
    p_chat.add_argument("--redact-pii", action="store_true", help="Enable UAE PDPL local PII redaction vault before external LLM calls")
    p_chat.add_argument("--no-rehydrate", action="store_true", help="Keep PII masked in final output")
    p_chat.add_argument("--show-chunks", action="store_true")
    p_chat.add_argument("--show-prompt", action="store_true", help="Print exact system & user prompt sent to the LLM")
    p_chat.set_defaults(func=cmd_chat)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
