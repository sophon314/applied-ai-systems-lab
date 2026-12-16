"""Agentic Query Router & Orchestrator (SQL + RAG Hybrid) with Constrained Decoding.

Production hardening applied:
1. Token-level Constrained Decoding (`response_schema`): Enforces exact JSON keys,
   types, and enum values (`sql` | `rag` | `hybrid_sql_rag`) via provider logit masking.
2. Zero hardcoded schema/doc lists in the prompt: SQL tables/columns and indexed RAG
   documents are introspected dynamically at runtime so adding a DB column or new SOP
   file requires ZERO prompt edits.
3. Full glass-box trace: captures the exact Router prompt, raw constrained JSON output,
   executed SQL, RAG chunks, and final synthesis prompt.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .ops_db import (
    OPS_DB_PATH,
    SQLQueryResult,
    execute_readonly_sql,
    format_sql_table,
    introspect_schema,
)
from .pipeline import RAGPipeline
from .privacy import PIIVault
from .store import RetrievedChunk

REFERENCE_DATE = "2026-12-05"

# Token-level constrained decoding schema for the Router (Gemini responseSchema / OpenAPI 3.0 subset)
ROUTE_PLAN_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "route": {
            "type": "STRING",
            "enum": ["sql", "rag", "hybrid_sql_rag"],
            "description": "Execution route based on whether live DB rows, policy docs, or both are needed.",
        },
        "reasoning": {
            "type": "STRING",
            "description": "Brief 1-sentence justification for the selected route.",
        },
        "sql_query": {
            "type": "STRING",
            "nullable": True,
            "description": "Single read-only SQLite SELECT query (null if route is 'rag').",
        },
        "rag_query": {
            "type": "STRING",
            "nullable": True,
            "description": "Focused English search query for policies/laws (null if route is 'sql').",
        },
    },
    "required": ["route", "reasoning", "sql_query", "rag_query"],
}

SQL_REPAIR_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "sql_query": {
            "type": "STRING",
            "description": "Corrected single read-only SQLite SELECT query.",
        },
    },
    "required": ["sql_query"],
}

SYNTHESIS_SYSTEM_PROMPT = f"""You are an AI Property Operations Assistant for Al Noor Property Management LLC (Dubai, UAE).
Today's reference date is {REFERENCE_DATE}.

STRICT GROUNDING RULES:
1. Base EVERY number, unit detail, and operational fact strictly on the LIVE SQL RESULTS and cite records inline like [SQL: MG-1402] or [SQL: T-501].
2. Base EVERY legal rule, SLA target, fee threshold, and approval requirement strictly on the POLICY CONTEXT CHUNKS and cite them inline like [chunk_id].
3. Show your math clearly when computing rent increase brackets (% below RERA avg = (rera_avg - current_rent) / rera_avg * 100), days until expiry, or AED thresholds.
4. If the SQL query returned 0 rows or a policy is missing from the chunks, state that clearly — NEVER invent rows, numbers, or rules.
5. Reply in the same language as the user's question while keeping [SQL: ...] and [chunk_id] citations exact.
"""


def build_router_system_prompt(schema_text: str, corpus_catalog: list[dict[str, object]]) -> str:
    """Assemble the router prompt dynamically from live DB metadata + indexed RAG catalog."""
    if corpus_catalog:
        doc_lines = [
            f"- {d['source']} ({d['doc_type']}, {d['chunks']} chunks): {', '.join(d['topics'])}"
            for d in corpus_catalog
        ]
        rag_catalog_text = "\n".join(doc_lines)
    else:
        rag_catalog_text = "(No documents indexed yet)"

    return f"""You are a Query Planner & Router for Al Noor Property Management LLC (Dubai, UAE).
Today's reference date is {REFERENCE_DATE}.

AVAILABLE TOOLS:
1. Live Operations SQL Database:
{schema_text}

2. Indexed RAG Knowledge Base (Dubai regulations & internal SOPs):
{rag_catalog_text}

ROUTING RULES:
- "sql": Question ONLY needs live records/counts/filters from the SQL tables.
- "rag": Question ONLY asks about general policies, laws, SOPs, or out-of-scope topics (no specific units, leases, or live tickets).
- "hybrid_sql_rag": Question references live units/leases/tickets/portfolio records AND requires applying policies, laws, SLAs, or approval rules to them.

SQLITE RULES (when route is "sql" or "hybrid_sql_rag"):
- Single read-only SELECT query, no semicolons, no mutating statements.
- Use `julianday(lease_end) - julianday('{REFERENCE_DATE}')` for days until expiry.
- Do NOT select PII columns (`tenant_emirates_id`, `tenant_phone`) unless the user explicitly asks for them.
- Always include identifying columns (`unit_code`, `lease_id`, or `ticket_id`) for inline citations.
- When checking Move-In NOC or onboarding readiness, always include `master_developer`, `landlord_service_charges_paid`, and `lease_start`.
"""


@dataclass
class RoutePlan:
    route: str
    reasoning: str
    sql_query: str | None
    rag_query: str | None


@dataclass
class AgenticResponse:
    question: str
    plan: RoutePlan
    answer: str
    router_system_prompt: str | None = None
    router_raw_json: str | None = None
    sql_result: SQLQueryResult | None = None
    sql_repaired: bool = False
    sql_error: str | None = None
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    dropped_by_reranker: list[RetrievedChunk] = field(default_factory=list)
    citations_found: list[str] = field(default_factory=list)
    abstained: bool = False
    abstain_reason: str | None = None
    plan_ms: float = 0.0
    sql_ms: float = 0.0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    system_prompt: str | None = None
    user_prompt: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    pii_audit: dict[str, int] = field(default_factory=dict)
    pii_rehydrated: bool = False


def _parse_json_obj(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Expected JSON object from router, got: {raw[:200]}")
    return json.loads(cleaned[start : end + 1])


class AgenticOrchestrator:
    """Combines read-only SQLite operations DB with our from-scratch RAGPipeline."""

    def __init__(self, rag: RAGPipeline, ops_db_path=OPS_DB_PATH) -> None:
        self.rag = rag
        self.ops_db_path = ops_db_path

    def _plan(self, question: str) -> tuple[RoutePlan, str, str, float]:
        if self.rag.llm.name == "mock":
            raise RuntimeError(
                "The agentic SQL+RAG router requires a real LLM provider (set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY)."
            )
        schema_text = introspect_schema(self.ops_db_path)
        corpus_catalog = self.rag.store.get_corpus_catalog()
        router_sys = build_router_system_prompt(schema_text, corpus_catalog)

        t0 = time.perf_counter()
        res = self.rag.llm.generate(
            router_sys,
            f"USER QUESTION: {question}",
            temperature=0.0,
            json_mode=True,
            response_schema=ROUTE_PLAN_SCHEMA,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        data = _parse_json_obj(res.text)
        route = str(data.get("route", "rag")).strip().lower()
        if route not in {"sql", "rag", "hybrid_sql_rag"}:
            raise ValueError(f"Router violated schema enum: {route!r}")
        plan = RoutePlan(
            route=route,
            reasoning=str(data.get("reasoning", "")).strip(),
            sql_query=data.get("sql_query") or None,
            rag_query=data.get("rag_query") or None,
        )
        return plan, router_sys, res.text, elapsed_ms

    def _run_sql_with_repair(
        self, question: str, sql: str
    ) -> tuple[SQLQueryResult | None, bool, str | None, float]:
        t0 = time.perf_counter()
        try:
            result = execute_readonly_sql(sql, db_path=self.ops_db_path)
            return result, False, None, round((time.perf_counter() - t0) * 1000, 1)
        except Exception as first_err:
            schema_text = introspect_schema(self.ops_db_path)
            repair_prompt = (
                f"The following SQLite query failed.\n"
                f"USER QUESTION: {question}\n"
                f"FAILED SQL: {sql}\n"
                f"ERROR: {first_err}\n\n"
                f"LIVE SCHEMA:\n{schema_text}"
            )
            try:
                fix_res = self.rag.llm.generate(
                    "Fix the read-only SQLite SELECT query based on the error and live schema.",
                    repair_prompt,
                    temperature=0.0,
                    json_mode=True,
                    response_schema=SQL_REPAIR_SCHEMA,
                )
                fixed_sql = _parse_json_obj(fix_res.text).get("sql_query", "")
                result = execute_readonly_sql(fixed_sql, db_path=self.ops_db_path)
                return result, True, None, round((time.perf_counter() - t0) * 1000, 1)
            except Exception as second_err:
                return (
                    None,
                    True,
                    f"{first_err} | Repair failed: {second_err}",
                    round((time.perf_counter() - t0) * 1000, 1),
                )

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        mode: str = "hybrid",
        rerank: bool = False,
        redact_pii: bool = False,
        rehydrate_pii: bool = True,
    ) -> AgenticResponse:
        vault = PIIVault() if redact_pii else None
        safe_question = vault.redact(question) if vault else question

        plan, router_sys, router_raw_json, plan_ms = self._plan(safe_question)

        # Route 1: Pure RAG -> reuse full RAGPipeline (Layer-1 & Layer-2 abstention!)
        if plan.route == "rag":
            rag_resp = self.rag.query(
                question=question,
                top_k=top_k,
                mode=mode,
                rerank=rerank,
                redact_pii=redact_pii,
                rehydrate_pii=rehydrate_pii,
            )
            return AgenticResponse(
                question=question,
                plan=plan,
                answer=rag_resp.answer,
                router_system_prompt=router_sys,
                router_raw_json=router_raw_json,
                retrieved=rag_resp.retrieved,
                dropped_by_reranker=rag_resp.dropped_by_reranker,
                citations_found=rag_resp.citations_found,
                abstained=rag_resp.abstained,
                abstain_reason=rag_resp.abstain_reason,
                plan_ms=plan_ms,
                retrieval_ms=rag_resp.retrieval_ms,
                rerank_ms=rag_resp.rerank_ms,
                generation_ms=rag_resp.generation_ms,
                system_prompt=rag_resp.system_prompt,
                user_prompt=rag_resp.user_prompt,
                input_tokens=rag_resp.input_tokens,
                output_tokens=rag_resp.output_tokens,
                pii_audit=rag_resp.pii_audit,
                pii_rehydrated=rag_resp.pii_rehydrated,
            )

        # Route 2 & 3: Execute SQL (+ RAG if hybrid_sql_rag)
        sql_result: SQLQueryResult | None = None
        sql_repaired = False
        sql_error: str | None = None
        sql_ms = 0.0

        if plan.sql_query:
            sql_result, sql_repaired, sql_error, sql_ms = self._run_sql_with_repair(
                safe_question, plan.sql_query
            )

        # Register structured SQL PII values in the local vault BEFORE formatting for the LLM
        if vault and sql_result is not None:
            vault.register_sql_rows(sql_result.rows)

        retrieved: list[RetrievedChunk] = []
        dropped: list[RetrievedChunk] = []
        retrieval_ms = 0.0
        rerank_ms = 0.0

        if plan.route == "hybrid_sql_rag":
            rag_q = plan.rag_query or safe_question
            final_k = top_k or self.rag.config.top_k
            fetch_k = max(self.rag.config.rerank_fetch_k, final_k) if rerank else final_k
            hits, retrieval_ms = self.rag.retrieve(rag_q, top_k=fetch_k, mode=mode)
            if rerank:
                retrieved, dropped, rerank_ms = self.rag.reranker.rerank(
                    query=rag_q,
                    candidates=hits,
                    top_k=final_k,
                    min_score=self.rag.config.rerank_min_score,
                )
            else:
                retrieved = hits[:final_k]

        sections: list[str] = []
        if sql_result is not None:
            raw_table = format_sql_table(sql_result)
            safe_table = vault.redact(raw_table) if vault else raw_table
            sections.append(
                f"LIVE SQL QUERY EXECUTED:\n```sql\n{sql_result.sql}\n```\n\n"
                f"LIVE SQL RESULTS ({sql_result.row_count} rows):\n{safe_table}"
            )
        elif sql_error:
            sections.append(f"SQL EXECUTION ERROR: {sql_error}")

        valid_ids = set()
        if retrieved:
            blocks = []
            for h in retrieved:
                valid_ids.add(h.chunk.chunk_id)
                chunk_text = vault.redact(h.chunk.text) if vault else h.chunk.text
                blocks.append(f"[CHUNK {h.chunk.chunk_id}]\n{chunk_text}")
            sections.append("POLICY & LAW CONTEXT CHUNKS:\n\n" + "\n\n---\n\n".join(blocks))

        user_prompt = (
            "\n\n====================================\n\n".join(sections)
            + f"\n\nUSER QUESTION: {safe_question}\n\n"
            "Synthesize an accurate, actionable answer citing SQL records as [SQL: <id>] "
            "and policy chunks as [chunk_id]."
        )
        if vault:
            user_prompt += (
                "\nPreserve any privacy placeholders like <PERSON_1>, <EMIRATES_ID_1>, "
                "<UAE_PHONE_1>, <UAE_IBAN_1> verbatim in your response."
            )
            vault.assert_no_raw_pii(user_prompt)

        t_gen = time.perf_counter()
        llm_res = self.rag.llm.generate(SYNTHESIS_SYSTEM_PROMPT, user_prompt, temperature=0.0)
        generation_ms = round((time.perf_counter() - t_gen) * 1000, 1)

        final_answer = (
            vault.rehydrate(llm_res.text) if (vault and rehydrate_pii) else llm_res.text
        )

        cited = re.findall(r"\[([a-zA-Z0-9_\-: ]+)\]", final_answer)
        verified_cites = []
        for raw_c in dict.fromkeys(cited):
            norm = raw_c.replace("chunk_id:", "").strip()
            if norm in valid_ids or raw_c.startswith("SQL:"):
                verified_cites.append(norm if norm in valid_ids else raw_c)

        return AgenticResponse(
            question=question,
            plan=plan,
            answer=final_answer,
            router_system_prompt=router_sys,
            router_raw_json=router_raw_json,
            sql_result=sql_result,
            sql_repaired=sql_repaired,
            sql_error=sql_error,
            retrieved=retrieved,
            dropped_by_reranker=dropped,
            citations_found=verified_cites,
            plan_ms=plan_ms,
            sql_ms=sql_ms,
            retrieval_ms=round(retrieval_ms, 1),
            rerank_ms=rerank_ms,
            generation_ms=generation_ms,
            system_prompt=SYNTHESIS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            input_tokens=llm_res.input_tokens,
            output_tokens=llm_res.output_tokens,
            pii_audit=vault.audit_summary() if vault else {},
            pii_rehydrated=bool(vault and rehydrate_pii and vault.audit_summary()),
        )
