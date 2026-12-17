"""Split-Brain Dialectical Critique Engine (3-Call Architecture with Early-Exit Abstention & Narrow Falsification Audit)."""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any

sys.path.insert(0, "/Users/jun/code/agy")

from dialectic_lab.engine.retriever import (
    format_knowledge_pack,
    retrieve_book_passages,
    retrieve_concept_cards,
)
from dialectic_lab.factory.fill_canon_gaps import CANONICAL_SYSTEM_PROMPT

VERDICT_PARSE_RE = re.compile(r"Verdict:\s*(STRONG|CONDITIONAL|ABSTAIN|THEORY)\b", re.I)


def parse_verdict(text: str) -> str:
    m = VERDICT_PARSE_RE.search(text[:300])
    return m.group(1).upper() if m else "MISSING"


# ---------------------------------------------------------------------------
# CALL 1: ANALYTIC SOURCE & EQUIVOCATION INVESTIGATOR (Thinker-Agnostic IR)
# ---------------------------------------------------------------------------
INVESTIGATOR_SYSTEM = """You are a cold, rigorous Analytic Philosopher acting as Stage 1 (Source & Equivocation Investigator) of a critique engine. Do NOT use Lacanian or Hegelian jargon here. Perform pure logical and textual surgery on the user's input:

1. Extract `literal_facts`: ONLY claims/details explicitly present in the input text (zero extrapolation).
2. Identify `pivotal_detail`: Any revealing micro-detail, quoted question (e.g. a child's naive literal question!), juxtaposed clause, or ironic caveat inside the text ('none' if ordinary).
3. Test `semantic_shift` (Equivocation Check): Does the text quietly shift the definition of a key term (e.g. redefining an economic/institutional status like 'entrepreneur' into a timeless inner 'personality trait' so the label survives losing the institution; or calling firing workers 'parting ways with our family')? Write 'none' if no shift exists.
4. Test `immanent_contradiction`: Does the text's own framing rely on something that directly undermines its stated premise? ('none' if absent).
5. Note `missing_evidence` & `plain_reading` (the simplest benign conventional explanation).
6. Propose up to 2 `candidate_angles` (ranked strongest-first) ONLY if a real tension exists.
7. Assign `route` strictly:
   - `THEORY`: ONLY when NO concrete post, ad, headline, or notice is quoted and the user asks a direct conceptual question about Žižek, Lacan, Hegel, or Marx ('Explain...', 'Why does Žižek argue...'). NEVER choose `THEORY` just because the prompt says 'Give a Žižekian/Lacanian critique of this post: ...' — evaluating a quoted artifact is ALWAYS `STRONG`, `CONDITIONAL`, or `ABSTAIN`!
   - `ABSTAIN`: Routine operational, retail, hiring/expansion, transit, medical, or software notices where NO internal contradiction or semantic sleight-of-hand exists inside the text itself (e.g. bakery announcing a new cake, company opening a 30-person engineering office in Lisbon, library roof maintenance, bugfix release note)—OR genuine material worker/public gains. Even if a clever theorist *could* speculate about global labor arbitrage or consumerism, if those mechanisms are NOT evidenced in the text itself, route `ABSTAIN`!
   - `CONDITIONAL`: The input contains a genuine, concrete surface tension between two stated facts (e.g. reporting revenue growth while cutting jobs in a legacy division; rebranding a routine payroll tool as 'AI'; corporate sponsorship of a public museum; shifting remote staff to hybrid days), YET lacks internal self-incriminating rhetoric—so deeper ideological claims remain conditional on missing empirical context.
   - `STRONG`: The input text *itself* exhibits a clear internal contradiction, semantic equivocation, or self-undermining juxtaposition right on the page (no outside speculation required to prove the contradiction exists!).
8. If `route == "ABSTAIN"`, write `abstain_response` directly using the exact 3-line header (`Verdict: ABSTAIN\nSource basis: ...\nLimit/Pivot: ...\n\n<50-80 word crisp refusal declining to force theory onto ordinary material>`). Otherwise set `abstain_response` to `""`."""

INVESTIGATOR_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "route": {"type": "STRING", "enum": ["STRONG", "CONDITIONAL", "ABSTAIN", "THEORY"]},
        "literal_facts": {"type": "ARRAY", "items": {"type": "STRING"}},
        "pivotal_detail": {"type": "STRING"},
        "semantic_shift": {"type": "STRING"},
        "immanent_contradiction": {"type": "STRING"},
        "missing_evidence": {"type": "STRING"},
        "plain_reading": {"type": "STRING"},
        "candidate_angles": {"type": "ARRAY", "items": {"type": "STRING"}},
        "abstain_response": {"type": "STRING"},
    },
    "required": [
        "route",
        "literal_facts",
        "pivotal_detail",
        "semantic_shift",
        "immanent_contradiction",
        "missing_evidence",
        "plain_reading",
        "candidate_angles",
        "abstain_response",
    ],
}

# ---------------------------------------------------------------------------
# CALL 2: SPECIALIST DIALECTICAL WRITER (Locked to IR + Anti-Confusion KB)
# ---------------------------------------------------------------------------
WRITER_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "critique": {"type": "STRING"},
    },
    "required": ["critique"],
}

# ---------------------------------------------------------------------------
# CALL 3: NARROW FALSIFICATION AUDITOR (3 Objective Veto Checks Only!)
# ---------------------------------------------------------------------------
AUDITOR_SYSTEM = """You are an independent Falsification Auditor checking a draft philosophical critique against strict, objective rules. Do NOT veto a sharp critique merely because a polite corporate reading exists! Check ONLY these 3 falsifiable rules:

1. `fact_lock_ok`: Does the draft avoid fabricating fake quotes, fake numbers, or fake events *attributed to the input artifact itself*? (IMPORTANT: Using philosophical concepts like 'quilting point' or 'symbolic mandate', or providing a concrete illustrative example when `REQUIRED ROUTE` is `THEORY`, is 100% ALLOWED and MUST NOT fail `fact_lock_ok`!)
2. `concept_fidelity_ok`: Does the draft obey the `DISQUALIFYING ANTI-PATTERNS` of the retrieved Concept Cards (e.g. never equating the Lacanian Real with ordinary physical poverty/layoffs; never defining subjective violence as 'inner emotional feelings'; never using 'thesis-antithesis-synthesis')?
3. `explanatory_surplus_ok`:
   - For `STRONG`: Does the critique anchor its argument in the specific `PIVOTAL_DETAIL` / `SEMANTIC_SHIFT` / `IMMANENT_CONTRADICTION` from the text rather than generic anti-capitalist clichés?
   - For `CONDITIONAL`: Does it explicitly separate what the source establishes from what remains speculative?
   - For `THEORY`: Does it answer the exact conceptual distinction accurately with a concrete example?

If ALL 3 are true, set `passed: true` and `revised_critique: ""`.
If ANY check fails, set `passed: false` and provide `revised_critique` fixing ONLY the specific violation (while preserving the exact 3-line `Verdict: ...\nSource basis: ...\nLimit/Pivot: ...` header format!)."""

AUDITOR_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "fact_lock_ok": {"type": "BOOLEAN"},
        "concept_fidelity_ok": {"type": "BOOLEAN"},
        "explanatory_surplus_ok": {"type": "BOOLEAN"},
        "passed": {"type": "BOOLEAN"},
        "audit_note": {"type": "STRING"},
        "revised_critique": {"type": "STRING"},
    },
    "required": [
        "fact_lock_ok",
        "concept_fidelity_ok",
        "explanatory_surplus_ok",
        "passed",
        "audit_note",
        "revised_critique",
    ],
}


@dataclass
class EngineResult:
    mode: str
    verdict: str
    response: str
    llm_calls: int
    latency_ms: float
    ir: dict[str, Any] = field(default_factory=dict)
    retrieved_concepts: list[str] = field(default_factory=list)
    retrieved_books: list[str] = field(default_factory=list)
    audit: dict[str, Any] = field(default_factory=dict)


class DialecticalCritiqueEngine:
    """Supports 3 ablation modes on the exact same backend:
      - `single_call`      : Baseline single-pass prompt (no KB, no harness)
      - `rag_only`         : Single-pass + Anti-Confusion Concept KB & Book RAG
      - `full_split_brain` : Call 1 Analytic Investigator (early-exit ABSTAIN) -> Concept KB + Book RAG -> Call 2 Specialist -> Call 3 Falsification Auditor
    """

    def __init__(self, client: Any):
        self.client = client

    def run_single_call(self, user_prompt: str) -> EngineResult:
        t0 = time.perf_counter()
        res = self.client.generate_json(
            CANONICAL_SYSTEM_PROMPT,
            user_prompt,
            WRITER_SCHEMA,
            temperature=0.45,
        )
        txt = res["critique"].strip()
        return EngineResult(
            mode="single_call",
            verdict=parse_verdict(txt),
            response=txt,
            llm_calls=1,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def run_rag_only(self, user_prompt: str) -> EngineResult:
        t0 = time.perf_counter()
        cards = retrieve_concept_cards(user_prompt, top_k=2)
        passages = retrieve_book_passages(user_prompt, top_k=2)
        kb_block = format_knowledge_pack(cards, passages)
        augmented = (
            f"USER INPUT:\n{user_prompt}\n\n"
            f"REFERENCE KNOWLEDGE (use ONLY if the input genuinely earns a critique or asks a THEORY question; "
            f"if the input is mundane/routine, output Verdict: ABSTAIN and ignore the theory cards!):\n{kb_block}"
        )
        res = self.client.generate_json(
            CANONICAL_SYSTEM_PROMPT,
            augmented,
            WRITER_SCHEMA,
            temperature=0.45,
        )
        txt = res["critique"].strip()
        return EngineResult(
            mode="rag_only",
            verdict=parse_verdict(txt),
            response=txt,
            llm_calls=1,
            latency_ms=(time.perf_counter() - t0) * 1000,
            retrieved_concepts=[c["id"] for c in cards],
            retrieved_books=[p["book"] for p in passages],
        )

    def run_full_harness(self, user_prompt: str) -> EngineResult:
        t0 = time.perf_counter()
        # --- CALL 1: Analytic Source & Equivocation Investigator ---
        ir = self.client.generate_json(
            INVESTIGATOR_SYSTEM,
            f"Investigate this input:\n\n{user_prompt}",
            INVESTIGATOR_SCHEMA,
            temperature=0.2,
        )
        route = ir["route"].strip().upper()
        # Deterministic Neuro-Symbolic Guard: if an artifact was analyzed and all 3 tension fields are 'none', never misroute to THEORY!
        is_none = lambda v: str(v or "none").strip().lower() in {"none", "n/a", "", "null"}
        if (
            route == "THEORY"
            and re.search(r"\b(critique|dissect|analyze)\b.*['\"]", user_prompt, re.I | re.S)
            and is_none(ir.get("pivotal_detail"))
            and is_none(ir.get("semantic_shift"))
            and is_none(ir.get("immanent_contradiction"))
        ):
            route = "ABSTAIN"

        # Early-exit Gate on ABSTAIN (1 call total, zero Žižek forced!)
        if route == "ABSTAIN":
            ab_txt = ir.get("abstain_response", "").strip()
            if not ab_txt.startswith("Verdict: ABSTAIN"):
                basis = "; ".join(ir.get("literal_facts", [])[:2]) or "Routine communication."
                ab_txt = (
                    f"Verdict: ABSTAIN\n"
                    f"Source basis: {basis}\n"
                    f"Limit/Pivot: No internal contradiction or semantic sleight-of-hand exists in the source text.\n\n"
                    f"{ab_txt or 'There is not enough material here for a substantive dialectical critique; imposing psychoanalytic concepts onto routine communication would manufacture fake profundity.'}"
                )
            return EngineResult(
                mode="full_split_brain",
                verdict="ABSTAIN",
                response=ab_txt,
                llm_calls=1,
                latency_ms=(time.perf_counter() - t0) * 1000,
                ir=ir,
            )

        # --- STAGE 1.5: Deterministic Anti-Confusion Concept KB + Book RAG (~5ms) ---
        search_blob = " ".join(
            [
                user_prompt,
                ir.get("semantic_shift", ""),
                ir.get("immanent_contradiction", ""),
                " ".join(ir.get("candidate_angles", [])),
            ]
        )
        cards = retrieve_concept_cards(search_blob, top_k=2)
        passages = retrieve_book_passages(search_blob, top_k=2)
        kb_block = format_knowledge_pack(cards, passages)

        # --- CALL 2: Specialist Dialectical Writer (Locked to IR + Concept Cards) ---
        writer_input = (
            f"ORIGINAL USER INPUT:\n{user_prompt}\n\n"
            f"=== VERIFIED ANALYTIC IR (LOCK YOUR FACTS & ROUTE TO THIS!) ===\n"
            f"Required Verdict: {route}\n"
            f"Literal Facts (DO NOT invent empirical facts outside these!): {ir['literal_facts']}\n"
            f"Pivotal Detail to Exploit: {ir['pivotal_detail']}\n"
            f"Semantic Shift / Equivocation Detected: {ir['semantic_shift']}\n"
            f"Immanent Contradiction: {ir['immanent_contradiction']}\n"
            f"Missing Evidence / Boundary: {ir['missing_evidence']}\n"
            f"Plain Conventional Reading (your critique must explain more than this!): {ir['plain_reading']}\n"
            f"Winning Analytical Angle: {ir['candidate_angles'][0] if ir.get('candidate_angles') else 'Direct grounded analysis'}\n\n"
            f"{kb_block}\n\n"
            f"Write the final response now starting strictly with:\n"
            f"Verdict: {route}\nSource basis: ...\nLimit/Pivot: ...\n\n<prose>"
        )
        draft_res = self.client.generate_json(
            CANONICAL_SYSTEM_PROMPT,
            writer_input,
            WRITER_SCHEMA,
            temperature=0.55,
        )
        draft_txt = draft_res["critique"].strip()
        if not draft_txt.upper().startswith(f"VERDICT: {route}"):
            draft_txt = re.sub(r"^Verdict:\s*\w+", f"Verdict: {route}", draft_txt)

        # --- CALL 3: Narrow Falsification Auditor ---
        anti_patterns = "\n".join(
            f"- {c['name']}: {c['invalid_antipattern']}" for c in cards
        ) or "(None)"
        audit_input = (
            f"ORIGINAL INPUT:\n{user_prompt}\n\n"
            f"REQUIRED ROUTE: {route}\n"
            f"LITERAL_FACTS: {ir['literal_facts']}\n"
            f"PIVOTAL_DETAIL: {ir['pivotal_detail']}\n"
            f"SEMANTIC_SHIFT: {ir['semantic_shift']}\n"
            f"IMMANENT_CONTRADICTION: {ir['immanent_contradiction']}\n"
            f"PLAIN_CONVENTIONAL_READING: {ir['plain_reading']}\n"
            f"DISQUALIFYING ANTI-PATTERNS:\n{anti_patterns}\n\n"
            f"DRAFT CRITIQUE TO AUDIT:\n{draft_txt}"
        )
        audit = self.client.generate_json(
            AUDITOR_SYSTEM,
            audit_input,
            AUDITOR_SCHEMA,
            temperature=0.1,
        )

        final_txt = draft_txt
        if not audit.get("passed", True) and audit.get("revised_critique", "").strip():
            cand = audit["revised_critique"].strip()
            if parse_verdict(cand) != "MISSING":
                final_txt = cand

        return EngineResult(
            mode="full_split_brain",
            verdict=parse_verdict(final_txt),
            response=final_txt,
            llm_calls=3,
            latency_ms=(time.perf_counter() - t0) * 1000,
            ir=ir,
            retrieved_concepts=[c["id"] for c in cards],
            retrieved_books=[p["book"] for p in passages],
            audit=audit,
        )
