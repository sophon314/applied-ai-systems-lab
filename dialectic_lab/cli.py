"""Local CLI for the Split-Brain Dialectical Critique Engine (`python3 dialectic_lab/cli.py "..." --trace`)."""

from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, "/Users/jun/code/agy")

from dialectic_lab.engine.harness import DialecticalCritiqueEngine
from dialectic_lab.factory.gemini_client import GeminiBatchClient


def main() -> None:
    ap = argparse.ArgumentParser(description="Split-Brain Dialectical Critique Engine (Analytic IR + Žižek KB + Auditor)")
    ap.add_argument("input", help="Text, post, ad, film, headline, or philosophical question to analyze")
    ap.add_argument("--mode", choices=["full", "rag", "single"], default="full")
    ap.add_argument("--trace", action="store_true", help="Print the full Analytical Inspector Trace (IR, Concept Cards, Audit)")
    args = ap.parse_args()

    client = GeminiBatchClient(min_interval_per_model=1.0)
    engine = DialecticalCritiqueEngine(client)

    if args.mode == "single":
        res = engine.run_single_call(args.input)
    elif args.mode == "rag":
        res = engine.run_rag_only(args.input)
    else:
        res = engine.run_full_harness(args.input)

    if args.trace and res.ir:
        print("=== ANALYTICAL INSPECTOR TRACE ===")
        print(json.dumps({
            "route": res.ir.get("route"),
            "literal_facts": res.ir.get("literal_facts"),
            "pivotal_detail": res.ir.get("pivotal_detail"),
            "semantic_shift": res.ir.get("semantic_shift"),
            "immanent_contradiction": res.ir.get("immanent_contradiction"),
            "candidate_angles": res.ir.get("candidate_angles"),
            "retrieved_concepts": res.retrieved_concepts,
            "retrieved_books": res.retrieved_books,
            "audit": {k: v for k, v in res.audit.items() if k != "revised_critique"} if res.audit else "skipped (early-exit ABSTAIN)",
        }, indent=2, ensure_ascii=False))
        print("=" * 34 + "\n")

    print(res.response)
    print(f"\n[{res.mode} | verdict={res.verdict} | calls={res.llm_calls} | {res.latency_ms:.0f}ms]")


if __name__ == "__main__":
    main()
