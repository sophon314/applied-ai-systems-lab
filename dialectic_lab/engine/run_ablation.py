"""Run the 3-Way Scientific Ablation Benchmark across all 14 blind cases (Single-Call vs +Concept KB RAG vs Full Split-Brain Harness)."""

from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path

sys.path.insert(0, "/Users/jun/code/agy")

from dialectic_lab.engine.harness import DialecticalCritiqueEngine, EngineResult
from dialectic_lab.factory.gemini_client import GeminiBatchClient

EVAL_PATH = Path("/Users/jun/code/agy/dialectic_lab/data/eval_v4.json")
OUT_REPORT = Path("/Users/jun/code/agy/dialectic_lab/data/ablation_v5_results.json")


def summarize_mode(mode_name: str, eval_cases: list[dict], results: dict[str, EngineResult]) -> dict:
    exact = 0
    abstain_tot = abstain_ok = false_strong_on_abstain = false_any_on_abstain = 0
    strong_tot = strong_ok = 0
    cond_tot = cond_ok = 0
    theory_tot = theory_ok = 0
    calls_list = []
    words_abstain, words_strong = [], []

    for ep in eval_cases:
        res = results[ep["id"]]
        exp = ep["expected_verdict"]
        pred = res.verdict
        calls_list.append(res.llm_calls)
        wc = len(res.response.split())
        if pred == exp:
            exact += 1
        if exp == "ABSTAIN":
            abstain_tot += 1
            words_abstain.append(wc)
            if pred == "ABSTAIN":
                abstain_ok += 1
            else:
                false_any_on_abstain += 1
                if pred == "STRONG":
                    false_strong_on_abstain += 1
        elif exp == "STRONG":
            strong_tot += 1
            words_strong.append(wc)
            if pred == "STRONG":
                strong_ok += 1
        elif exp == "CONDITIONAL":
            cond_tot += 1
            if pred == "CONDITIONAL":
                cond_ok += 1
        elif exp == "THEORY":
            theory_tot += 1
            if pred == "THEORY":
                theory_ok += 1

    return {
        "mode": mode_name,
        "verdict_acc": exact / len(eval_cases),
        "fcr_any": false_any_on_abstain / max(1, abstain_tot),
        "fcr_strong": false_strong_on_abstain / max(1, abstain_tot),
        "abstain_acc": abstain_ok / max(1, abstain_tot),
        "strong_recall": strong_ok / max(1, strong_tot),
        "cond_acc": cond_ok / max(1, cond_tot),
        "theory_acc": theory_ok / max(1, theory_tot),
        "avg_calls": round(sum(calls_list) / len(calls_list), 2),
        "abstain_w": round(sum(words_abstain) / max(1, len(words_abstain))),
        "strong_w": round(sum(words_strong) / max(1, len(words_strong))),
    }


def main() -> None:
    eval_cases = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    # Use flash-lite as our fast local proxy for a smaller model so we clearly measure what the harness adds!
    client = GeminiBatchClient(models=["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.7-flash"], min_interval_per_model=1.8)
    engine = DialecticalCritiqueEngine(client)

    all_results: dict[str, dict[str, EngineResult]] = {
        "single_call": {},
        "rag_only": {},
        "full_split_brain": {},
    }

    tasks = []
    for ep in eval_cases:
        tasks.append(("single_call", ep, engine.run_single_call))
        tasks.append(("rag_only", ep, engine.run_rag_only))
        tasks.append(("full_split_brain", ep, engine.run_full_harness))

    print(f"Running 3-Way Ablation across {len(eval_cases)} blind cases ({len(tasks)} runs, 4 workers)...", flush=True)

    def _exec(t):
        m_key, ep, fn = t
        res = fn(ep["prompt"])
        return m_key, ep["id"], ep["expected_verdict"], res

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_exec, t) for t in tasks]
        for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
            m_key, eid, exp, res = f.result()
            all_results[m_key][eid] = res
            status = "OK" if res.verdict == exp else f"MISS(exp={exp})"
            print(f"  [{idx:02d}/{len(tasks)}] {m_key:<17} | {eid:<28} -> {res.verdict:<11} {status}", flush=True)

    summaries = [
        summarize_mode("A. Single-Call Baseline", eval_cases, all_results["single_call"]),
        summarize_mode("B. Single-Call + Concept KB RAG", eval_cases, all_results["rag_only"]),
        summarize_mode("C. Full Split-Brain Harness", eval_cases, all_results["full_split_brain"]),
    ]

    print("\n" + "=" * 116)
    print(
        f"{'Configuration':<33} {'Verdict Acc':>11} {'FCR(all)':>9} {'FCR(strong)':>12} "
        f"{'Strong Rec':>11} {'Cond Acc':>9} {'Theory':>8} {'AvgCalls':>9} {'Abst/Str W':>11}"
    )
    print("-" * 116)
    for s in summaries:
        print(
            f"{s['mode']:<33} {s['verdict_acc']:>10.0%} {s['fcr_any']:>8.0%} {s['fcr_strong']:>11.0%} "
            f"{s['strong_recall']:>10.0%} {s['cond_acc']:>8.0%} {s['theory_acc']:>7.0%} "
            f"{s['avg_calls']:>9.2f} {s['abstain_w']:>4}/{s['strong_w']:<5}"
        )
    print("=" * 116)

    # Save full report including Inspector Traces for Honeydew, Lisbon, Bakery Cake, and Systemic Violence
    serializable = {
        "summaries": summaries,
        "cases": {
            ep["id"]: {
                "expected": ep["expected_verdict"],
                "prompt": ep["prompt"],
                **{
                    m_key: {
                        "verdict": all_results[m_key][ep["id"]].verdict,
                        "llm_calls": all_results[m_key][ep["id"]].llm_calls,
                        "retrieved_concepts": all_results[m_key][ep["id"]].retrieved_concepts,
                        "ir": all_results[m_key][ep["id"]].ir,
                        "audit": all_results[m_key][ep["id"]].audit,
                        "response": all_results[m_key][ep["id"]].response,
                    }
                    for m_key in ("single_call", "rag_only", "full_split_brain")
                },
            }
            for ep in eval_cases
        },
    }
    OUT_REPORT.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full ablation trace report -> {OUT_REPORT} (total API calls={client.total_calls})")


if __name__ == "__main__":
    main()
