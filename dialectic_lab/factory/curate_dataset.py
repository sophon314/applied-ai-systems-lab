"""Track C: Production Curation Pipeline — Hard Linter, Stem Diversity Cap, Local FastEmbed Dedup, and Batched LLM-as-a-Judge."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import sys
import threading
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/Users/jun/code/agy")

from dialectic_lab.corpus import DPO_EXAMPLES, EVAL_PROMPTS, SFT_EXAMPLES
from dialectic_lab.factory.gemini_client import GeminiBatchClient
from dialectic_lab.validator import SYSTEM_PROMPT

DATA_DIR = Path("/Users/jun/code/agy/dialectic_lab/data")
RAW_DIR = DATA_DIR / "factory_raw"
TRACK_A_FILE = RAW_DIR / "track_a_backtranslated.jsonl"
TRACK_B_FILE = RAW_DIR / "track_b_modern_transfer.jsonl"
TRACK_D_FILE = RAW_DIR / "track_d_subtle_negatives.jsonl"
JUDGE_CACHE = RAW_DIR / "judge_scores.jsonl"

HARD_BANNED: list[tuple[str, re.Pattern[str]]] = [
    ("chatgpt_opener", re.compile(r"^(certainly|sure|of course|great question|here is|let's explore|to understand)\b", re.I)),
    ("textbook_framing", re.compile(r"\b(from a (marxist|lacanian|hegelian|dialectical|philosophical|žižekian|zizekian) perspective|through the lens of)\b", re.I)),
    ("generic_conclusion", re.compile(r"\b(in conclusion|ultimately, this reminds us|invites us to reflect|at the end of the day)\b", re.I)),
    ("ai_cliche", re.compile(r"\b(delves? into|rich tapestry|poignant reminder|serves as a poignant|testament to|underscores the|thereby|in essence|obfuscates)\b", re.I)),
    ("zizek_parody", re.compile(r"(\*sniffs?\*|\*tugs? shirt\*|\*wipes? nose\*|and so on and so on)", re.I)),
    ("off_register_fisher", re.compile(r"\b(mark fisher|capitalist realism|hauntology)\b", re.I)),
    ("dup_word_glitch", re.compile(r"\b([a-z]{2,})\s+\1\b", re.I)),
    ("meta_book_artifact", re.compile(r"\b(as we saw in chapter|in the previous chapter|in this excerpt|see also p\.)\b", re.I)),
]

IS_NOT_OPENER_RE = re.compile(r"^[^.!?\n]{2,75}\b(is|are) not\b", re.I)
NOTICE_THE_RE = re.compile(r"\bnotice the\b", re.I)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            out.append(json.loads(ln))
    return out


def hard_lint(prompt: str, response: str) -> list[str]:
    errs = []
    p = prompt.strip()
    r = response.strip()
    if len(p) < 12:
        errs.append("prompt_too_short")
    wc = len(r.split())
    if wc < 70:
        errs.append(f"too_short:{wc}")
    if wc > 390:
        errs.append(f"too_long:{wc}")
    for name, pat in HARD_BANNED:
        if pat.search(r):
            errs.append(f"banned:{name}")
    # Ensure clean ending punctuation (not clipped mid-sentence)
    if r and r[-1] not in ".?!\"'”*)":
        errs.append("clipped_ending")
    return errs


def dedup_candidates(items: list[dict], threshold: float = 0.85) -> tuple[list[dict], int]:
    """Semantic cosine deduplication using local fastembed ONNX (or bag-of-words TF-IDF fallback)."""
    texts = [f"{it['prompt']}\n{it['response']}" for it in items]
    vecs = None
    try:
        import numpy as np
        from fastembed import TextEmbedding

        print("  [Dedup] Loading local fastembed ONNX embeddings...", flush=True)
        embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
        raw = list(embedder.embed(texts))
        mat = np.asarray(raw, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
        vecs = mat / norms
    except Exception as exc:
        print(f"  [Dedup] fastembed unavailable ({exc}); using TF-IDF cosine fallback.", flush=True)

    kept: list[dict] = []
    kept_indices: list[int] = []
    dropped = 0

    if vecs is not None:
        import numpy as np

        for idx, it in enumerate(items):
            if kept_indices:
                sims = vecs[kept_indices] @ vecs[idx]
                if float(np.max(sims)) > threshold:
                    dropped += 1
                    continue
            kept.append(it)
            kept_indices.append(idx)
        return kept, dropped

    # Pure-Python TF-IDF cosine fallback
    tok_docs = [Counter(re.findall(r"[a-z]{3,}", t.lower())) for t in texts]
    df = Counter(w for d in tok_docs for w in d)
    n_docs = max(1, len(tok_docs))
    sparse_vecs: list[dict[str, float]] = []
    for d in tok_docs:
        v = {w: c * math.log((n_docs + 1) / (df[w] + 1)) for w, c in d.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) + 1e-9
        sparse_vecs.append({w: x / norm for w, x in v.items()})

    for idx, it in enumerate(items):
        v = sparse_vecs[idx]
        is_dup = False
        for kidx in kept_indices:
            kv = sparse_vecs[kidx]
            sim = sum(v[w] * kv[w] for w in v if w in kv)
            if sim > threshold:
                is_dup = True
                break
        if is_dup:
            dropped += 1
            continue
        kept.append(it)
        kept_indices.append(idx)
    return kept, dropped


JUDGE_SYSTEM = """You are a ruthless post-training quality judge curating SFT essays for a serious Slavoj Žižek (Hegel + Lacan + Marx) cultural critic model.

Score EACH essay strictly on 4 axes (integers 1 to 5):
- `theory_precision` (1-5): Uses actual Hegelian/Lacanian/Žižekian mechanisms accurately (not vague buzzword soup).
- `voice_authenticity` (1-5): Reads like sharp, incisive Žižekian prose—NOT bland college-sociology, ChatGPT slop, or cartoon parody.
- `specificity` (1-5): Anchored in concrete scenes, details, paradoxes, or historical/cultural specifics.
- `non_circularity` (1-5): Every paragraph advances the dialectical argument; penalize heavily if it repeats the same sentence or thought in circles.

Be strict! Average mediocre essays should score 3, strong essays 4, genuinely brilliant essays 5."""

JUDGE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "scores": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "theory_precision": {"type": "INTEGER"},
                    "voice_authenticity": {"type": "INTEGER"},
                    "specificity": {"type": "INTEGER"},
                    "non_circularity": {"type": "INTEGER"},
                },
                "required": [
                    "id",
                    "theory_precision",
                    "voice_authenticity",
                    "specificity",
                    "non_circularity",
                ],
            },
        }
    },
    "required": ["scores"],
}


def run_judge(items: list[dict], batch_size: int = 8, workers: int = 4) -> dict[str, dict]:
    cached = {r["id"]: r for r in read_jsonl(JUDGE_CACHE)}
    todo = [it for it in items if it["id"] not in cached]
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    print(f"  [Judge] Total candidates={len(items)} | Cached={len(cached)} | To score={len(todo)} ({len(batches)} batches, {workers} workers)", flush=True)

    if batches:
        client = GeminiBatchClient(min_interval_per_model=2.0)
        lock = threading.Lock()

        def _work(idx_batch):
            b_idx, batch = idx_batch
            blocks = [
                f"ID: {it['id']}\nPROMPT: {it['prompt']}\nESSAY:\n{it['response']}" for it in batch
            ]
            res = client.generate_json(
                JUDGE_SYSTEM,
                "Score these candidate essays strictly on all 4 axes:\n\n" + "\n\n---\n\n".join(blocks),
                JUDGE_SCHEMA,
                temperature=0.1,
            )
            new_rows = []
            for sc in res.get("scores", []):
                avg = (
                    sc["theory_precision"]
                    + sc["voice_authenticity"]
                    + sc["specificity"]
                    + sc["non_circularity"]
                ) / 4.0
                rec = {**sc, "avg": round(avg, 2)}
                new_rows.append(rec)
            with lock:
                JUDGE_CACHE.parent.mkdir(parents=True, exist_ok=True)
                with JUDGE_CACHE.open("a", encoding="utf-8") as f:
                    for r in new_rows:
                        cached[r["id"]] = r
                        f.write(json.dumps(r) + "\n")
            print(f"    [Judge] Batch {b_idx}/{len(batches)} scored ({len(new_rows)} items) | calls={client.total_calls}", flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_work, (idx + 1, b)) for idx, b in enumerate(batches)]
            for f in concurrent.futures.as_completed(futs):
                f.result()
    return cached


def apply_stem_caps(items: list[dict], max_is_not_ratio: float = 0.08, max_notice_ratio: float = 0.08) -> list[dict]:
    """Enforce syntactic opening diversity so no single template dominates the LoRA."""
    target_n = len(items)
    max_is_not = max(8, int(target_n * max_is_not_ratio))
    max_notice = max(8, int(target_n * max_notice_ratio))

    # Items are already sorted by quality score descending; keep highest-scoring instances up to cap
    kept = []
    n_is_not = 0
    n_notice = 0
    for it in items:
        r = it["response"]
        has_is_not = bool(IS_NOT_OPENER_RE.search(r))
        has_notice = bool(NOTICE_THE_RE.search(r))
        if has_is_not and n_is_not >= max_is_not:
            continue
        if has_notice and n_notice >= max_notice:
            continue
        kept.append(it)
        if has_is_not:
            n_is_not += 1
        if has_notice:
            n_notice += 1
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-judge-score", type=float, default=4.0)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--max-sft", type=int, default=460)
    ap.add_argument("--on-policy-dpo-count", type=int, default=175)
    args = ap.parse_args()

    # 1. Gather all candidate pools: Seed (40) + Track A + Track B
    candidates: list[dict] = []
    for idx, ex in enumerate(SFT_EXAMPLES):
        candidates.append(
            {
                "id": f"seed_{idx+1:03d}",
                "track": "seed_handcrafted",
                "domain": "seed",
                "prompt": ex["prompt"],
                "response": ex["response"],
                "priority": 1,
            }
        )
    for r in read_jsonl(TRACK_A_FILE):
        if r.get("keep", True):
            candidates.append({**r, "priority": 2})
    for r in read_jsonl(TRACK_B_FILE):
        candidates.append({**r, "priority": 2})

    print(f"[Gate 0] Total raw candidates loaded: {len(candidates)} "
          f"(seed={sum(1 for c in candidates if c['track']=='seed_handcrafted')}, "
          f"track_a={sum(1 for c in candidates if c['track']=='track_a_backtranslation')}, "
          f"track_b={sum(1 for c in candidates if c['track']=='track_b_modern_transfer')})")

    # 2. Gate 1: Hard Linter
    lint_passed = []
    lint_reasons = Counter()
    for c in candidates:
        errs = hard_lint(c["prompt"], c["response"])
        if errs:
            for e in errs:
                lint_reasons[e.split(":")[0]] += 1
        else:
            lint_passed.append(c)
    print(f"[Gate 1] Hard Lint passed: {len(lint_passed)}/{len(candidates)} | Rejected reasons: {dict(lint_reasons)}")

    # 3. Gate 2: Semantic Deduplication
    deduped, n_dups = dedup_candidates(lint_passed, threshold=0.85)
    print(f"[Gate 2] Semantic Dedup kept: {len(deduped)} (dropped {n_dups} near-duplicates > 0.85 cosine)")

    # 4. Gate 3: LLM-as-a-Judge Scoring
    if args.skip_judge:
        scored = [{**it, "judge_avg": 4.5} for it in deduped]
    else:
        # Hand-crafted seeds get automatic 4.8 baseline; judge all generated Track A & Track B
        to_judge = [it for it in deduped if it["track"] != "seed_handcrafted"]
        scores = run_judge(to_judge, batch_size=8)
        scored = []
        for it in deduped:
            if it["track"] == "seed_handcrafted":
                scored.append({**it, "judge_avg": 4.8})
            else:
                sc = scores.get(it["id"])
                if sc and sc["avg"] >= args.min_judge_score:
                    scored.append({**it, "judge_avg": sc["avg"], "judge_detail": sc})
        print(f"[Gate 3] Judge (>= {args.min_judge_score}/5.0) passed: {len(scored)}/{len(deduped)}")

    # Sort best first (balance Track A & Track B by judge score)
    scored.sort(key=lambda x: (-x["judge_avg"], x["id"]))

    # 5. Gate 4: Syntactic Stem Diversity Cap
    final_sft = apply_stem_caps(scored, max_is_not_ratio=0.08, max_notice_ratio=0.08)[: args.max_sft]
    n_is_not = sum(1 for x in final_sft if IS_NOT_OPENER_RE.search(x["response"]))
    n_notice = sum(1 for x in final_sft if NOTICE_THE_RE.search(x["response"]))
    wc_list = [len(x["response"].split()) for x in final_sft]

    print(
        f"[Gate 4] Final SFT Gold Corpus: {len(final_sft)} essays\n"
        f"  By track   : {dict(Counter(x['track'] for x in final_sft))}\n"
        f"  'X is not' : {n_is_not} ({100*n_is_not/max(1,len(final_sft)):.1f}%)\n"
        f"  'Notice'   : {n_notice} ({100*n_notice/max(1,len(final_sft)):.1f}%)\n"
        f"  Word count : min={min(wc_list)} | avg={sum(wc_list)//len(wc_list)} | max={max(wc_list)}"
    )

    # Write final sft_train.jsonl
    sft_out = DATA_DIR / "sft_train.jsonl"
    with sft_out.open("w", encoding="utf-8") as f:
        for it in final_sft:
            rec = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "content": it["response"]},
                ],
                "meta": {
                    "id": it["id"],
                    "track": it["track"],
                    "judge_avg": it.get("judge_avg", 0.0),
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 6. Build Scaled DPO Dataset (Curated Subtle/Parody Negatives + On-Policy Slots for Colab L4)
    by_prompt = {it["prompt"]: it for it in final_sft}
    dpo_records: list[dict] = []
    used_prompts: set[str] = set()

    # 6a. Add hand-crafted seed DPO pairs (especially cartoon parody & slop rejects)
    for ex in DPO_EXAMPLES:
        if ex["prompt"] in by_prompt:
            dpo_records.append(
                {
                    "id": f"dpo_seed_{len(dpo_records)+1:03d}",
                    "mode": "curated_parody_or_slop",
                    "on_policy": False,
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": ex["prompt"]},
                    ],
                    "chosen": [{"role": "assistant", "content": ex["chosen"]}],
                    "rejected": [{"role": "assistant", "content": ex["rejected"]}],
                }
            )
            used_prompts.add(ex["prompt"])

    # 6b. Add Track D subtle-failure negatives (buzzword_salad, template_repetitive, cartoon_parody)
    for td in read_jsonl(TRACK_D_FILE):
        p = td["prompt"]
        if p in by_prompt and p not in used_prompts and len(td.get("rejected", "").split()) >= 60:
            dpo_records.append(
                {
                    "id": td["id"],
                    "mode": td.get("failure_mode", "subtle_negative"),
                    "on_policy": False,
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": p},
                    ],
                    "chosen": [{"role": "assistant", "content": by_prompt[p]["response"]}],
                    "rejected": [{"role": "assistant", "content": td["rejected"]}],
                }
            )
            used_prompts.add(p)

    # 6c. Add On-Policy DPO slots (Colab L4 will generate LIVE Stock Qwen2.5 + weak SFT negatives!)
    on_policy_added = 0
    for it in final_sft:
        if it["prompt"] in used_prompts:
            continue
        dpo_records.append(
            {
                "id": f"dpo_onpolicy_{on_policy_added+1:03d}",
                "mode": "live_on_policy_colab",
                "on_policy": True,
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": it["prompt"]},
                ],
                "chosen": [{"role": "assistant", "content": it["response"]}],
                "rejected": [{"role": "assistant", "content": ""}],  # Filled live on Colab L4!
            }
        )
        used_prompts.add(it["prompt"])
        on_policy_added += 1
        if on_policy_added >= args.on_policy_dpo_count:
            break

    dpo_out = DATA_DIR / "dpo_train.jsonl"
    with dpo_out.open("w", encoding="utf-8") as f:
        for rec in dpo_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    eval_out = DATA_DIR / "eval_prompts.json"
    eval_out.write_text(json.dumps(EVAL_PROMPTS, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[Export] Wrote {len(final_sft)} SFT rows -> {sft_out}\n"
        f"[Export] Wrote {len(dpo_records)} DPO rows -> {dpo_out} "
        f"({dict(Counter(r['mode'] for r in dpo_records))})"
    )


if __name__ == "__main__":
    main()
