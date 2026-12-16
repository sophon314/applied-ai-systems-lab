"""Resumable, concurrent batched generator for Track A (Book Backtranslation), Track B (Modern Transfer), and Track D (Subtle/Parody Negatives)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, "/Users/jun/code/agy")

from dialectic_lab.factory.cleaner import retrieve_grounding_passages, select_backtranslation_passages
from dialectic_lab.factory.gemini_client import GeminiBatchClient
from dialectic_lab.factory.topics import get_track_b_topics

RAW_DIR = Path("/Users/jun/code/agy/dialectic_lab/data/factory_raw")
TRACK_A_FILE = RAW_DIR / "track_a_backtranslated.jsonl"
TRACK_B_FILE = RAW_DIR / "track_b_modern_transfer.jsonl"
TRACK_D_FILE = RAW_DIR / "track_d_subtle_negatives.jsonl"

_FILE_LOCK = threading.Lock()


def load_done_ids(path: Path, key: str = "id") -> set[str]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                done.add(json.loads(line)[key])
            except Exception:
                pass
    return done


def append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with _FILE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# TRACK A: Instruction Backtranslation from the 3 Real Žižek Books
# ---------------------------------------------------------------------------
TRACK_A_SYSTEM = """You are a post-training data curator creating Instruction-Backtranslation SFT examples from Slavoj Žižek's primary texts (*The Sublime Object of Ideology*, *Tarrying with the Negative*, *Sex and the Failed Absolute*).

For each raw excerpt:
1. Reverse-engineer a natural, engaging, concrete user prompt that this passage directly answers (vary prompt styles: direct analytical questions, 'Explain...', 'Why does...', 'Unpack...', 'How do Hegel and Lacan...'). Never mention 'this passage' or 'in the excerpt above'.
2. Clean the excerpt into a polished, self-contained 130-280 word answer that **preserves Žižek's authentic voice, syntax, paradoxes, examples, and philosophical precision directly from the excerpt**:
   - Fix any clipped opening/closing sentence fragment so it reads as a complete standalone response.
   - Remove book meta-artifacts ('as we saw in Chapter 2', 'Theorem I:', 'Corollary 4:', footnote numbers).
   - NEVER inject ChatGPT openers ('Certainly!', 'Great question!'), textbook framing ('From a Lacanian perspective...'), generic conclusions ('In conclusion...'), Mark Fisher terms, or cartoon '*sniffs*' parody.
   - NEVER flatten Žižek's original voice into formulaic 'X is not Y—it is Z' or 'Notice the exact twist' templates! Preserve his authentic rhetorical rhythm (jokes, sudden pivots, rhetorical questions, concrete film/historical examples).
   - If an excerpt is genuinely too fragmented or purely meta-bibliographical to make a great standalone answer, set `keep: false`."""

TRACK_A_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "keep": {"type": "BOOLEAN"},
                    "prompt": {"type": "STRING"},
                    "response": {"type": "STRING"},
                    "mechanism": {"type": "STRING"},
                },
                "required": ["id", "keep", "prompt", "response", "mechanism"],
            },
        }
    },
    "required": ["items"],
}


def run_track_a(client: GeminiBatchClient, limit_per_book: int = 65, batch_size: int = 6, workers: int = 4) -> None:
    passages = select_backtranslation_passages(limit_per_book=limit_per_book)
    done = load_done_ids(TRACK_A_FILE)
    todo = [p for p in passages if f"ta_{p['passage_id']}" not in done]
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    print(f"[Track A] Total selected={len(passages)} | Done={len(done)} | Remaining={len(todo)} ({len(batches)} batches, {workers} workers)", flush=True)
    if not batches:
        return

    def _work(idx_batch):
        b_idx, batch = idx_batch
        blocks = [
            f"ID: ta_{p['passage_id']}\nBOOK: {p['book']}\nCONCEPTS: {', '.join(p['concepts'])}\nRAW EXCERPT:\n{p['text']}"
            for p in batch
        ]
        user_msg = (
            "Process the following Slavoj Žižek book excerpts into standalone Instruction-Backtranslation "
            "SFT pairs. Return exact matching IDs.\n\n" + "\n\n---\n\n".join(blocks)
        )
        res = client.generate_json(TRACK_A_SYSTEM, user_msg, TRACK_A_SCHEMA, temperature=0.5)
        by_id = {f"ta_{p['passage_id']}": p for p in batch}
        out_rows = []
        for item in res.get("items", []):
            src = by_id.get(item["id"])
            if not src:
                continue
            out_rows.append(
                {
                    "id": item["id"],
                    "track": "track_a_backtranslation",
                    "book": src["book"],
                    "concepts": src["concepts"],
                    "keep": bool(item.get("keep", True)),
                    "mechanism": item.get("mechanism", ""),
                    "prompt": item.get("prompt", "").strip(),
                    "response": item.get("response", "").strip(),
                }
            )
        append_jsonl(TRACK_A_FILE, out_rows)
        kept = sum(1 for r in out_rows if r["keep"])
        print(f"  [Track A] Batch {b_idx}/{len(batches)} saved ({kept}/{len(out_rows)} kept) | calls={client.total_calls}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, (idx + 1, b)) for idx, b in enumerate(batches)]
        for f in concurrent.futures.as_completed(futs):
            f.result()


# ---------------------------------------------------------------------------
# TRACK B: Grounded Modern Transfer (6 Domains x 6 Rotating Rhetorical Archetypes)
# ---------------------------------------------------------------------------
TRACK_B_SYSTEM = """You are writing master-level ideological and psychoanalytic critiques strictly in the serious analytical tradition of Slavoj Žižek (*The Sublime Object of Ideology*, *Tarrying with the Negative*, *Sex and the Failed Absolute*) — reading Hegel through Lacan and Marx.

STRICT ANTI-SLOP & ANTI-TEMPLATE RULES:
1. Follow each item's assigned RHETORICAL ARCHETYPE strictly so every essay has a genuinely distinct opening, rhythm, and length.
2. Anchor your analysis in the provided PRIMARY BOOK GROUNDING passages (use the real conceptual machinery—cynical reason, quilting point, objet a, gaze, Big Other, interpassivity, theft of enjoyment, desire vs. drive, parallax gap, ontological incompleteness, beautiful soul, forced choice—without turning it into meaningless jargon soup).
3. HARD BANS (automatic rejection):
   - NEVER open with 'X is not Y—it is Z' or 'X is not merely Y' (vary your openings!).
   - NEVER use the phrase 'Notice the exact...', 'Notice the precise...', 'Notice the Hegelian twist', or 'Notice the Lacanian twist'.
   - NEVER use ChatGPT openers ('Certainly!', 'Great question!', 'Let's explore'), textbook framing ('From a Lacanian perspective...', 'Through the lens of...'), generic conclusions ('In conclusion...', 'Ultimately, this reminds us...'), or AI clichés ('delves into', 'tapestry', 'testament to', 'underscores the', 'thereby', 'in essence', 'perpetuating').
   - NEVER use Mark Fisher / 'capitalist realism' / 'hauntology'.
   - NEVER use cartoon parody ('*sniffs*', '*tugs shirt*', 'and so on and so on', 'my friend').
4. Be razor-specific about the actual modern artifact (name concrete scenes, UI elements, rituals, or paradoxes). Zero circular repetition of the same sentence three times."""

TRACK_B_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "response": {"type": "STRING"},
                    "mechanism": {"type": "STRING"},
                },
                "required": ["id", "response", "mechanism"],
            },
        }
    },
    "required": ["items"],
}


def run_track_b(client: GeminiBatchClient, max_topics: int = 240, batch_size: int = 4, workers: int = 4) -> None:
    topics = get_track_b_topics()[:max_topics]
    done = load_done_ids(TRACK_B_FILE)
    todo = [t for t in topics if t["id"] not in done]
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    print(f"[Track B] Total topics={len(topics)} | Done={len(done)} | Remaining={len(todo)} ({len(batches)} batches, {workers} workers)", flush=True)
    if not batches:
        return

    # Pre-fetch grounding passages on main thread (SQLite connection safety)
    grounding_map = {t["id"]: retrieve_grounding_passages(t["grounding_terms"], k=2) for t in todo}

    def _work(idx_batch):
        b_idx, batch = idx_batch
        blocks = []
        for t in batch:
            passages = grounding_map[t["id"]]
            grounding_str = "\n".join(
                f"  - [{p['book']} | {p['concepts']}]: {p['text'][:420]}" for p in passages
            )
            blocks.append(
                f"ID: {t['id']}\n"
                f"DOMAIN: {t['domain']}\n"
                f"ASSIGNED ARCHETYPE: {t['archetype_name']}\n"
                f"ARCHETYPE RULE: {t['archetype_instruction']}\n"
                f"USER PROMPT: {t['prompt']}\n"
                f"PRIMARY BOOK GROUNDING:\n{grounding_str}"
            )
        user_msg = (
            "Write razor-sharp, template-free Pure-Žižek critiques for each item below, strictly "
            "obeying each item's assigned archetype and grounding. Return exact matching IDs.\n\n"
            + "\n\n===\n\n".join(blocks)
        )
        res = client.generate_json(TRACK_B_SYSTEM, user_msg, TRACK_B_SCHEMA, temperature=0.85)
        by_id = {t["id"]: t for t in batch}
        out_rows = []
        for item in res.get("items", []):
            src = by_id.get(item["id"])
            if not src:
                continue
            out_rows.append(
                {
                    "id": item["id"],
                    "track": "track_b_modern_transfer",
                    "domain": src["domain"],
                    "archetype_id": src["archetype_id"],
                    "mechanism": item.get("mechanism", ""),
                    "prompt": src["prompt"],
                    "response": item.get("response", "").strip(),
                }
            )
        append_jsonl(TRACK_B_FILE, out_rows)
        print(f"  [Track B] Batch {b_idx}/{len(batches)} saved ({len(out_rows)} items) | calls={client.total_calls}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, (idx + 1, b)) for idx, b in enumerate(batches)]
        for f in concurrent.futures.as_completed(futs):
            f.result()


# ---------------------------------------------------------------------------
# TRACK D: Subtle-Failure Negatives (Buzzword-Salad / Circular / Cartoon Parody)
# ---------------------------------------------------------------------------
TRACK_D_SYSTEM = """You are generating realistic NEGATIVE (`rejected`) training completions for Direct Preference Optimization (DPO) of a Slavoj Žižek cultural critic model.

Each item specifies a FAILURE_MODE:
- `buzzword_salad`: Sounds superficially academic and name-drops 'Big Other', 'objet a', 'Hegelian deadlock', 'Symbolic order', and 'structural inversion' repeatedly, but is vague, circular, repetitive, and fails to make any genuinely concrete or insightful dialectical point.
- `template_repetitive`: Uses clunky formulaic crutches ('X is not Y—it is Z', 'Notice the exact Lacanian twist', 'This is pure structural inversion') and repeats the exact same point in slightly different words across both paragraphs.
- `cartoon_parody`: Cringey internet-meme Žižek caricature with '*sniffs*', '*tugs shirt*', 'My God!', 'pure ideology, and so on and so on!'.

Write realistic 110-180 word failures matching the exact requested FAILURE_MODE so DPO learns to actively suppress these bad habits."""

TRACK_D_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "rejected": {"type": "STRING"},
                },
                "required": ["id", "rejected"],
            },
        }
    },
    "required": ["items"],
}


def run_track_d(client: GeminiBatchClient, count: int = 80, batch_size: int = 5, workers: int = 4) -> None:
    source_rows = []
    if TRACK_B_FILE.exists():
        for ln in TRACK_B_FILE.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                source_rows.append(json.loads(ln))
    if not source_rows:
        source_rows = get_track_b_topics()

    modes = (["buzzword_salad"] * 40) + (["template_repetitive"] * 20) + (["cartoon_parody"] * 20)
    step = max(1, len(source_rows) // min(count, len(source_rows)))
    picked = source_rows[::step][:count]
    targets = [
        {
            "id": f"td_{row['id']}",
            "source_id": row["id"],
            "prompt": row["prompt"],
            "failure_mode": modes[idx % len(modes)],
        }
        for idx, row in enumerate(picked)
    ]

    done = load_done_ids(TRACK_D_FILE)
    todo = [t for t in targets if t["id"] not in done]
    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    print(f"[Track D] Total negative targets={len(targets)} | Done={len(done)} | Remaining={len(todo)} ({len(batches)} batches, {workers} workers)", flush=True)
    if not batches:
        return

    def _work(idx_batch):
        b_idx, batch = idx_batch
        blocks = [f"ID: {t['id']}\nFAILURE_MODE: {t['failure_mode']}\nPROMPT: {t['prompt']}" for t in batch]
        user_msg = "Generate the requested `rejected` failure completions:\n\n" + "\n\n---\n\n".join(blocks)
        res = client.generate_json(TRACK_D_SYSTEM, user_msg, TRACK_D_SCHEMA, temperature=0.8)
        by_id = {t["id"]: t for t in batch}
        out_rows = []
        for item in res.get("items", []):
            src = by_id.get(item["id"])
            if not src:
                continue
            out_rows.append(
                {
                    "id": item["id"],
                    "source_id": src["source_id"],
                    "failure_mode": src["failure_mode"],
                    "prompt": src["prompt"],
                    "rejected": item.get("rejected", "").strip(),
                }
            )
        append_jsonl(TRACK_D_FILE, out_rows)
        print(f"  [Track D] Batch {b_idx}/{len(batches)} saved ({len(out_rows)} items) | calls={client.total_calls}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, (idx + 1, b)) for idx, b in enumerate(batches)]
        for f in concurrent.futures.as_completed(futs):
            f.result()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["a", "b", "d", "all"], default="all")
    ap.add_argument("--limit-a-per-book", type=int, default=65)
    ap.add_argument("--limit-b", type=int, default=240)
    ap.add_argument("--limit-d", type=int, default=80)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    client = GeminiBatchClient(min_interval_per_model=2.0)
    if args.track in ("a", "all"):
        run_track_a(client, limit_per_book=args.limit_a_per_book, workers=args.workers)
    if args.track in ("b", "all"):
        run_track_b(client, max_topics=args.limit_b, workers=args.workers)
    if args.track in ("d", "all"):
        run_track_d(client, count=args.limit_d, workers=args.workers)
    print(f"Done! Total Gemini API calls used: {client.total_calls}")


if __name__ == "__main__":
    main()
