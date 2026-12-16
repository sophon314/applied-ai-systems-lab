"""Zero-dependency Hybrid Theory Retriever: Anti-Confusion Concept Cards + 3,071 Primary Book Passages (SQLite FTS5)."""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, "/Users/jun/code/agy")

from dialectic_lab.engine.concept_kb import CONCEPT_CARDS
from dialectic_lab.factory.cleaner import clean_passage_text, is_clean_prose, short_book_name

DB_PATH = Path("/Users/jun/code/agy/dialectic_lab/data/theory_index.sqlite")


def retrieve_concept_cards(query_blob: str, top_k: int = 2) -> list[dict]:
    """Score the 22 curated Anti-Confusion Concept Cards against the Analytic IR query blob.

    Returns [] if no card clears a meaningful relevance threshold so jargon is NEVER forced.
    """
    low = query_blob.lower()
    words = set(re.findall(r"[a-z]{4,}", low))
    scored: list[tuple[float, dict]] = []

    for card in CONCEPT_CARDS:
        score = 0.0
        # Exact name match (strongest signal — especially for THEORY questions!)
        name_tokens = [w for w in re.findall(r"[a-z]{4,}", card["name"].lower()) if w not in {"the", "and", "from", "with"}]
        if any(phrase in low for phrase in [card["id"].replace("_", " "), card["name"].lower().split("(")[0].strip()]):
            score += 8.0
        score += 1.5 * sum(1 for nt in name_tokens if nt in words)

        # Trigger pattern matches against the Analytic Tension / Equivocation IR
        for trig in card["valid_triggers"]:
            if trig.lower() in low:
                score += 2.2

        # Definition / twist lexical overlap
        def_tokens = set(re.findall(r"[a-z]{5,}", (card["definition"] + " " + card["zizek_twist"]).lower()))
        score += 0.25 * len(words & def_tokens)

        if score >= 2.2:
            scored.append((score, card))

    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:top_k]]


def retrieve_book_passages(query_blob: str, top_k: int = 2) -> list[dict]:
    """Fetch top_k clean primary passages from the 3 indexed Žižek books via SQLite FTS5 BM25."""
    if not DB_PATH.exists():
        return []
    stop = {
        "critique", "analyze", "dissect", "explain", "hidden", "ideology", "this", "that",
        "with", "from", "what", "when", "where", "which", "while", "about", "into", "their",
        "post", "announcement", "headline", "memo", "company", "startup",
    }
    toks = []
    for w in re.findall(r"[a-zA-Z]{4,}", query_blob.lower()):
        if w not in stop and w not in toks:
            toks.append(w)
    if not toks:
        return []

    fts_q = " OR ".join(toks[:10])
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT p.passage_id, p.book, p.concepts, p.text
            FROM passages_fts f
            JOIN passages p ON f.passage_id = p.passage_id
            WHERE passages_fts MATCH ?
            ORDER BY bm25(passages_fts)
            LIMIT 20
            """,
            (fts_q,),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    finally:
        conn.close()

    out = []
    for r in rows:
        cleaned = clean_passage_text(r["text"])
        if is_clean_prose(cleaned):
            out.append(
                {
                    "passage_id": r["passage_id"],
                    "book": short_book_name(r["book"]),
                    "concepts": r["concepts"],
                    "excerpt": cleaned[:650],
                }
            )
            if len(out) >= top_k:
                break
    return out


def format_knowledge_pack(cards: list[dict], passages: list[dict]) -> str:
    """Format retrieved Concept Cards (with Anti-Confusion warnings!) + primary book excerpts."""
    parts = []
    if cards:
        parts.append("=== RETRIEVED CONCEPT CARDS (USE ONLY IF GENUINELY EXPLANATORY — OBEY ANTI-PATTERNS!) ===")
        for c in cards:
            parts.append(
                f"• [{c['name']}] ({c['source']})\n"
                f"  - Precise meaning: {c['definition']}\n"
                f"  - Žižek's specific twist: {c['zizek_twist']}\n"
                f"  - DO NOT CONFUSE WITH: {c['confused_with']}\n"
                f"  - DISQUALIFYING ANTI-PATTERN: {c['invalid_antipattern']}"
            )
    if passages:
        parts.append("=== PRIMARY BOOK PASSAGES (GROUNDING TEXTURE) ===")
        for p in passages:
            parts.append(f"• [{p['book']} | {p['concepts']}]: {p['excerpt']}")
    return "\n\n".join(parts) if parts else "(No specialized theoretical concept forced — rely strictly on structural analysis.)"
