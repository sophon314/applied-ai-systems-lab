"""Clean and select high-signal self-contained passages from the 3 indexed Žižek books."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

DB_PATH = Path("/Users/jun/code/agy/dialectic_lab/data/theory_index.sqlite")

# Common PDF ligature artifacts and running headers from the 3 books
LIGATURE_FIXES = [
    ("ﬁ ", "fi"),
    ("ﬁ", "fi"),
    ("ﬂ ", "fl"),
    ("ﬂ", "fl"),
    ("ﬀ", "ff"),
    ("ﬃ", "ffi"),
    ("ﬄ", "ffl"),
    ("\u00ad", ""),  # soft hyphen
]

HEADER_LINE_RE = re.compile(
    r"^(Sex and the Failed Absolute|Tarrying with the Negative|The Sublime Object of Ideology|"
    r"Chapter\s+\d+|Theorem\s+[IVX]+|Corollary\s+\d+|Notes|Index|Bibliography|\d{1,3})\s*$",
    re.I,
)

# Heuristics to reject Index, Bibliography, Endnotes, TOC, or pure math/citation fragments
REJECT_TEXT_RE = re.compile(
    r"(see also\s+[a-z]|isbn\s*\d|pp\.\s*\d+|ibid\.|op\.\s*cit\.|"
    r"\b(university press|verso|bloomsbury|routledge|penguin)\b.*\b(19|20)\d{2}\b|"
    r"^\s*\d+\s+[A-Z][a-z]+,\s+[A-Z])",
    re.I | re.M,
)


def short_book_name(raw_book: str) -> str:
    low = raw_book.lower()
    if "sublime object" in low:
        return "The Sublime Object of Ideology"
    if "tarrying" in low:
        return "Tarrying with the Negative"
    if "failed absolute" in low:
        return "Sex and the Failed Absolute"
    return raw_book[:45]


def clean_passage_text(raw: str) -> str:
    text = raw
    for bad, good in LIGATURE_FIXES:
        text = text.replace(bad, good)
    # Remove running headers and bare page numbers on their own lines
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or HEADER_LINE_RE.match(s):
            continue
        lines.append(s)
    joined = " ".join(lines)
    # Fix hyphenated line-wrap breaks ("ideo- logical" -> "ideological")
    joined = re.sub(r"([a-z])-\s+([a-z])", r"\1\2", joined)
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined


def is_clean_prose(text: str) -> bool:
    """Filter out back-of-book index pages, endnotes, bibliographies, and sentence fragments."""
    if len(text) < 550 or len(text) > 2300:
        return False
    if REJECT_TEXT_RE.search(text):
        return False
    # Reject high digit density (index pages / page number lists)
    digits = sum(c.isdigit() for c in text)
    if digits / max(len(text), 1) > 0.04:
        return False
    # Reject high newline/punctuation fragmentation or too few sentence endings
    sentences = re.findall(r"[.?!](?:\s|$|\"|'|”)", text)
    if len(sentences) < 3:
        return False
    # Reject footnote clusters like "12. See..." or "[14]"
    if len(re.findall(r"\b\d{2,3}[-–]\d{1,3}\b", text)) >= 3:
        return False
    # Must contain actual philosophical / analytical prose words
    words = text.split()
    if len(words) < 90 or len(words) > 390:
        return False
    return True


def select_backtranslation_passages(limit_per_book: int = 75) -> list[dict]:
    """Select balanced, diverse, concept-rich prose passages across all 3 Žižek books."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    rows = cur.execute(
        """
        SELECT passage_id, book, section, concepts, text
        FROM passages
        WHERE concepts != ''
        ORDER BY passage_id
        """
    ).fetchall()
    conn.close()

    by_book: dict[str, list[dict]] = {}
    for r in rows:
        cleaned = clean_passage_text(r["text"])
        if not is_clean_prose(cleaned):
            continue
        bname = short_book_name(r["book"])
        concepts = [c.strip() for c in r["concepts"].split(",") if c.strip()]
        # Score passage richness: prefer passages with 2+ concepts, concrete markers, and clean sentence starts
        score = len(concepts) * 2
        if cleaned[0].isupper() and cleaned[-1] in ".?!\"'”":
            score += 3
        if any(
            k in cleaned.lower()
            for k in (
                "film", "hitchcock", "blade runner", "joke", "cinema", "quantum",
                "ideology", "cynic", "commodity", "fantasy", "laughter", "enjoyment",
                "desire", "drive", "capitalism", "democracy", "nationalism", "hegel",
                "lacan", "kant", "marx", "freud", "neural", "brain", "virtual",
            )
        ):
            score += 3
        by_book.setdefault(bname, []).append(
            {
                "passage_id": r["passage_id"],
                "book": bname,
                "concepts": concepts,
                "score": score,
                "text": cleaned,
            }
        )

    selected: list[dict] = []
    for bname, items in sorted(by_book.items()):
        # Sort by richness score desc, then spread evenly across concepts so we don't cluster one topic
        items.sort(key=lambda x: (-x["score"], x["passage_id"]))
        concept_counts: dict[str, int] = {}
        picked: list[dict] = []
        for it in items:
            primary = it["concepts"][0] if it["concepts"] else "general"
            if concept_counts.get(primary, 0) >= 14:
                continue
            picked.append(it)
            concept_counts[primary] = concept_counts.get(primary, 0) + 1
            if len(picked) >= limit_per_book:
                break
        selected.extend(picked)

    return selected


def retrieve_grounding_passages(query_terms: str, k: int = 2) -> list[dict]:
    """Retrieve k clean primary passages from theory_index.sqlite via FTS5 for Track B grounding."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    tokens = [re.sub(r"[^a-zA-Z0-9]", "", w) for w in query_terms.split()]
    tokens = [t for t in tokens if len(t) >= 3][:8]
    fts_q = " OR ".join(tokens) if tokens else "ideology OR fantasy"

    try:
        rows = cur.execute(
            """
            SELECT p.passage_id, p.book, p.concepts, p.text
            FROM passages_fts f
            JOIN passages p ON f.passage_id = p.passage_id
            WHERE passages_fts MATCH ?
            ORDER BY bm25(passages_fts)
            LIMIT 25
            """,
            (fts_q,),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    conn.close()

    results = []
    for r in rows:
        cleaned = clean_passage_text(r["text"])
        if is_clean_prose(cleaned):
            results.append(
                {
                    "passage_id": r["passage_id"],
                    "book": short_book_name(r["book"]),
                    "concepts": r["concepts"],
                    "text": cleaned[:950],
                }
            )
            if len(results) >= k:
                break
    return results


if __name__ == "__main__":
    picked = select_backtranslation_passages(limit_per_book=70)
    from collections import Counter

    print(f"Selected {len(picked)} clean passages for Track A:")
    print(Counter(p["book"] for p in picked))
    for p in picked[:3]:
        print(f"\n[{p['book']}] ({', '.join(p['concepts'])}) score={p['score']}")
        print(p["text"][:320], "...")
