"""Primary-Text Book Loader (.pdf, .epub, .md, .txt) for RAG-Seeded SFT Generation.

Supports Hegel, Lacan, and Žižek books dropped into `dialectic_lab/source_texts/`.
Uses PyMuPDF (`fitz`) for PDFs and EbookLib + BeautifulSoup for EPUBs (both preinstalled).

Architecture:
1. Parses each book into clean, searchable passages indexed in `dialectic_lab/data/theory_index.sqlite`.
2. Lets you query specific Hegelian / Lacanian / Žižekian mechanisms (e.g., "beautiful soul",
   "inherent transgression", "point de capiton", "parallax view", "negation of the negation")
   to ground synthetic SFT & DPO training examples in deep primary concepts rather than
   surface-level Wikipedia clichés.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LAB_DIR = Path(__file__).resolve().parent
SOURCE_DIR = LAB_DIR / "source_texts"
THEORY_DB = LAB_DIR / "data" / "theory_index.sqlite"

# High-signal Hegel / Lacan / Zizek conceptual anchors to surface across uploaded books
CONCEPT_ANCHORS: dict[str, list[str]] = {
    "hegel": [
        "beautiful soul", "aufhebung", "sublation", "negation of the negation",
        "concrete universal", "abstract universal", "cunning of reason",
        "master and slave", "lordship and bondage", "inverted world",
        "determinate negation", "unhappy consciousness", "sense-certainty",
        "positing the presuppositions", "owl of minerva",
    ],
    "lacan": [
        "objet petit a", "objet a", "point de capiton", "quilting point",
        "big other", "symbolic order", "imaginary", "the real", "jouissance",
        "che vuoi", "name-of-the-father", "anamorphosis", "traversing the fantasy",
        "drive", "split subject", "master-signifier", "suture", "gaze",
    ],
    "zizek": [
        "fetishistic disavowal", "inherent transgression", "interpassivity",
        "parallax", "cynical reason", "sublime object", "ideological fantasy",
        "superego", "enjoy!", "caffeine-free", "decaffeinated", "subjective violence",
        "objective violence", "systemic violence", "event", "act",
    ],
}


def load_book_text(path: Path) -> list[tuple[str, str]]:
    """Return list of (section_label, clean_text) from PDF, EPUB, MD, or TXT."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return [(path.stem, path.read_text(encoding="utf-8", errors="ignore"))]

    if suffix == ".pdf":
        import fitz  # PyMuPDF

        doc = fitz.open(path)
        sections: list[tuple[str, str]] = []
        for idx, page in enumerate(doc, start=1):
            txt = page.get_text("text").strip()
            if len(txt) > 80:
                sections.append((f"Page {idx}", txt))
        return sections

    if suffix == ".epub":
        import ebooklib
        from bs4 import BeautifulSoup
        from ebooklib import epub

        book = epub.read_epub(str(path))
        sections = []
        ch_idx = 0
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            soup = BeautifulSoup(item.get_content(), "html.parser")
            text = soup.get_text(separator="\n", strip=True)
            if len(text) > 150:
                ch_idx += 1
                title_el = soup.find(["h1", "h2", "h3", "title"])
                label = title_el.get_text(" ", strip=True)[:80] if title_el else f"Section {ch_idx}"
                sections.append((label, text))
        return sections

    raise ValueError(f"Unsupported book format: {suffix}")


def infer_thinker(filename: str) -> str:
    low = filename.lower()
    if "hegel" in low or "phenomenology" in low or "logic" in low:
        return "hegel"
    if "lacan" in low or "ecrits" in low or "seminar" in low or "fink" in low:
        return "lacan"
    if "zizek" in low or "žižek" in low or "sublime" in low or "parallax" in low or "ideology" in low:
        return "zizek"
    return "general"


def chunk_passages(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if len(cleaned) >= 120 else []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        if end < len(cleaned):
            cut = cleaned.rfind(". ", start + max_chars // 2, end)
            if cut != -1:
                end = cut + 1
        part = cleaned[start:end].strip()
        if len(part) >= 120:
            chunks.append(part)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def tag_concepts(text: str) -> list[str]:
    low = text.lower()
    found: list[str] = []
    for _, terms in CONCEPT_ANCHORS.items():
        for term in terms:
            if term in low:
                found.append(term)
    return sorted(set(found))


def ingest_source_books(source_dir: Path = SOURCE_DIR, db_path: Path = THEORY_DB) -> dict[str, object]:
    source_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    supported = {".pdf", ".epub", ".md", ".txt"}
    files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in supported)

    if not files:
        return {"files": 0, "passages": 0, "message": f"Drop .pdf / .epub / .md / .txt books into {source_dir}"}

    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        DROP TABLE IF EXISTS passages;
        CREATE TABLE passages (
            passage_id TEXT PRIMARY KEY,
            book TEXT NOT NULL,
            thinker TEXT NOT NULL,
            section TEXT NOT NULL,
            concepts TEXT NOT NULL,
            text TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
            passage_id UNINDEXED, book, thinker, concepts, text
        );
        DELETE FROM passages_fts;
        """
    )

    total_passages = 0
    concept_hits: dict[str, int] = {}
    book_summary: list[dict[str, object]] = []

    for path in files:
        thinker = infer_thinker(path.name)
        sections = load_book_text(path)
        count = 0
        for sec_label, sec_text in sections:
            for idx, part in enumerate(chunk_passages(sec_text)):
                concepts = tag_concepts(part)
                for c in concepts:
                    concept_hits[c] = concept_hits.get(c, 0) + 1
                pid = hashlib.sha1(f"{path.name}:{sec_label}:{idx}:{part[:48]}".encode()).hexdigest()[:12]
                c_str = ", ".join(concepts)
                conn.execute(
                    "INSERT OR IGNORE INTO passages VALUES (?,?,?,?,?,?)",
                    (pid, path.name, thinker, sec_label, c_str, part),
                )
                conn.execute(
                    "INSERT INTO passages_fts VALUES (?,?,?,?,?)",
                    (pid, path.name, thinker, c_str, part),
                )
                count += 1
                total_passages += 1
        book_summary.append({"book": path.name, "thinker": thinker, "passages": count})

    conn.commit()
    conn.close()

    top_concepts = sorted(concept_hits.items(), key=lambda kv: kv[1], reverse=True)[:20]
    return {
        "files": len(files),
        "books": book_summary,
        "total_passages": total_passages,
        "top_concepts_detected": top_concepts,
        "db_path": str(db_path),
    }


def search_theory(query: str, limit: int = 5, db_path: Path = THEORY_DB) -> list[dict]:
    if not db_path.exists():
        raise RuntimeError(f"Theory index not built yet. Run `python3 dialectic_lab/ingest_books.py` first.")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT p.passage_id, p.book, p.thinker, p.section, p.concepts, p.text
        FROM passages_fts f
        JOIN passages p ON p.passage_id = f.passage_id
        WHERE passages_fts MATCH ?
        ORDER BY bm25(passages_fts)
        LIMIT ?
        """,
        (query, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


if __name__ == "__main__":
    import json

    if len(sys.argv) > 1 and sys.argv[1] == "search":
        q = " ".join(sys.argv[2:])
        for r in search_theory(q):
            print(f"[{r['thinker']}:{r['book']} | {r['section']}] concepts=({r['concepts']})")
            print(r["text"][:360].replace("\n", " "), "...\n")
    else:
        stats = ingest_source_books()
        print(json.dumps(stats, indent=2))
