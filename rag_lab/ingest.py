"""Document loading (Markdown, TXT, PDF via PyMuPDF) and structure-aware chunking.

Architecture note:
Naive fixed-size character splitting destroys headings and tables, causing chunks to
lose their parent context (e.g., "12 months' notice" without knowing it belongs to
"Article 25(2) Eviction Upon Expiry"). This chunker splits along Markdown sections
first, preserves the heading breadcrumb on every chunk, and only applies sliding-window
sub-chunking when a section exceeds `chunk_size_chars`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Chunk:
    chunk_id: str
    source: str
    doc_type: str
    section: str
    chunk_index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def infer_doc_type(filename: str) -> str:
    name = filename.lower()
    if "rera" in name or "law" in name or "rule" in name:
        return "regulation"
    if "tenancy" in name or "lease" in name or "addendum" in name or "contract" in name:
        return "contract"
    if "sla" in name or "maintenance" in name or "sop" in name or "checklist" in name:
        return "internal_sop"
    return "general"


def load_text_from_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot read PDF {path.name}: PyMuPDF (fitz) is not installed."
            ) from exc
        doc = fitz.open(path)
        pages = []
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(f"## Page {idx}\n{text}")
        return "\n\n".join(pages)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _split_markdown_sections(text: str, default_title: str) -> list[tuple[str, str]]:
    """Split markdown into (heading_breadcrumb, section_body) tuples."""
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    h1 = default_title
    h2 = ""
    h3 = ""
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if not body:
            return
        crumb = " > ".join(part for part in (h1, h2, h3) if part)
        sections.append((crumb, body))

    for line in lines:
        m = re.match(r"^(#{1,3})\s+(.+?)\s*$", line)
        if m:
            flush()
            buf.clear()
            level = len(m.group(1))
            heading = m.group(2).strip()
            if level == 1:
                h1, h2, h3 = heading, "", ""
            elif level == 2:
                h2, h3 = heading, ""
            else:
                h3 = heading
        else:
            buf.append(line)

    flush()
    return sections


def _window_split(body: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Paragraph-friendly sliding window splitter when a single section is long."""
    if len(body) <= max_chars:
        return [body]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    windows: list[str] = []
    current = ""

    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + 2 + len(para) <= max_chars:
            current = f"{current}\n\n{para}"
        else:
            windows.append(current)
            tail = current[-overlap_chars:] if overlap_chars > 0 else ""
            # Avoid cutting mid-word on overlap
            if tail and " " in tail:
                tail = tail[tail.find(" ") + 1 :]
            current = f"{tail}\n\n{para}".strip() if tail else para

        # Handle single oversized paragraph safely
        while len(current) > max_chars:
            cut = current.rfind(" ", 0, max_chars)
            if cut <= max_chars // 2:
                cut = max_chars
            windows.append(current[:cut].strip())
            start = max(0, cut - overlap_chars)
            current = current[start:].strip()

    if current:
        windows.append(current)
    return windows


def chunk_document(
    path: Path,
    chunk_size_chars: int = 800,
    chunk_overlap_chars: int = 120,
) -> list[Chunk]:
    """Load one file and produce contextualized, heading-prefixed chunks."""
    raw_text = load_text_from_file(path)
    doc_type = infer_doc_type(path.name)
    sections = _split_markdown_sections(raw_text, default_title=path.stem)

    chunks: list[Chunk] = []
    idx = 0
    for breadcrumb, body in sections:
        for part in _window_split(body, chunk_size_chars, chunk_overlap_chars):
            # Contextual header prepended to chunk text — dramatically boosts retrieval!
            contextual_text = f"[Document: {path.name} | Section: {breadcrumb}]\n{part}"
            digest = hashlib.sha1(f"{path.name}:{idx}:{part[:64]}".encode("utf-8")).hexdigest()[:8]
            chunk_id = f"{path.stem}_{idx:02d}_{digest}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    source=path.name,
                    doc_type=doc_type,
                    section=breadcrumb,
                    chunk_index=idx,
                    text=contextual_text,
                    metadata={
                        "source": path.name,
                        "doc_type": doc_type,
                        "section": breadcrumb,
                        "char_len": len(contextual_text),
                    },
                )
            )
            idx += 1
    return chunks


def load_and_chunk_corpus(
    corpus_dir: Path,
    chunk_size_chars: int = 800,
    chunk_overlap_chars: int = 120,
) -> list[Chunk]:
    supported = {".md", ".txt", ".pdf"}
    files = sorted(p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in supported)
    all_chunks: list[Chunk] = []
    for path in files:
        all_chunks.extend(chunk_document(path, chunk_size_chars, chunk_overlap_chars))
    return all_chunks
