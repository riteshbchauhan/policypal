"""Corpus ingestion, table-preserving extraction, and metadata-rich chunking.

Parses PDF, DOCX, and Markdown policy documents from ``corpus/``, converts
tables into clean Markdown without duplicating cell text, tracks citation
metadata (``doc_id``, ``title``, ``section``, ``page``, ``version``, ``date``),
and resolves version/supersession relationships across policy families.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable

import docx
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
import pdfplumber

DEFAULT_CORPUS_DIR = Path("corpus")
DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.json")
MAX_CHUNK_CHARS = 1200
MERGE_MAX_CHARS = 780

_FOOTER_RE = re.compile(
    r"^Brightline Systems Pvt\. Ltd\.\s*\|\s*[A-Z]{2,4}-\d+\s*\|\s*Internal Page \d+\s*$"
)
_NUMBERED_HEADING_RE = re.compile(r"^(\d+\.\s+[A-Za-z].+)$")
_META_LINE_RE = re.compile(r"Document ID:\s*([A-Z]{2,4}-\d+)", re.IGNORECASE)
_VERSION_RE = re.compile(r"Version\s+([0-9]+(?:\.[0-9]+)*)", re.IGNORECASE)
_EFFECTIVE_RE = re.compile(r"(?:Effective|Last updated):\s*([^|\n]+)", re.IGNORECASE)
_OWNER_RE = re.compile(r"Owner:\s*([^|\n]+)", re.IGNORECASE)
_SUPERSEDES_RE = re.compile(
    r"supersedes\s+.+?\b(?:document\s+)?([A-Z]{2,4}-\d+)\b", re.IGNORECASE
)


@dataclass
class DocumentMetadata:
    """Document-level metadata parsed from the filename and header block."""

    doc_id: str
    title: str
    version: str | None
    date: str | None
    effective_date_iso: str | None
    owner: str | None
    source_file: str
    file_type: str
    is_summary: bool = False
    supersedes: list[str] = field(default_factory=list)
    is_superseded: bool = False
    superseded_by: str | None = None


@dataclass
class SectionBlock:
    """A logical section (or partial section on a PDF page) before chunking."""

    section: str
    page: int | None
    text: str


@dataclass
class PolicyChunk:
    """A retrieval-ready chunk carrying full citation and version metadata."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    page: int | None
    version: str | None
    date: str | None
    effective_date_iso: str | None
    owner: str | None
    source_file: str
    file_type: str
    is_summary: bool
    is_superseded: bool
    superseded_by: str | None
    has_table: bool
    text: str
    context_text: str


def _clean_cell(value: str | None) -> str:
    """Collapse internal newlines/whitespace inside a table cell."""
    if not value:
        return ""
    return " ".join(value.replace("\r", " ").replace("\n", " ").split()).replace("|", "\\|")


def rows_to_markdown_table(rows: list[list[str | None]]) -> str:
    """Convert a 2D list of table cells into a clean GitHub-flavored Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned = [_clean_cell(cell) for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if not cleaned_rows:
        return ""

    width = max(len(r) for r in cleaned_rows)
    normalized = [r + [""] * (width - len(r)) for r in cleaned_rows]
    header = normalized[0]
    separator = ["---"] * width
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _normalize_pdf_text(text: str) -> str:
    """Normalize PDF extraction artifacts such as bullet CIDs and page footers."""
    out_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or _FOOTER_RE.match(line):
            continue
        if line.startswith("(cid:127)"):
            line = "- " + line[len("(cid:127)") :].lstrip()
        elif line.startswith("•"):
            line = "- " + line[1:].lstrip()
        out_lines.append(line)
    return "\n".join(out_lines)


def _parse_iso_date(date_str: str | None) -> str | None:
    """Parse dates like '1 January 2026' or 'October 2025' into YYYY-MM-DD."""
    if not date_str:
        return None
    cleaned = " ".join(date_str.strip().split())
    for fmt in ("%d %B %Y", "%d %b %Y", "%B %Y", "%b %Y", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(cleaned, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _version_tuple(version: str | None) -> tuple[int, ...]:
    """Convert a dotted version string like '3.0' into a comparable integer tuple."""
    if not version:
        return ()
    parts: list[int] = []
    for part in version.split("."):
        try:
            parts.append(int(part))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def _is_numbered_heading(line: str) -> bool:
    """Identify numbered section headings like '5. Hotels' while ignoring prose."""
    stripped = line.strip()
    if len(stripped) > 90 or stripped.endswith("."):
        return False
    return bool(_NUMBERED_HEADING_RE.match(stripped))


def _extract_metadata(
    path: Path,
    header_lines: list[str],
    full_text: str,
    explicit_title: str | None = None,
) -> DocumentMetadata:
    """Extract document metadata from filename, header block, and body cues."""
    doc_id_match = _META_LINE_RE.search("\n".join(header_lines[:6]))
    fallback_id = path.stem.split("_")[0]
    doc_id = doc_id_match.group(1).upper() if doc_id_match else fallback_id.upper()

    title = explicit_title or ""
    if not title:
        for line in header_lines:
            cleaned = line.lstrip("#").strip()
            if cleaned and "Document ID:" not in cleaned:
                title = cleaned
                break
    if not title:
        title = path.stem.replace("_", " ")

    meta_blob = " ".join(header_lines[:6])
    version_match = _VERSION_RE.search(meta_blob)
    version = version_match.group(1) if version_match else None

    date_match = _EFFECTIVE_RE.search(meta_blob)
    date_str = date_match.group(1).strip() if date_match else None
    iso_date = _parse_iso_date(date_str)

    owner_match = _OWNER_RE.search(meta_blob)
    owner = owner_match.group(1).strip() if owner_match else None

    is_summary = (
        doc_id == "GEN-01"
        or "summary only" in full_text.lower()
        or "if anything here differs from a policy document" in full_text.lower()
    )
    supersedes = [m.upper() for m in _SUPERSEDES_RE.findall(full_text)]

    return DocumentMetadata(
        doc_id=doc_id,
        title=title,
        version=version,
        date=date_str,
        effective_date_iso=iso_date,
        owner=owner,
        source_file=path.name,
        file_type=path.suffix.lstrip(".").lower(),
        is_summary=is_summary,
        supersedes=list(dict.fromkeys(supersedes)),
    )


def _merge_wrapped_lines(lines: list[str]) -> str:
    """Reflow hard-wrapped PDF prose lines while preserving bullets and Markdown tables."""
    merged: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("|") or stripped.startswith("- "):
            merged.append(stripped)
        elif merged and not merged[-1].startswith("|"):
            # Join wrapped continuation lines from PDF extraction into the active paragraph/bullet.
            merged[-1] = merged[-1] + " " + stripped
        else:
            merged.append(stripped)
    return "\n".join(merged)


def _extract_pdf_page_blocks(page: pdfplumber.page.Page) -> list[str]:
    """Extract a PDF page into ordered text/table blocks without duplicating table text."""
    tables = sorted(page.find_tables(), key=lambda t: t.bbox[1])
    if not tables:
        cleaned = _normalize_pdf_text(page.extract_text() or "")
        return [cleaned] if cleaned else []

    blocks: list[str] = []
    cursor_y = 0.0
    for tbl in tables:
        top = max(cursor_y, float(tbl.bbox[1]))
        bottom = min(float(page.height), float(tbl.bbox[3]))

        # Extract text strictly above this table using within_bbox so table borders/cells are excluded.
        if top - cursor_y > 2.0:
            above_region = page.within_bbox((0, cursor_y, page.width, top), relative=False)
            above_text = _normalize_pdf_text(above_region.extract_text() or "")
            if above_text:
                blocks.append(above_text)

        md_table = rows_to_markdown_table(tbl.extract() or [])
        if md_table:
            blocks.append(md_table)

        cursor_y = bottom

    if float(page.height) - cursor_y > 2.0:
        below_region = page.within_bbox((0, cursor_y, page.width, page.height), relative=False)
        below_text = _normalize_pdf_text(below_region.extract_text() or "")
        if below_text:
            blocks.append(below_text)

    return blocks


def _parse_pdf(path: Path) -> tuple[DocumentMetadata, list[SectionBlock]]:
    """Parse a PDF policy into metadata and page-tracked section blocks."""
    page_items: list[tuple[int, list[str]]] = []
    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            blocks = _extract_pdf_page_blocks(page)
            page_items.append((page_num, blocks))

    all_lines_p1 = page_items[0][1][0].splitlines() if page_items and page_items[0][1] else []
    full_text = "\n".join(block for _, blocks in page_items for block in blocks)
    meta = _extract_metadata(path, all_lines_p1, full_text)

    sections: list[SectionBlock] = []
    current_section = "Overview"
    skipped_header = False

    for page_num, blocks in page_items:
        buffer_lines: list[str] = []

        def flush_buffer() -> None:
            nonlocal buffer_lines
            if buffer_lines:
                body = _merge_wrapped_lines(buffer_lines)
                if body:
                    sections.append(SectionBlock(section=current_section, page=page_num, text=body))
                buffer_lines = []

        for block in blocks:
            for line in block.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue

                if page_num == 1 and not skipped_header:
                    if stripped == meta.title:
                        continue
                    if "Document ID:" in stripped:
                        continue
                    # Handle wrapped metadata continuation line (e.g. 'full-time employees in India').
                    if not _is_numbered_heading(stripped) and len(sections) == 0 and not buffer_lines:
                        if stripped[0].islower() and "applies to:" in " ".join(all_lines_p1[:4]).lower():
                            continue
                    skipped_header = True

                if stripped.startswith("|"):
                    buffer_lines.append(stripped)
                    continue

                if _is_numbered_heading(stripped):
                    flush_buffer()
                    current_section = stripped
                else:
                    buffer_lines.append(stripped)

        flush_buffer()

    return meta, sections


def _iter_docx_items(doc: DocxDocument) -> Iterable[DocxParagraph | DocxTable]:
    """Yield paragraphs and tables from a DOCX body in exact document order."""
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield DocxParagraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield DocxTable(child, doc)


def _parse_docx(path: Path) -> tuple[DocumentMetadata, list[SectionBlock]]:
    """Parse a DOCX policy into metadata and section blocks with inline Markdown tables."""
    doc = docx.Document(path)
    header_lines: list[str] = []
    explicit_title: str | None = None
    body_text_parts: list[str] = []

    raw_items: list[tuple[str, str]] = []
    for item in _iter_docx_items(doc):
        if isinstance(item, DocxParagraph):
            text = " ".join(item.text.split())
            if not text:
                continue
            style_name = item.style.name if item.style else ""
            if style_name == "Title" and explicit_title is None:
                explicit_title = text
                header_lines.append(text)
                continue
            if len(header_lines) < 5:
                header_lines.append(text)
            if "Document ID:" in text:
                continue
            if style_name.startswith("Heading"):
                raw_items.append(("heading", text))
            elif "Bullet" in style_name:
                raw_items.append(("text", f"- {text}"))
            else:
                raw_items.append(("text", text))
            body_text_parts.append(text)
        else:
            rows = [[cell.text for cell in row.cells] for row in item.rows]
            md_table = rows_to_markdown_table(rows)
            if md_table:
                raw_items.append(("table", md_table))
                body_text_parts.append(md_table)

    meta = _extract_metadata(path, header_lines, "\n".join(body_text_parts), explicit_title)

    sections: list[SectionBlock] = []
    current_section = "Overview"
    buffer: list[str] = []

    for kind, content in raw_items:
        if kind == "heading":
            if buffer:
                sections.append(SectionBlock(section=current_section, page=None, text="\n".join(buffer)))
                buffer = []
            current_section = content
        else:
            buffer.append(content)

    if buffer:
        sections.append(SectionBlock(section=current_section, page=None, text="\n".join(buffer)))

    return meta, sections


def _parse_markdown(path: Path) -> tuple[DocumentMetadata, list[SectionBlock]]:
    """Parse a Markdown policy into metadata and section blocks."""
    raw_text = path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    non_empty = [line.strip() for line in lines if line.strip()]
    explicit_title = non_empty[0].lstrip("#").strip() if non_empty and non_empty[0].startswith("# ") else None
    meta = _extract_metadata(path, non_empty[:6], raw_text, explicit_title)

    sections: list[SectionBlock] = []
    current_section = "Overview"
    buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# ") and stripped.lstrip("#").strip() == meta.title:
            continue
        if "Document ID:" in stripped:
            continue
        if stripped.startswith("## "):
            if buffer:
                sections.append(SectionBlock(section=current_section, page=None, text="\n".join(buffer)))
                buffer = []
            current_section = stripped[3:].strip()
        elif stripped.startswith("### "):
            buffer.append(stripped)
        else:
            buffer.append(stripped)

    if buffer:
        sections.append(SectionBlock(section=current_section, page=None, text="\n".join(buffer)))

    return meta, sections


def _split_long_section(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split oversized sections on line boundaries while keeping Markdown tables intact."""
    if len(text) <= max_chars:
        return [text]

    # Group contiguous table lines into atomic units so tables are never split mid-row.
    units: list[str] = []
    table_buf: list[str] = []
    for line in text.splitlines():
        if line.startswith("|"):
            table_buf.append(line)
        else:
            if table_buf:
                units.append("\n".join(table_buf))
                table_buf = []
            units.append(line)
    if table_buf:
        units.append("\n".join(table_buf))

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        add_len = len(unit) + (1 if current else 0)
        if current and current_len + add_len > max_chars:
            chunks.append("\n".join(current))
            current = [unit]
            current_len = len(unit)
        else:
            current.append(unit)
            current_len += add_len

    if current:
        chunks.append("\n".join(current))
    return chunks


def resolve_supersession(docs_meta: list[DocumentMetadata]) -> None:
    """Mark superseded policy versions in-place via explicit references and title/version ordering."""
    by_id = {m.doc_id: m for m in docs_meta}

    # 1. Explicit supersession declarations in policy text (e.g. HR-02 -> HR-01).
    for meta in docs_meta:
        for old_id in meta.supersedes:
            if old_id in by_id and old_id != meta.doc_id:
                by_id[old_id].is_superseded = True
                by_id[old_id].superseded_by = meta.doc_id

    # 2. Implicit same-title policy versions (higher version or newer effective date wins).
    by_title: dict[str, list[DocumentMetadata]] = {}
    for meta in docs_meta:
        if meta.is_summary:
            continue
        norm_title = " ".join(meta.title.lower().split())
        by_title.setdefault(norm_title, []).append(meta)

    for group in by_title.values():
        if len(group) < 2:
            continue
        ordered = sorted(
            group,
            key=lambda m: (_version_tuple(m.version), m.effective_date_iso or ""),
            reverse=True,
        )
        newest = ordered[0]
        for older in ordered[1:]:
            if not older.is_superseded:
                older.is_superseded = True
                older.superseded_by = newest.doc_id


def parse_document(path: Path) -> tuple[DocumentMetadata, list[SectionBlock]]:
    """Dispatch a single corpus file to its format-specific parser."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix == ".docx":
        return _parse_docx(path)
    if suffix == ".md":
        return _parse_markdown(path)
    raise ValueError(f"Unsupported corpus file type: {path}")


def _merge_adjacent_sections(
    sections: list[SectionBlock],
    max_chars: int = MERGE_MAX_CHARS,
) -> list[SectionBlock]:
    """Coalesce adjacent same-page sections up to ``max_chars`` to keep coupled rules together."""
    if not sections:
        return []

    def _render_group(group: list[SectionBlock]) -> SectionBlock:
        if len(group) == 1:
            return group[0]
        combined_section = "; ".join(s.section for s in group)
        combined_text = "\n\n".join(f"### {s.section}\n{s.text}" for s in group)
        return SectionBlock(
            section=combined_section,
            page=group[0].page,
            text=combined_text,
        )

    merged: list[SectionBlock] = []
    current_group: list[SectionBlock] = [sections[0]]

    for sec in sections[1:]:
        candidate_group = [*current_group, sec]
        candidate_block = _render_group(candidate_group)
        same_page = sec.page == current_group[0].page
        if same_page and len(candidate_block.text) <= max_chars:
            current_group = candidate_group
        else:
            merged.append(_render_group(current_group))
            current_group = [sec]

    merged.append(_render_group(current_group))
    return merged


def ingest_corpus(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    output_path: Path | None = DEFAULT_CHUNKS_PATH,
    max_chunk_chars: int = MAX_CHUNK_CHARS,
) -> list[PolicyChunk]:
    """Parse all corpus documents, resolve versions, chunk sections, and save JSON."""
    files = sorted(
        p for p in corpus_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pdf", ".docx", ".md"}
    )
    parsed = [parse_document(path) for path in files]
    docs_meta = [meta for meta, _ in parsed]
    resolve_supersession(docs_meta)

    chunks: list[PolicyChunk] = []
    for meta, sections in parsed:
        merged_sections = _merge_adjacent_sections(sections, max_chars=min(max_chunk_chars, MERGE_MAX_CHARS))
        doc_chunk_idx = 0
        for sec in merged_sections:
            for piece in _split_long_section(sec.text, max_chars=max_chunk_chars):
                doc_chunk_idx += 1
                chunk_id = f"{meta.doc_id}::chunk_{doc_chunk_idx:03d}"
                ver_label = meta.version or "N/A"
                date_label = meta.date or "N/A"
                page_label = f" | Page: {sec.page}" if sec.page is not None else ""
                context_header = (
                    f"[Doc: {meta.doc_id} | Title: {meta.title} | Version: {ver_label} "
                    f"| Date: {date_label}{page_label} | Section: {sec.section}]"
                )
                has_table = any(line.startswith("|") for line in piece.splitlines())
                chunks.append(
                    PolicyChunk(
                        chunk_id=chunk_id,
                        doc_id=meta.doc_id,
                        title=meta.title,
                        section=sec.section,
                        page=sec.page,
                        version=meta.version,
                        date=meta.date,
                        effective_date_iso=meta.effective_date_iso,
                        owner=meta.owner,
                        source_file=meta.source_file,
                        file_type=meta.file_type,
                        is_summary=meta.is_summary,
                        is_superseded=meta.is_superseded,
                        superseded_by=meta.superseded_by,
                        has_table=has_table,
                        text=piece,
                        context_text=f"{context_header}\n{piece}",
                    )
                )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return chunks


def build_index(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    embeddings_path: Path | None = None,
    skip_embed: bool = False,
) -> tuple[list[PolicyChunk], Path | None]:
    """Run full ingestion: parse/chunk corpus and optionally generate embeddings."""
    chunks = ingest_corpus(corpus_dir=corpus_dir, output_path=chunks_path)
    if skip_embed:
        return chunks, None

    from src.embed import DEFAULT_EMBEDDINGS_PATH, embed_chunks

    target_emb_path = embeddings_path or DEFAULT_EMBEDDINGS_PATH
    matrix = embed_chunks(chunks_path=chunks_path, embeddings_path=target_emb_path)
    print(
        f"Embedded {matrix.shape[0]} chunks (dim={matrix.shape[1]}, dtype={matrix.dtype}) "
        f"-> {target_emb_path}"
    )
    return chunks, target_emb_path


def _print_verification_summary(chunks: list[PolicyChunk], chunks_path: Path) -> None:
    """Print verification output for versions, citations, and tables."""
    docs_seen: dict[str, PolicyChunk] = {}
    for chunk in chunks:
        docs_seen.setdefault(chunk.doc_id, chunk)

    print(f"Ingested {len(docs_seen)} documents into {len(chunks)} chunks -> {chunks_path}")
    print("\n--- Document Metadata & Version Status ---")
    for doc_id in sorted(docs_seen):
        c = docs_seen[doc_id]
        status = f"SUPERSEDED by {c.superseded_by}" if c.is_superseded else ("SUMMARY" if c.is_summary else "ACTIVE")
        print(
            f"{doc_id:6s} | {c.file_type:4s} | v={str(c.version or '-'):4s} | "
            f"date={str(c.date or '-'):16s} | {status:20s} | {c.title}"
        )

    print("\n--- Table Chunks Verification ---")
    table_chunks = [c for c in chunks if c.has_table]
    print(f"Found {len(table_chunks)} chunk(s) containing Markdown tables:")
    for c in table_chunks:
        print(f"\n[{c.chunk_id}] doc_id={c.doc_id}, section={c.section!r}, page={c.page}, version={c.version}, date={c.date}")
        print(c.text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PolicyPal corpus and build embeddings.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--skip-embed", action="store_true", help="Parse and chunk only without calling Gemini embeddings.")
    args = parser.parse_args()

    chunks, _ = build_index(
        corpus_dir=args.corpus,
        chunks_path=args.chunks,
        skip_embed=args.skip_embed,
    )
    _print_verification_summary(chunks, args.chunks)


if __name__ == "__main__":
    main()
