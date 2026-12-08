"""Part A Step 1 (collection): extract text from domain PDFs page-by-page with PyMuPDF.

Extraction keeps line geometry and font information so the cleaning stage can
detect headers/footers by position and headings by font size. PDFs are opened
read-only and are never modified.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf


def count_words(text: str) -> int:
    """Count whitespace-separated tokens that contain at least one alphanumeric character."""
    return sum(1 for token in text.split() if any(ch.isalnum() for ch in token))


@dataclass(frozen=True)
class ExtractedLine:
    """One physical text line with the layout data needed for cleaning."""

    text: str
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in PDF points
    size: float  # font size of the dominant span
    bold: bool
    block: int  # PyMuPDF block number the line belongs to


@dataclass
class ExtractedPage:
    """Raw extraction result for one PDF page."""

    page_number: int  # 1-based index in the PDF file
    width: float
    height: float
    lines: list[ExtractedLine]
    image_count: int = 0

    @property
    def word_count(self) -> int:
        return sum(count_words(line.text) for line in self.lines)


@dataclass
class ExtractedDocument:
    """Raw extraction result for one PDF, with source metadata."""

    doc_id: str
    source_file: str
    sha256: str  # hash of the PDF bytes, to prove the original is unchanged
    title: str
    author: str
    creation_date: str
    page_count: int
    pages: list[ExtractedPage]

    @property
    def word_count(self) -> int:
        return sum(page.word_count for page in self.pages)

    @property
    def empty_pages(self) -> list[int]:
        """Page numbers with no extractable text (likely scanned images)."""
        return [p.page_number for p in self.pages if not p.lines]


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_doc_id(pdf_path: Path) -> str:
    """Build a filesystem-safe lowercase document id from the PDF file name."""
    return re.sub(r"[^a-z0-9]+", "_", Path(pdf_path).stem.lower()).strip("_")


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or "bold" in span["font"].lower()


def _make_line(spans: list[dict], bbox: tuple[float, float, float, float], block: int) -> ExtractedLine | None:
    """Build one ExtractedLine from spans; the dominant span (most characters) sets the font size."""
    text = "".join(span["text"] for span in spans).strip()
    visible = [s for s in spans if s["text"].strip()]
    if not text or not visible:
        return None
    dominant = max(visible, key=lambda s: len(s["text"]))
    return ExtractedLine(
        text=text,
        bbox=bbox,
        size=round(dominant["size"], 1),
        bold=all(_is_bold(s) for s in visible),
        block=block,
    )


def _split_run_in_heading(line: dict, block: int) -> list[ExtractedLine]:
    """Split a line whose leading run is much larger than the rest (a run-in heading)."""
    spans = line["spans"]  # whitespace-only spans are kept: they carry real inter-word spaces
    x0, y0, x1, y1 = line["bbox"]
    visible = [i for i, s in enumerate(spans) if s["text"].strip()]
    if not visible:
        return []
    lead_size = spans[visible[0]]["size"]
    cut = next((i for i in visible if abs(spans[i]["size"] - lead_size) > 0.5), None)
    if cut is not None:
        rest = [s for s in spans[cut:] if s["text"].strip()]
        rest_size = max(rest, key=lambda s: len(s["text"]))["size"]
        if lead_size >= 1.2 * rest_size:
            lead_x1 = max(s["bbox"][2] for s in spans[:cut] if s["text"].strip())
            pieces = [
                _make_line(spans[:cut], (x0, y0, lead_x1, y1), block),
                _make_line(spans[cut:], (spans[cut]["bbox"][0], y0, x1, y1), block),
            ]
            return [p for p in pieces if p is not None]
    piece = _make_line(spans, (x0, y0, x1, y1), block)
    return [piece] if piece else []


def extract_pdf(pdf_path: Path) -> ExtractedDocument:
    """Extract one PDF page-by-page, keeping page numbers and layout metadata."""
    pdf_path = Path(pdf_path)
    sha = sha256_file(pdf_path)
    pages: list[ExtractedPage] = []
    with pymupdf.open(pdf_path) as doc:
        meta = doc.metadata or {}
        for page_number, page in enumerate(doc, start=1):
            lines: list[ExtractedLine] = []
            images = 0
            # Native (content-stream) order keeps multi-column articles in reading order.
            for block in page.get_text("dict", sort=False)["blocks"]:
                if block["type"] != 0:  # 0 = text block; others are images
                    images += 1
                    continue
                for line in block["lines"]:
                    lines.extend(_split_run_in_heading(line, block["number"]))
            pages.append(
                ExtractedPage(
                    page_number=page_number,
                    width=page.rect.width,
                    height=page.rect.height,
                    lines=lines,
                    image_count=images,
                )
            )
        page_count = doc.page_count
    return ExtractedDocument(
        doc_id=make_doc_id(pdf_path),
        source_file=pdf_path.name,
        sha256=sha,
        title=(meta.get("title") or "").strip(),
        author=(meta.get("author") or "").strip(),
        creation_date=(meta.get("creationDate") or "").strip(),
        page_count=page_count,
        pages=pages,
    )


def extract_corpus_pdfs(raw_dir: Path) -> list[ExtractedDocument]:
    """Extract every PDF in `raw_dir` (sorted by file name); one PDF yields one document."""
    pdf_paths = sorted(Path(raw_dir).glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {raw_dir}")
    return [extract_pdf(path) for path in pdf_paths]


def source_manifest(documents: list[ExtractedDocument]) -> list[dict]:
    """Per-document extraction summary (no text) for tables and the saved manifest."""
    return [
        {
            "doc_id": d.doc_id,
            "source_file": d.source_file,
            "sha256": d.sha256,
            "title": d.title,
            "author": d.author,
            "creation_date": d.creation_date,
            "pages": d.page_count,
            "pages_without_text": d.empty_pages,
            "image_blocks": sum(p.image_count for p in d.pages),
            "extracted_words": d.word_count,
        }
        for d in documents
    ]


def save_source_manifest(documents: list[ExtractedDocument], path: Path) -> None:
    """Write the source manifest as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(source_manifest(documents), indent=2, ensure_ascii=False), encoding="utf-8")
