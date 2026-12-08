"""Part A Step 1 (cleaning): turn raw PDF extractions into a clean, deduplicated English corpus.

Pipeline (each operation reports statistics before and after it runs):

 1. Noise removal      - running headers/footers, page numbers, decorative text, icon glyphs
 2. Layout reflow      - lines -> headings, paragraphs, bullets; de-hyphenation; fragment removal
 3. Non-content pages  - table of contents, legal/administrative pages, covers, blank pages
 4. Length filter      - documents below a minimum word count
 5. Deduplication      - exact (SHA-256) and near-duplicate (shingle Jaccard) pages/sections/documents
 6. Language filter    - langdetect; English documents only

Every removal is written to an audit log together with the source it came from.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from .data_collection import ExtractedDocument, ExtractedLine, count_words

SOFT_BREAK = "\x01"  # marks an ambiguous end-of-line hyphen until the document vocabulary is known
LINKING_WORDS = frozenset({"to", "of", "in", "on", "by", "for", "and", "or", "as", "at", "per"})

# Glyphs used as list bullets, mapped to a nesting level.
BULLET_LEVELS = {
    "\u2022": 0, "\u25cf": 0, "\u25cb": 0, "\u25a0": 0, "\u25a1": 0, "\u2023": 0, "\u2043": 0,
    "\u2219": 0, "\u00b7": 0, "\u25aa": 0, "\u25ab": 0, "\u25e6": 1,
}
_BULLET_CLASS = "".join(BULLET_LEVELS)
BULLET_START_RE = re.compile(rf"^([{re.escape(_BULLET_CLASS)}])\s*(.*)$")
DASH_BULLET_RE = re.compile(r"^[*\-\u2013\u2014]\s+(.+)$")

PAGE_NUMBER_RE = re.compile(r"^(?:page\s*)?(?:\d{1,4}|[ivxlcdm]{1,7})\.?$", re.IGNORECASE)
URL_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)
LIST_MARKER_RE = re.compile(r"^(?:\d{1,3}[.)]|\([a-z0-9]{1,3}\))$", re.IGNORECASE)
NUMBERED_ITEM_RE = re.compile(r"^(?:\d{1,3}[.)]|\([a-z0-9]{1,3}\))\s+\S")
LONE_TAG_RE = re.compile(r"^(?:\d{1,3}[.)]|\([a-z0-9]{1,3}\)|\[[^\]]{1,40}\])$", re.IGNORECASE)
END_MARK_RE = re.compile(r"(?<=[.!?])\s+[b-z]$")  # magazine end-of-article dingbat after the last sentence
NUMERIC_ONLY_RE = re.compile(r"^(?:\d{1,4}|[ivxlc]{1,6})$", re.IGNORECASE)
LEADER_RE = re.compile(r"(?:\.\s*){4,}\s*[\dIVXLCivxlc]*\s*$")
LETTER_SPACED_RE = re.compile(r"^(?:[A-Za-z] ){4,}[A-Za-z]$")
TOC_TITLE_RE = re.compile(r"^(?:table of contents|contents|list of (?:figures|tables|learning goals))$", re.IGNORECASE)
ROMAN_TOKEN_RE = re.compile(r"(?<![a-z])(?:i{1,3}|iv|v|vi{0,3}|ix|x{1,3})(?![a-z])")


@dataclass(frozen=True)
class CleaningConfig:
    """Tunable thresholds for the cleaning pipeline; defaults are justified in the notebook."""

    # Length filtering
    min_document_words: int = 500  # about one dense page of prose
    min_cover_page_words: int = 40  # page 1 below this is a cover/title page
    min_fragment_words: int = 4  # unpunctuated paragraphs shorter than this are labels/cells

    # Header/footer detection
    margin_band: float = 0.10  # top/bottom fraction of the page treated as a margin zone
    furniture_page_share: float = 0.30  # a margin line on >= 30% of pages is a running header/footer
    furniture_min_pages: int = 2
    decorative_size_ratio: float = 3.0  # lines this many times larger than body text are decoration

    # Structure
    heading_size_ratio: float = 1.12
    max_heading_words: int = 18

    # Deduplication
    min_dedup_words: int = 25  # shorter paragraphs are too generic to deduplicate safely
    shingle_size: int = 5  # word n-gram length used for similarity
    paragraph_similarity_threshold: float = 0.85  # Jaccard on word shingles
    document_similarity_threshold: float = 0.80

    # Language filtering
    language_chunk_words: int = 200
    language_max_chunks: int = 60
    min_english_share: float = 0.80
    language_seed: int = 0  # langdetect is stochastic; a fixed seed makes it reproducible

    include_page_markers: bool = True

    # A page matching any of these (case-insensitive) is legal/administrative boilerplate.
    boilerplate_markers: tuple[str, ...] = (
        r"the curriculum may only be used subject to the following conditions",
        r"this report was prepared for the sei administrative agent",
        r"this material is based upon work funded and supported by the department of defense",
        r"report documentation page",
        r"all royalties of this book are donated",
    )


@dataclass
class Paragraph:
    """One structural unit of cleaned text."""

    text: str
    kind: str  # "heading", "paragraph" or "bullet"
    level: int = 0  # heading level (1-3) or bullet nesting depth
    size: float = 0.0
    orphan_candidate: bool = False  # set when the content below this heading was removed

    @property
    def words(self) -> int:
        return count_words(self.text)


@dataclass
class CleanPage:
    """A page in the cleaning pipeline: lines first, paragraphs after reflow."""

    page_number: int
    height: float
    lines: list[ExtractedLine]
    paragraphs: list[Paragraph] = field(default_factory=list)
    reflowed: bool = False
    drop_reason: str | None = None

    @property
    def words(self) -> int:
        if self.reflowed:
            return sum(p.words for p in self.paragraphs)
        return sum(count_words(line.text) for line in self.lines)


@dataclass
class CleanDocument:
    """A document in the cleaning pipeline."""

    doc_id: str
    source_file: str
    sha256: str
    title: str
    pages_extracted: int
    pages: list[CleanPage]
    body_size: float = 0.0
    language: str = ""
    english_share: float = 0.0

    @property
    def words(self) -> int:
        return sum(page.words for page in self.pages)

    @property
    def display_title(self) -> str:
        """Readable title derived from the file name (PDF metadata titles are unreliable)."""
        return re.sub(r"^\d+_", "", Path(self.source_file).stem).replace("_", " ")


@dataclass
class CleaningResult:
    """Everything produced by the pipeline."""

    documents: list[CleanDocument]
    stats: pd.DataFrame
    summary: dict
    removal_log: list[dict]
    rejected: list[dict]
    noise_patterns: list[dict]
    language_report: list[dict]
    repairs: dict
    dedup_evidence: dict
    length_profile: list[dict]
    config: CleaningConfig


class _Context:
    """Shared mutable state for one pipeline run."""

    def __init__(self, config: CleaningConfig) -> None:
        self.config = config
        self.removal_log: list[dict] = []
        self.rejected: list[dict] = []
        self.noise_patterns: list[dict] = []
        self.language_report: list[dict] = []
        self.repairs: Counter = Counter()
        self.dedup_evidence: dict = {}
        self.length_profile: list[dict] = []

    def log(self, stage: str, doc_id: str, page: int | None, reason: str, text: str, **extra) -> None:
        text = text.replace(SOFT_BREAK, "-")
        entry = {"stage": stage, "doc_id": doc_id, "page": page, "reason": reason,
                 "words": count_words(text), "text": text[:300]}
        entry.update(extra)
        self.removal_log.append(entry)


# --------------------------------------------------------------------------------------
# Text normalisation
# --------------------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    """Repair font-encoding artefacts and normalise unicode without changing wording.

    - U+F720..U+F77E are a symbol font that maps one-to-one onto ASCII (U+F766 -> 'f').
    - Other private-use glyphs are icon fonts (or the Symbol bullet U+F0B7) and carry no text.
    - NFKC expands ligatures (e.g. U+FB01 -> 'fi') and turns non-breaking spaces into spaces.
    """
    out: list[str] = []
    prev_mapped = False
    for ch in text:
        cp = ord(ch)
        mapped = False
        if 0xF720 <= cp <= 0xF77E:
            ch, mapped = chr(cp - 0xF700), True
        elif cp == 0xF0B7:
            ch = "\u2022"
        elif cp == 0xF02D:
            ch = "-"
        elif 0xE000 <= cp <= 0xF8FF:
            continue
        if prev_mapped and not mapped and ch.isalnum():
            out.append(" ")  # the mapped run and the following normal-font text had no space
        out.append(ch)
        prev_mapped = mapped
    cleaned = unicodedata.normalize("NFKC", "".join(out))
    cleaned = cleaned.replace("\u00ad", "").replace("\u2212", "-")
    cleaned = re.sub(r"[\u200b-\u200f\u2028\u2029\ufeff]", "", cleaned)
    return re.sub(r"[ \t]+", " ", cleaned).strip()


def _normalize_for_match(text: str) -> str:
    """Lowercase alphanumeric form used for hashing and similarity."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _hash(text: str) -> str:
    return hashlib.sha256(_normalize_for_match(text).encode("utf-8")).hexdigest()


def _shingle_id(shingle: str) -> int:
    """Stable 64-bit id (Python's built-in hash() is randomised per process)."""
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")


def _shingles(text: str, size: int) -> set[int]:
    tokens = _normalize_for_match(text).split()
    if len(tokens) < size:
        return set()
    return {_shingle_id(" ".join(tokens[i:i + size])) for i in range(len(tokens) - size + 1)}


def _page_text(page: CleanPage) -> str:
    return "\n".join(p.text for p in page.paragraphs)


def _doc_text(doc: CleanDocument) -> str:
    return "\n".join(_page_text(page) for page in doc.pages)


# --------------------------------------------------------------------------------------
# Stage 1: noise removal
# --------------------------------------------------------------------------------------
def _zone(line: ExtractedLine, height: float, band: float) -> str | None:
    centre = (line.bbox[1] + line.bbox[3]) / 2
    if centre < band * height:
        return "top"
    if centre > (1 - band) * height:
        return "bottom"
    return None


def _furniture_key(text: str) -> str:
    """Key that ignores page numbers so 'Page 3' and 'Page 4' headers match."""
    key = re.sub(r"\d+", "#", text.lower())
    if "|" in key:
        key = ROMAN_TOKEN_RE.sub("#", key)
    return re.sub(r"\s+", " ", key).strip()


def _same_row(a: ExtractedLine, b: ExtractedLine) -> bool:
    overlap = min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1])
    return overlap >= 0.5 * min(a.bbox[3] - a.bbox[1], b.bbox[3] - b.bbox[1])


def _remove_margin_furniture(doc: CleanDocument, ctx: _Context) -> int:
    """Drop page numbers and header/footer lines that repeat across pages."""
    cfg = ctx.config
    key_pages: dict[tuple[str, str], set[int]] = defaultdict(set)
    examples: dict[tuple[str, str], str] = {}
    for page in doc.pages:
        for line in page.lines:
            zone = _zone(line, page.height, cfg.margin_band)
            if zone and not PAGE_NUMBER_RE.match(line.text):
                key = (zone, _furniture_key(line.text))
                key_pages[key].add(page.page_number)
                examples.setdefault(key, line.text)
    needed = max(cfg.furniture_min_pages, math.ceil(cfg.furniture_page_share * len(doc.pages)))
    flagged = {key for key, pages in key_pages.items() if len(pages) >= needed}
    for key in sorted(flagged):
        ctx.noise_patterns.append({
            "doc_id": doc.doc_id, "zone": key[0], "pattern": key[1],
            "pages": len(key_pages[key]), "of_pages": len(doc.pages), "example": examples[key],
        })

    removed = 0
    for page in doc.pages:
        marked: dict[int, str] = {}
        for idx, line in enumerate(page.lines):
            zone = _zone(line, page.height, cfg.margin_band)
            if not zone:
                continue
            if PAGE_NUMBER_RE.match(line.text):
                marked[idx] = "page_number"
            elif (zone, _furniture_key(line.text)) in flagged:
                marked[idx] = "running_header_footer"
        for idx, line in enumerate(page.lines):  # same footer row as an already-flagged line
            if idx not in marked and _zone(line, page.height, cfg.margin_band) and any(
                _same_row(line, page.lines[j]) for j in list(marked)
            ):
                marked[idx] = "margin_row_companion"
        for idx, reason in marked.items():
            ctx.log("noise_removal", doc.doc_id, page.page_number, reason, page.lines[idx].text)
        removed += len(marked)
        page.lines = [line for idx, line in enumerate(page.lines) if idx not in marked]
    return removed


def _body_font_size(doc: CleanDocument) -> float:
    """Most common font size, weighted by character count."""
    weights: Counter = Counter()
    for page in doc.pages:
        for line in page.lines:
            weights[round(line.size * 2) / 2] += len(line.text)
    return weights.most_common(1)[0][0] if weights else 10.0


def _remove_decorative_lines(doc: CleanDocument, page: CleanPage, ctx: _Context) -> int:
    """Remove oversized ornaments and spaced-out banners; merge drop caps into their text."""
    cfg = ctx.config
    lines, kept, removed, i = page.lines, [], 0, 0
    while i < len(lines):
        line, text = lines[i], lines[i].text
        if len(text) == 1 and text.isalpha():
            nxt = lines[i + 1] if i + 1 < len(lines) else None
            if line.size >= 2 * doc.body_size and nxt is not None and nxt.text[:1].islower():
                lines[i + 1] = replace(nxt, text=text + nxt.text)  # drop cap: 'I' + 'f you ...'
                ctx.repairs["drop_caps_merged"] += 1
            else:
                ctx.log("noise_removal", doc.doc_id, page.page_number, "single_letter_divider", text)
                removed += 1
        elif LETTER_SPACED_RE.match(text):
            ctx.log("noise_removal", doc.doc_id, page.page_number, "letter_spaced_banner", text)
            removed += 1
        elif line.size >= cfg.decorative_size_ratio * doc.body_size:
            ctx.log("noise_removal", doc.doc_id, page.page_number, "oversized_decorative_text", text)
            removed += 1
        else:
            kept.append(line)
        i += 1
    page.lines = kept
    return removed


def _classify_page(page: CleanPage, cfg: CleaningConfig) -> str | None:
    """Return why a page carries no domain content, or None if it should be kept."""
    lines = page.lines
    if not lines:
        return "blank_or_image_only_page"
    if any(TOC_TITLE_RE.match(line.text) for line in lines[:3]):
        return "table_of_contents"
    leaders = sum(1 for line in lines if LEADER_RE.search(line.text))
    if leaders and leaders / len(lines) >= 0.30:
        return "table_of_contents"
    numeric = sum(1 for line in lines if NUMERIC_ONLY_RE.match(line.text))
    average_words = sum(count_words(line.text) for line in lines) / len(lines)
    if len(lines) >= 15 and numeric / len(lines) >= 0.25 and average_words < 5:
        return "table_of_contents"
    text = " ".join(line.text for line in lines).lower()
    if any(re.search(marker, text) for marker in cfg.boilerplate_markers):
        return "legal_or_administrative_boilerplate"
    if page.page_number == 1 and page.words < cfg.min_cover_page_words:
        return "cover_page"
    return None


def _stage_noise_removal(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
    removed = 0
    for doc in docs:
        for page in doc.pages:
            kept = []
            for line in page.lines:
                text = normalize_text(line.text)
                if text in BULLET_LEVELS:
                    kept.append(replace(line, text=text))
                elif not any(ch.isalnum() for ch in text):
                    ctx.log("noise_removal", doc.doc_id, page.page_number, "symbol_only_line", line.text, words=0)
                    removed += 1
                else:
                    kept.append(replace(line, text=text))
            page.lines = kept
        removed += _remove_margin_furniture(doc, ctx)
        doc.body_size = _body_font_size(doc)
        for page in doc.pages:
            removed += _remove_decorative_lines(doc, page, ctx)
        for page in doc.pages:
            page.drop_reason = _classify_page(page, ctx.config)
    return docs, removed


# --------------------------------------------------------------------------------------
# Stage 2: layout reflow
# --------------------------------------------------------------------------------------
def _is_heading(line: ExtractedLine, body_size: float, cfg: CleaningConfig) -> bool:
    words = count_words(line.text)
    if words == 0 or words > cfg.max_heading_words or line.text[-1] in ",;":
        return False
    larger = line.size >= cfg.heading_size_ratio * body_size
    bold_label = line.bold and line.size >= 0.95 * body_size and words <= 12 and line.text[-1] not in ".:!?"
    return larger or bold_label


def _ends_sentence(text: str) -> bool:
    return text.rstrip()[-1:] in ".!?:;)\"'\u201d]"


def _ends_terminally(text: str) -> bool:
    """True for a clause that ends with real sentence punctuation (brackets and parentheses do not count)."""
    return text.rstrip()[-1:] in ".!?:;\"'\u201d"


def _merge_marker_lines(lines: list[ExtractedLine]) -> list[ExtractedLine]:
    """Rejoin list numbers ('1.', '(a)') that the PDF stores as separate lines from their text."""
    merged: list[ExtractedLine] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if nxt is not None and LIST_MARKER_RE.match(line.text) and _same_row(line, nxt) and nxt.bbox[0] > line.bbox[2]:
            bbox = (line.bbox[0], min(line.bbox[1], nxt.bbox[1]), nxt.bbox[2], max(line.bbox[3], nxt.bbox[3]))
            merged.append(replace(nxt, text=f"{line.text} {nxt.text}", bbox=bbox))
            i += 2
        else:
            merged.append(line)
            i += 1
    return merged


def _starts_new_paragraph(prev: ExtractedLine, line: ExtractedLine) -> bool:
    if NUMBERED_ITEM_RE.match(line.text):
        return True
    if line.block != prev.block:
        # A paragraph interrupted by a figure or column break continues in lowercase.
        return _ends_sentence(prev.text) or not line.text[:1].islower()
    gap = line.bbox[1] - prev.bbox[3]
    height = max(prev.bbox[3] - prev.bbox[1], 1.0)
    if gap > 0.6 * height:
        return True
    return line.bbox[0] - prev.bbox[0] > 6 and _ends_sentence(prev.text)


def _join(first: str, second: str) -> str:
    if first.endswith("-") and len(first) > 1 and first[-2].isalpha() and second[:1].isalpha():
        return first[:-1] + SOFT_BREAK + second
    return first + " " + second


def _assemble_page(doc: CleanDocument, page: CleanPage, ctx: _Context) -> int:
    """Group a page's lines into headings, paragraphs and bullets. Returns fragments dropped."""
    cfg, body = ctx.config, doc.body_size
    paragraphs: list[Paragraph] = []
    current: Paragraph | None = None
    prev: ExtractedLine | None = None
    pending_level: int | None = None

    for line in _merge_marker_lines(page.lines):
        text = line.text.strip()
        if text in BULLET_LEVELS:  # bullet glyph on its own line; the item text follows
            if current:
                paragraphs.append(current)
                current = None
            pending_level, prev = BULLET_LEVELS[text], None
            continue

        bullet_level, content = None, text
        glyph = BULLET_START_RE.match(text)
        dash = DASH_BULLET_RE.match(text)
        if pending_level is not None:
            bullet_level, pending_level = pending_level, None
        elif glyph:
            bullet_level, content = BULLET_LEVELS[glyph.group(1)], glyph.group(2).strip()
        elif dash:
            bullet_level, content = 0, dash.group(1).strip()

        if bullet_level is not None:
            if current:
                paragraphs.append(current)
            current = Paragraph(content, "bullet", level=bullet_level, size=line.size)
        elif _is_heading(line, body, cfg):
            if current and current.kind == "heading" and prev is not None \
                    and prev.block == line.block and abs(current.size - line.size) < 0.5:
                current.text += " " + text  # heading wrapped over two lines
            else:
                if current:
                    paragraphs.append(current)
                current = Paragraph(text, "heading", size=line.size)
        elif current is not None and current.kind in ("paragraph", "bullet") \
                and prev is not None and not _starts_new_paragraph(prev, line):
            current.text = _join(current.text, text)
        else:
            if current:
                paragraphs.append(current)
            current = Paragraph(text, "paragraph", size=line.size)
        prev = line
    if current:
        paragraphs.append(current)

    kept, dropped = [], 0
    for para in paragraphs:
        if para.kind == "paragraph" and END_MARK_RE.search(para.text) and para is paragraphs[-1]:
            para.text = END_MARK_RE.sub("", para.text)
            ctx.repairs["end_of_article_marks_removed"] += 1
        label_like = para.kind == "paragraph" and not URL_RE.match(para.text) and (
            LONE_TAG_RE.match(para.text)
            or (para.words < cfg.min_fragment_words and not _ends_terminally(para.text))
        )
        if label_like:
            ctx.log("layout_reflow", doc.doc_id, page.page_number, "label_or_table_cell_fragment", para.text)
            dropped += 1
        else:
            kept.append(para)
    page.paragraphs, page.reflowed = kept, True
    return dropped


def _resolve_hyphens(docs: list[CleanDocument], ctx: _Context) -> None:
    """Decide whether each end-of-line hyphen was a line-break hyphen or part of a compound.

    Evidence, in order: the hyphenated compound written unbroken elsewhere, the joined word written
    unbroken elsewhere, then (if neither is attested) whether both halves are ordinary standalone
    words, as in 'short-term'. Vocabulary is pooled over the whole corpus.
    """
    words: Counter = Counter()
    compounds: Counter = Counter()
    for doc in docs:
        for page in doc.pages:
            for para in page.paragraphs:
                clean = para.text.replace(SOFT_BREAK, " ").lower()
                words.update(re.findall(r"[^\W\d_]+", clean))
                compounds.update(re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)+", clean))
    pattern = re.compile(rf"(\w+){SOFT_BREAK}(\w+)")

    def decide(match: re.Match) -> str:
        left, right = match.group(1), match.group(2)
        compound, joined = f"{left}-{right}".lower(), (left + right).lower()
        if compounds[compound] > words[joined]:
            keep_hyphen = True
        elif words[joined] > 0:
            keep_hyphen = False
        else:
            keep_hyphen = right[0].isupper() or (
                len(left) >= 4 and len(right) >= 4 and words[left.lower()] >= 2 and words[right.lower()] >= 2
            ) or (
                # middle of 'point-to-point', 'end-to-end', 'up-to-date'
                right.lower() in LINKING_WORDS and len(left) >= 3 and words[left.lower()] >= 2
            )
        ctx.repairs["hyphens_kept" if keep_hyphen else "hyphens_removed"] += 1
        return f"{left}-{right}" if keep_hyphen else left + right

    for doc in docs:
        for page in doc.pages:
            for para in page.paragraphs:
                if SOFT_BREAK in para.text:
                    para.text = pattern.sub(decide, para.text).replace(SOFT_BREAK, "-")


def _assign_heading_levels(doc: CleanDocument) -> None:
    sizes = sorted({para.size for page in doc.pages for para in page.paragraphs if para.kind == "heading"}, reverse=True)
    rank = {size: min(i + 1, 3) for i, size in enumerate(sizes)}
    for page in doc.pages:
        for para in page.paragraphs:
            if para.kind == "heading":
                para.level = rank[para.size]


def _stage_reflow(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
    dropped = 0
    for doc in docs:
        for page in doc.pages:
            dropped += _assemble_page(doc, page, ctx)
    _resolve_hyphens(docs, ctx)
    for doc in docs:
        _assign_heading_levels(doc)
    return docs, dropped


# --------------------------------------------------------------------------------------
# Stage 3: non-content pages
# --------------------------------------------------------------------------------------
def _stage_non_content_pages(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
    removed = 0
    for doc in docs:
        kept = []
        for page in doc.pages:
            if page.drop_reason:
                text = _page_text(page)
                ctx.log("non_content_pages", doc.doc_id, page.page_number, page.drop_reason, text, words=page.words)
                removed += 1
            else:
                kept.append(page)
        doc.pages = kept
    return docs, removed


# --------------------------------------------------------------------------------------
# Stage 4: length filter
# --------------------------------------------------------------------------------------
def _make_length_stage(label: str):
    def stage(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
        minimum, kept = ctx.config.min_document_words, []
        for doc in docs:
            if label == "length_filter":
                ctx.length_profile.append({"doc_id": doc.doc_id, "words": doc.words, "pages": len(doc.pages)})
            if doc.words < minimum:
                ctx.rejected.append({
                    "doc_id": doc.doc_id, "source_file": doc.source_file, "stage": label,
                    "reason": f"{doc.words} words < minimum {minimum}", "words": doc.words,
                })
            else:
                kept.append(doc)
        return kept, len(docs) - len(kept)
    return stage


# --------------------------------------------------------------------------------------
# Stage 5: deduplication
# --------------------------------------------------------------------------------------
def _reject_document(doc: CleanDocument, ctx: _Context, stage: str, reason: str, **extra) -> None:
    ctx.rejected.append({"doc_id": doc.doc_id, "source_file": doc.source_file, "stage": stage,
                         "reason": reason, "words": doc.words, **extra})


def _stage_exact_duplicate_documents(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
    seen: dict[str, str] = {}
    kept: list[CleanDocument] = []
    for doc in docs:
        digest = _hash(_doc_text(doc))
        if digest in seen:
            _reject_document(doc, ctx, "exact_duplicate_document", f"identical text to {seen[digest]}", kept_source=seen[digest])
        else:
            seen[digest] = doc.doc_id
            kept.append(doc)
    return kept, len(docs) - len(kept)


def _stage_exact_duplicate_pages(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
    seen: dict[str, str] = {}
    removed = 0
    for doc in docs:
        kept = []
        for page in doc.pages:
            text = _page_text(page)
            if count_words(text) >= ctx.config.min_dedup_words:
                digest = _hash(text)
                if digest in seen:
                    ctx.log("exact_duplicate_page", doc.doc_id, page.page_number, "identical_page", text, kept_source=seen[digest])
                    removed += 1
                    continue
                seen[digest] = f"{doc.doc_id}:p{page.page_number}"
            kept.append(page)
        doc.pages = kept
    return docs, removed


def _filter_paragraphs(docs, ctx, stage: str, reason: str, is_duplicate) -> int:
    """Drop paragraphs for which `is_duplicate(doc, page, para)` returns the kept source, else None."""
    removed = 0
    for doc in docs:
        for page in doc.pages:
            kept: list[Paragraph] = []
            for para in page.paragraphs:
                comparable = para.kind != "heading" and para.words >= ctx.config.min_dedup_words
                source = is_duplicate(doc, page, para) if comparable else None
                if source is None:
                    kept.append(para)
                    continue
                kept_source, similarity = source
                extra = {"kept_source": kept_source}
                if similarity is not None:
                    extra["similarity"] = round(similarity, 3)
                ctx.log(stage, doc.doc_id, page.page_number, reason, para.text, **extra)
                if kept and kept[-1].kind == "heading":
                    kept[-1].orphan_candidate = True
                removed += 1
            page.paragraphs = kept
    return removed


def _stage_exact_duplicate_paragraphs(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
    seen: dict[str, str] = {}

    def check(doc, page, para):
        digest = _hash(para.text)
        if digest in seen:
            return seen[digest], 1.0
        seen[digest] = f"{doc.doc_id}:p{page.page_number}"
        return None

    return docs, _filter_paragraphs(docs, ctx, "exact_duplicate_paragraph", "identical_paragraph", check)


def _stage_near_duplicate_paragraphs(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
    cfg = ctx.config
    registry: list[tuple[str, int, str]] = []  # (source label, shingle count, text snippet)
    index: dict[int, list[int]] = defaultdict(list)
    closest: list[tuple[float, str, str, str, str]] = []  # best pairs seen, even below the threshold
    compared = 0

    def check(doc, page, para):
        nonlocal compared
        shingles = _shingles(para.text, cfg.shingle_size)
        if not shingles:
            return None
        compared += 1
        overlap: Counter = Counter()
        for shingle in shingles:
            for entry in index.get(shingle, ()):
                overlap[entry] += 1
        best_id, best = None, 0.0
        for entry, shared in overlap.items():
            similarity = shared / (len(shingles) + registry[entry][1] - shared)
            if similarity > best:
                best_id, best = entry, similarity
        label = f"{doc.doc_id}:p{page.page_number}"
        if best_id is not None:
            closest.append((best, registry[best_id][0], label, registry[best_id][2], para.text[:80]))
            closest.sort(key=lambda item: -item[0])
            del closest[5:]
        if best_id is not None and best >= cfg.paragraph_similarity_threshold:
            return registry[best_id][0], best
        registry.append((label, len(shingles), para.text[:80]))
        for shingle in shingles:
            index[shingle].append(len(registry) - 1)
        return None

    removed = _filter_paragraphs(docs, ctx, "near_duplicate_paragraph", "near_duplicate_paragraph", check)
    ctx.dedup_evidence["paragraphs_compared"] = compared
    ctx.dedup_evidence["closest_paragraph_pairs"] = [
        {"jaccard": round(sim, 3), "first": a, "second": b, "first_text": ta, "second_text": tb}
        for sim, a, b, ta, tb in closest
    ]
    return docs, removed


def _stage_near_duplicate_documents(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
    cfg, kept, sets = ctx.config, [], []
    highest = {"jaccard": 0.0, "first": "", "second": ""}
    for doc in docs:
        shingles = _shingles(_doc_text(doc), cfg.shingle_size)
        duplicate_of = None
        for other, other_set in zip(kept, sets):
            union = len(shingles | other_set)
            similarity = len(shingles & other_set) / union if union else 0.0
            if similarity > highest["jaccard"]:
                highest = {"jaccard": round(similarity, 4), "first": other.doc_id, "second": doc.doc_id}
            if similarity >= cfg.document_similarity_threshold:
                duplicate_of = (other.doc_id, similarity)
                break
        if duplicate_of:
            _reject_document(doc, ctx, "near_duplicate_document",
                             f"Jaccard {duplicate_of[1]:.2f} with {duplicate_of[0]}", kept_source=duplicate_of[0])
        else:
            kept.append(doc)
            sets.append(shingles)
    ctx.dedup_evidence["closest_document_pair"] = highest
    return kept, len(docs) - len(kept)


def _stage_tidy_after_dedup(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
    """Remove headings left without content by deduplication, then pages left empty."""
    removed = 0
    for doc in docs:
        changed = True
        while changed:
            changed = False
            flat = [(page, para) for page in doc.pages for para in page.paragraphs]
            for position, (page, para) in enumerate(flat):
                if para.kind != "heading" or not para.orphan_candidate:
                    continue
                following = flat[position + 1][1] if position + 1 < len(flat) else None
                if following is None or (following.kind == "heading" and following.level <= para.level):
                    ctx.log("tidy_after_dedup", doc.doc_id, page.page_number, "orphan_heading", para.text)
                    page.paragraphs.remove(para)
                    removed += 1
                    changed = True
                    break
        kept = []
        for page in doc.pages:
            if page.paragraphs:
                kept.append(page)
            else:
                ctx.log("tidy_after_dedup", doc.doc_id, page.page_number, "empty_page_after_dedup", "", words=0)
                removed += 1
        doc.pages = kept
    return docs, removed


# --------------------------------------------------------------------------------------
# Stage 6: language filter
# --------------------------------------------------------------------------------------
def detect_language_profile(text: str, cfg: CleaningConfig) -> dict:
    """Detect language chunk-by-chunk with langdetect and report the vote distribution."""
    DetectorFactory.seed = cfg.language_seed
    words = text.split()
    chunks = [" ".join(words[i:i + cfg.language_chunk_words]) for i in range(0, len(words), cfg.language_chunk_words)]
    chunks = [chunk for chunk in chunks if len(chunk) >= 50]
    if len(chunks) > cfg.language_max_chunks:
        picks = [round(i * (len(chunks) - 1) / (cfg.language_max_chunks - 1)) for i in range(cfg.language_max_chunks)]
        chunks = [chunks[i] for i in picks]
    votes: Counter = Counter()
    for chunk in chunks:
        try:
            votes[detect_langs(chunk)[0].lang] += 1
        except LangDetectException:
            votes["unknown"] += 1
    total = sum(votes.values())
    language = votes.most_common(1)[0][0] if votes else "unknown"
    return {"language": language, "english_share": votes.get("en", 0) / total if total else 0.0,
            "chunks_sampled": total, "votes": dict(votes)}


def _stage_language_filter(docs: list[CleanDocument], ctx: _Context) -> tuple[list[CleanDocument], int]:
    cfg, kept = ctx.config, []
    for doc in docs:
        profile = detect_language_profile(_doc_text(doc), cfg)
        doc.language, doc.english_share = profile["language"], profile["english_share"]
        keep = doc.language == "en" and doc.english_share >= cfg.min_english_share
        ctx.language_report.append({
            "doc_id": doc.doc_id, "source_file": doc.source_file, "language": doc.language,
            "english_share": round(doc.english_share, 3), "chunks_sampled": profile["chunks_sampled"],
            "votes": profile["votes"], "decision": "retained" if keep else "rejected",
        })
        if keep:
            kept.append(doc)
        else:
            _reject_document(doc, ctx, "language_filter",
                             f"detected '{doc.language}', English share {doc.english_share:.0%}")
    return kept, len(docs) - len(kept)


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------
def _to_clean_document(extracted: ExtractedDocument) -> CleanDocument:
    pages = [CleanPage(page.page_number, page.height, list(page.lines)) for page in extracted.pages]
    return CleanDocument(extracted.doc_id, extracted.source_file, extracted.sha256,
                         extracted.title, extracted.page_count, pages)


def _snapshot(docs: list[CleanDocument]) -> dict:
    return {"documents": len(docs), "pages": sum(len(d.pages) for d in docs), "words": sum(d.words for d in docs)}


STAGES = (
    ("noise_removal", "Noise removal (headers, footers, page numbers, decoration, icon glyphs)", "lines", _stage_noise_removal),
    ("layout_reflow", "Layout reflow (paragraphs, headings, bullets, de-hyphenation)", "label fragments", _stage_reflow),
    ("non_content_pages", "Non-content page removal (contents, legal, cover, blank)", "pages", _stage_non_content_pages),
    ("length_filter", "Length filter (documents below minimum words)", "documents", _make_length_stage("length_filter")),
    ("exact_duplicate_documents", "Exact duplicate documents (SHA-256 of normalised text)", "documents", _stage_exact_duplicate_documents),
    ("exact_duplicate_pages", "Exact duplicate pages (SHA-256)", "pages", _stage_exact_duplicate_pages),
    ("exact_duplicate_paragraphs", "Exact duplicate paragraphs/sections (SHA-256)", "paragraphs", _stage_exact_duplicate_paragraphs),
    ("near_duplicate_paragraphs", "Near-duplicate paragraphs/sections (shingle Jaccard)", "paragraphs", _stage_near_duplicate_paragraphs),
    ("near_duplicate_documents", "Near-duplicate documents (shingle Jaccard)", "documents", _stage_near_duplicate_documents),
    ("tidy_after_dedup", "Tidy after deduplication (orphan headings, empty pages)", "headings/pages", _stage_tidy_after_dedup),
    ("length_recheck", "Length re-check after deduplication", "documents", _make_length_stage("length_recheck")),
    ("language_filter", "Language filter (langdetect, English only)", "documents", _stage_language_filter),
)


def run_cleaning_pipeline(extracted: list[ExtractedDocument], config: CleaningConfig | None = None) -> CleaningResult:
    """Run every cleaning operation in order and collect before/after statistics."""
    ctx = _Context(config or CleaningConfig())
    docs = [_to_clean_document(doc) for doc in extracted]
    raw = _snapshot(docs)
    rows = [{"Step": 0, "Operation": "Raw extraction (PyMuPDF, page-by-page)", "Unit removed": "-", "Items removed": 0,
             "Docs before": raw["documents"], "Docs after": raw["documents"],
             "Pages before": raw["pages"], "Pages after": raw["pages"],
             "Words before": raw["words"], "Words after": raw["words"]}]
    counts: dict[str, int] = {}
    for step, (key, label, unit, stage) in enumerate(STAGES, start=1):
        before = _snapshot(docs)
        docs, removed = stage(docs, ctx)
        after = _snapshot(docs)
        counts[key] = removed
        rows.append({"Step": step, "Operation": label, "Unit removed": unit, "Items removed": removed,
                     "Docs before": before["documents"], "Docs after": after["documents"],
                     "Pages before": before["pages"], "Pages after": after["pages"],
                     "Words before": before["words"], "Words after": after["words"]})
    final = _snapshot(docs)
    summary = {
        "source_pdfs": len(extracted),
        "extracted_documents": len(extracted),
        "extracted_pages": sum(d.page_count for d in extracted),
        "extracted_words": raw["words"],
        "noise_lines_removed": counts["noise_removal"],
        "non_content_pages_removed": counts["non_content_pages"],
        "documents_rejected_by_length": counts["length_filter"] + counts["length_recheck"],
        "duplicate_documents_removed": counts["exact_duplicate_documents"] + counts["near_duplicate_documents"],
        "duplicate_pages_removed": counts["exact_duplicate_pages"],
        "duplicate_paragraphs_removed_exact": counts["exact_duplicate_paragraphs"],
        "duplicate_paragraphs_removed_near": counts["near_duplicate_paragraphs"],
        "documents_rejected_by_language": counts["language_filter"],
        "final_txt_files": final["documents"],
        "final_pages": final["pages"],
        "final_word_count": final["words"],
    }
    return CleaningResult(docs, pd.DataFrame(rows), summary, ctx.removal_log, ctx.rejected,
                          ctx.noise_patterns, ctx.language_report, dict(ctx.repairs), ctx.dedup_evidence,
                          ctx.length_profile, ctx.config)


# --------------------------------------------------------------------------------------
# Output: corpus files and audit artefacts
# --------------------------------------------------------------------------------------
def render_document(doc: CleanDocument, cfg: CleaningConfig) -> str:
    """Render a cleaned document as plain text with a metadata header and optional page markers."""
    header = [
        f"Document: {doc.display_title}",
        f"Source file: {doc.source_file}",
        f"Source pages: {doc.pages_extracted} (retained: {len(doc.pages)})",
        f"Language: {doc.language or 'unknown'}",
        "-" * 60,
        "",
    ]
    blocks: list[str] = []
    for page in doc.pages:
        if cfg.include_page_markers:
            blocks.append(f"[Page {page.page_number}]")
        previous_kind = None
        for para in page.paragraphs:
            if para.kind == "heading":
                line = f"{'#' * max(para.level, 1)} {para.text}"
            elif para.kind == "bullet":
                line = f"{'  ' * para.level}- {para.text}"
            else:
                line = para.text
            if para.kind == "bullet" and previous_kind == "bullet" and blocks:
                blocks[-1] += "\n" + line  # keep list items together
            else:
                blocks.append(line)
            previous_kind = para.kind
    return "\n".join(header) + "\n\n".join(blocks) + "\n"


def write_corpus(documents: list[CleanDocument], corpus_dir: Path, cfg: CleaningConfig) -> list[dict]:
    """Write one UTF-8 .txt file per document; returns the corpus manifest. Replaces stale .txt files."""
    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for stale in corpus_dir.glob("*.txt"):
        stale.unlink()
    manifest = []
    for doc in documents:
        text = render_document(doc, cfg)
        path = corpus_dir / f"{doc.doc_id}.txt"
        path.write_text(text, encoding="utf-8", newline="\n")
        manifest.append({
            "doc_id": doc.doc_id, "txt_file": path.name, "source_file": doc.source_file,
            "source_sha256": doc.sha256, "title": doc.display_title, "language": doc.language,
            "english_share": round(doc.english_share, 3), "source_pages": doc.pages_extracted,
            "retained_pages": [p.page_number for p in doc.pages], "words": doc.words,
            "paragraphs": sum(len(p.paragraphs) for p in doc.pages),
            "txt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        })
    return manifest


def _write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_cleaning_artifacts(result: CleaningResult, manifest: list[dict], paths: dict[str, Path],
                            validation: dict | None = None) -> None:
    """Persist the audit trail. `paths` keys: noise, removal_log, rejected, language, stats, manifest,
    evidence and (when `validation` is given) validation."""
    _write_json(paths["noise"], result.noise_patterns)
    _write_json(paths["rejected"], result.rejected)
    _write_json(paths["language"], result.language_report)
    _write_json(paths["manifest"], manifest)
    _write_json(paths["evidence"], {"summary": result.summary, "repairs": result.repairs,
                                    "dedup": result.dedup_evidence, "length_profile": result.length_profile})
    if validation is not None:
        _write_json(paths["validation"], validation)
    result.stats.to_csv(paths["stats"], index=False, encoding="utf-8")
    log_path = Path(paths["removal_log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in result.removal_log:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------------
# Validation of the written corpus
# --------------------------------------------------------------------------------------
KNOWLEDGE_AREAS: dict[str, tuple[str, ...]] = {
    # (?-i:...) keeps acronyms case-sensitive so the ordinary word 'solid' is not counted.
    "SOLID principles": (
        r"single[- ]responsibility", r"open[/ -]closed", r"liskov", r"interface[- ]segregation",
        r"dependency[- ]inversion", r"(?-i:\bSOLID\b)",
    ),
    "OO design patterns": (
        r"design patterns?", r"gang of four", r"(?-i:\bGoF\b)",
        r"\b(?:factory|abstract factory|builder|singleton|prototype|adapter|bridge|composite|decorator|facade|"
        r"flyweight|proxy|observer|strategy|command|iterator|mediator|memento|visitor|template method|"
        r"chain of responsibility)\s+(?:design\s+)?patterns?\b",
        r"\b(?:singleton|flyweight|memento)\b",
    ),
    "Software architecture": (
        r"software architecture", r"architectural (?:style|decision|pattern|view|tactic|element)s?",
        r"\barchitects?\b", r"\bcomponents?\b", r"\bmodules?\b", r"building blocks?",
    ),
    "Design quality attributes": (
        r"quality (?:attribute|requirement|goal|scenario|model)s?",
        r"\b(?:maintainab|modifiab|extensib|testab|reliab|availab|interoperab|portab|usab|scalab|reusab)\w*",
    ),
    "Clean code & best practices": (
        r"clean code", r"refactor\w*", r"code smells?", r"\b(?:coupling|cohesion)\b", r"technical debt",
        r"\b(?:coding|design) (?:guidelines?|best practices?|principles?)\b", r"(?-i:\b(?:DRY|KISS|YAGNI)\b)",
        r"\breadab\w+", r"\bunit tests?\b",
    ),
}
# Specific concepts per knowledge area, to show how deep (not just whether) each area is covered.
CONCEPTS: dict[str, dict[str, str]] = {
    "SOLID principles": {
        "Single Responsibility": r"single[- ]responsibility",
        "Open/Closed": r"open[/ -]closed",
        "Liskov Substitution": r"liskov",
        "Interface Segregation": r"interface[- ]segregation",
        "Dependency Inversion": r"dependency[- ]inversion",
    },
    "OO design patterns": {
        "design pattern (term)": r"design patterns?",
        "Strategy": r"\bstrategy\b", "Observer": r"\bobserver\b", "Factory": r"\bfactory\b",
        "Singleton": r"\bsingleton\b", "Proxy": r"\bproxy\b", "Adapter": r"\badapter\b",
        "Facade": r"\bfacade\b", "Decorator": r"\bdecorator\b",
    },
    "Software architecture": {
        "architectural style/pattern": r"architectur\w+ (?:style|pattern)s?",
        "layers/layered": r"\blayer(?:s|ed)?\b", "building block": r"building blocks?",
        "architectural decision": r"architectur\w+ decisions?", "component": r"\bcomponents?\b",
    },
    "Design quality attributes": {
        "maintainability": r"maintainab\w+", "modifiability": r"modifiab\w+", "performance": r"\bperformance\b",
        "security": r"\bsecurity\b", "reliability": r"reliab\w+", "testability": r"testab\w+",
        "quality scenario": r"quality (?:attribute )?scenarios?", "tradeoff": r"trade-?offs?",
    },
    "Clean code & best practices": {
        "refactoring": r"refactor\w*", "code smell": r"code smells?", "coupling": r"\bcoupling\b",
        "cohesion": r"\bcohesion\b", "technical debt": r"technical debt", "readability": r"readab\w+",
        "unit test": r"unit tests?", "separation of concerns": r"separation of concerns",
    },
}
_RESIDUE_PATTERNS = {
    "private-use glyphs": re.compile(r"[\ue000-\uf8ff]"),
    "mojibake (U+00C3/U+0393/box-drawing)": re.compile(r"[\u00c3\u0393\u2500-\u257f]"),
    "dot-leader lines": re.compile(r"(?:\.\s*){5,}"),
    "page-number-only lines": re.compile(r"^\s*(?:page\s+)?\d{1,4}\s*$", re.IGNORECASE | re.MULTILINE),
    "control characters": re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]"),
}


def _body_words(text: str) -> int:
    """Words in a written file excluding the metadata header and [Page N] markers."""
    body = text.split("-" * 60, 1)[-1]
    return count_words(re.sub(r"^\[Page \d+\]$", "", body, flags=re.MULTILINE))


def validate_corpus(corpus_dir: Path, manifest: list[dict], cfg: CleaningConfig) -> dict:
    """Re-read the written .txt files and check integrity, residual noise and domain coverage."""
    corpus_dir = Path(corpus_dir)
    checks, per_file, coverage = [], [], []
    texts: dict[str, str] = {}
    for entry in manifest:
        path = corpus_dir / entry["txt_file"]
        raw = path.read_bytes() if path.exists() else b""
        try:
            texts[entry["doc_id"]] = raw.decode("utf-8")
        except UnicodeDecodeError:
            texts[entry["doc_id"]] = ""

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    record("at least 5 .txt files in domain_corpus/", len(manifest) >= 5, f"{len(manifest)} files")
    record("every manifest file exists and decodes as UTF-8", all(texts.values()), f"{sum(bool(t) for t in texts.values())}/{len(manifest)} readable")
    on_disk = sorted(p.name for p in corpus_dir.glob("*.txt"))
    record("no stray .txt files", on_disk == sorted(e["txt_file"] for e in manifest), f"{len(on_disk)} on disk")
    record("file hashes are unique", len({e["txt_sha256"] for e in manifest}) == len(manifest), "SHA-256 of each file")
    stale = [e["doc_id"] for e in manifest
             if hashlib.sha256(texts[e["doc_id"]].encode("utf-8")).hexdigest() != e["txt_sha256"]]
    record("files on disk match the manifest hashes", not stale, f"mismatched: {stale}" if stale else "all match")
    short = [e["doc_id"] for e in manifest if _body_words(texts[e["doc_id"]]) < cfg.min_document_words]
    record(f"every file has >= {cfg.min_document_words} words", not short, f"short: {short}" if short else "all pass")

    for name, pattern in _RESIDUE_PATTERNS.items():
        hits = {doc_id: len(pattern.findall(text)) for doc_id, text in texts.items()}
        total = sum(hits.values())
        record(f"no residual {name}", total == 0, f"{total} matches" + (f" {hits}" if total else ""))

    lone = {}
    for doc_id, text in texts.items():
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text.split("-" * 60, 1)[-1]) if b.strip()]
        found = [b for b in blocks if LONE_TAG_RE.match(b) and not re.fullmatch(r"\[Page \d+\]", b)]
        if found:
            lone[doc_id] = found[:3]
    record("no paragraph consisting only of a list number or [tag]", not lone, f"{lone}" if lone else "none")

    pages_with_line: dict[str, set[tuple[str, int]]] = defaultdict(set)
    page_totals: dict[str, int] = {}
    for doc_id, text in texts.items():
        pages = re.split(r"^\[Page \d+\]$", text.split("-" * 60, 1)[-1], flags=re.MULTILINE)[1:]
        page_totals[doc_id] = len(pages)
        for number, page_text in enumerate(pages):
            for line in {l.strip() for l in page_text.splitlines() if len(l.strip()) >= 20 and not l.startswith("#")}:
                pages_with_line[line].add((doc_id, number))
    residue = []
    for line, where in pages_with_line.items():
        for doc_id in {d for d, _ in where}:
            share = sum(1 for d, _ in where if d == doc_id) / max(page_totals[doc_id], 1)
            if page_totals[doc_id] >= 4 and share >= 0.4:
                residue.append((doc_id, line, round(share, 2)))
    record("no line repeats on >= 40% of a file's pages (header/footer residue)", not residue,
           f"{residue[:3]}" if residue else "none")
    repeated = Counter({line: len(where) for line, where in pages_with_line.items() if len(where) >= 8})

    for entry in manifest:
        text = texts[entry["doc_id"]]
        body = text.split("-" * 60, 1)[-1]
        row = {"doc_id": entry["doc_id"], "words": _body_words(text)}
        for area, patterns in KNOWLEDGE_AREAS.items():
            row[area] = sum(len(re.findall(p, body, re.IGNORECASE)) for p in patterns)
        coverage.append(row)
        paragraphs = [p for p in re.split(r"\n\s*\n", body) if p.strip() and not p.startswith(("#", "[Page"))]
        per_file.append({
            "doc_id": entry["doc_id"], "words": row["words"], "paragraph_blocks": len(paragraphs),
            "headings": len(re.findall(r"^#{1,3} ", body, re.MULTILINE)),
            "bullets": len(re.findall(r"^\s*- ", body, re.MULTILINE)),
            "page_markers": len(re.findall(r"^\[Page \d+\]$", body, re.MULTILINE)),
        })
    totals = {area: sum(row[area] for row in coverage) for area in KNOWLEDGE_AREAS}
    concepts = []
    for area, items in CONCEPTS.items():
        for concept, pattern in items.items():
            per_doc = {doc_id: len(re.findall(pattern, text.split("-" * 60, 1)[-1], re.IGNORECASE))
                       for doc_id, text in texts.items()}
            concepts.append({"area": area, "concept": concept, "total": sum(per_doc.values()),
                             "documents": sum(1 for n in per_doc.values() if n), **per_doc})
    record("every knowledge area is mentioned somewhere in the corpus", all(v > 0 for v in totals.values()),
           ", ".join(f"{a}: {v}" for a, v in totals.items()))
    return {"checks": checks, "per_file": per_file, "coverage": coverage, "area_totals": totals,
            "concepts": concepts, "top_repeated_lines": repeated.most_common(5)}
