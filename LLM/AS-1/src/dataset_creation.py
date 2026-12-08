"""Part B1: build an instruction dataset from the cleaned domain corpus, validate it and split it.

Generation approach (spec-driven extractive generation)
-------------------------------------------------------
Each pair is described by a *specification*: a question plus one or more *anchors* that point at the
opening words of source sentences in `data/domain_corpus/*.txt`. The builder pulls those sentences out of
the corpus verbatim and assembles the response from them, so no sentence in a response can come from
anywhere except the cleaned corpus. The specifications (questions and anchors) were written by the AI
coding assistant after reading the corpus; no external LLM service was called. `GENERATION_BRIEF` records
the rules that were followed. Validation then re-checks every response against the corpus independently.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz

AREAS = (
    "SOLID principles",
    "Design patterns",
    "Software architecture",
    "Design quality attributes",
    "Coding best practices",
)
CATEGORIES = (
    "Conceptual understanding",
    "Explanation of principles",
    "Comparison between design principles",
    "Comparison between design patterns",
    "Identification of design violations",
    "Practical design recommendations",
    "Advantages and disadvantages",
    "Software architecture evaluation",
)
COMPLEXITY_LEVELS = ("basic", "intermediate", "advanced")

GENERATION_BRIEF = """\
Authoring brief applied to every pair (no external LLM service was used):
1. Read the cleaned corpus passage(s) first. Write one question that the passage(s) answer directly.
2. The response is assembled only from verbatim corpus sentences, selected with anchors; the author adds no
   sentence of their own. The only added text allowed is a short label (e.g. "Coupling:") naming a concept
   that already appears in the question, used to separate the passages of a comparison.
3. Never add facts, examples, numbers or opinions that the cited passages do not contain.
4. Vary the question wording, the knowledge area, the category and the difficulty:
   basic = recall one definition; intermediate = explain a relationship or purpose; advanced = compare,
   evaluate or recommend using two or more passages.
5. A scenario in a question is only a premise; the answer must come from passages that address it.
6. Prefer passages that stand alone: avoid sentences that point at a figure, table, section or "see also".
"""

HEADER_RULE = "-" * 60
PAGE_MARKER = re.compile(r"^\[Page (\d+)\]$")
BULLET_LINE = re.compile(r"^(\s*)- (.*)$")
# Exam-relevance tags in the iSAQB curriculum, e.g. '(R1)' or '(R1-R3)'; they carry no domain content.
RELEVANCE_TAG = re.compile(r"\s*\(R\d(?:\s*[-,]\s*R?\d)*\)")
_TERMINAL = ".!?:;\"'\u201d)]"
_ABBREVIATIONS = {"e.g", "i.e", "etc", "vs", "cf", "al", "fig", "approx", "ca", "no", "dr", "mr", "inc", "jr", "st", "e.v"}
_STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be been being it its this that these those as at by with from "
    "what why how when which who whom whose does do did can could should would will shall may might must about into "
    "than then there their they them you your we our i not no so if but also such any each per via vs between "
    "explain describe define compare give list identify outline summarise summarize state say tell provide".split()
)


# --------------------------------------------------------------------------------------
# Text utilities
# --------------------------------------------------------------------------------------
def normalize(text: str) -> str:
    """Lowercase, straighten typography, drop relevance tags and collapse whitespace; used only for matching."""
    text = RELEVANCE_TAG.sub("", unicodedata.normalize("NFKC", text))
    for old, new in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2013", "-"), ("\u2014", "-")):
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip().lower()


def words(text: str) -> list[str]:
    """Lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def content_tokens(text: str) -> set[str]:
    """Tokens that carry meaning (question words and instruction verbs removed)."""
    return {w for w in words(text) if w not in _STOPWORDS and len(w) > 1}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences, keeping abbreviations like 'e.g.' and 'etc.' intact."""
    pieces, start = [], 0
    for match in re.finditer(r"[.!?]+[\"'\u201d\u2019)\]]*\s+", text):
        nxt = text[match.end():match.end() + 1]
        if not nxt or not (nxt.isupper() or nxt.isdigit() or nxt in "\"'\u201c\u2018([#"):
            continue
        previous = re.search(r"([A-Za-z]+(?:\.[A-Za-z]+)*)\.$", text[start:match.start() + 1])
        if previous and (previous.group(1).lower() in _ABBREVIATIONS or len(previous.group(1)) == 1):
            continue  # abbreviation such as 'e.g.' or a single-letter initial such as 'C.' in 'Robert C. Martin'
        if re.fullmatch(r"\d{1,3}\.", text[start:match.start() + 1].strip()):
            continue  # a list number such as '1.' belongs to the item that follows
        pieces.append(text[start:match.end()].strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces


# --------------------------------------------------------------------------------------
# Corpus index
# --------------------------------------------------------------------------------------
@dataclass
class Unit:
    """One heading, paragraph or bullet of a corpus document."""

    doc_id: str
    index: int
    kind: str  # "heading", "paragraph" or "bullet"
    level: int  # heading level or bullet nesting depth
    text: str
    page: int
    section: str  # nearest preceding heading
    sentences: list[str] = field(default_factory=list)


class Corpus:
    """Parsed view of the cleaned `.txt` files with page and section for every unit."""

    def __init__(self, corpus_dir: Path):
        self.units: dict[str, list[Unit]] = {}
        self.fulltext: dict[str, str] = {}
        for path in sorted(Path(corpus_dir).glob("*.txt")):
            self.units[path.stem] = self._parse(path.stem, path.read_text(encoding="utf-8"))
            self.fulltext[path.stem] = normalize(" ".join(u.text for u in self.units[path.stem]))
        if not self.units:
            raise FileNotFoundError(f"No corpus files in {corpus_dir}")

    @staticmethod
    def _parse(doc_id: str, text: str) -> list[Unit]:
        body = text.split(HEADER_RULE, 1)[-1]
        units: list[Unit] = []
        page, section, page_break_pending = 1, "", False

        def add(kind: str, level: int, content: str) -> None:
            nonlocal section
            if kind == "heading":
                section = content
            unit = Unit(doc_id, len(units), kind, level, content.strip(), page, section)
            units.append(unit)

        for block in re.split(r"\n\s*\n", body):
            block = block.strip("\n")
            if not block.strip():
                continue
            marker = PAGE_MARKER.match(block.strip())
            if marker:
                page, page_break_pending = int(marker.group(1)), True
                continue
            paragraph: list[str] = []
            for line in block.split("\n"):
                bullet = BULLET_LINE.match(line)
                if line.startswith("#"):
                    if paragraph:
                        add("paragraph", 0, " ".join(paragraph))
                        paragraph = []
                    level = len(line) - len(line.lstrip("#"))
                    add("heading", level, line.lstrip("#").strip())
                elif bullet:
                    if paragraph:
                        add("paragraph", 0, " ".join(paragraph))
                        paragraph = []
                    add("bullet", len(bullet.group(1)) // 2, bullet.group(2).strip())
                else:
                    paragraph.append(line.strip())
            if paragraph:
                content = " ".join(paragraph)
                previous = units[-1] if units else None
                # A paragraph the page break cut in the middle continues in text that does not start a new sentence.
                continues = (
                    page_break_pending and previous is not None and previous.kind in ("paragraph", "bullet")
                    and not content[:1].isupper() and not content[:1].isdigit()
                    and previous.text.rstrip()[-1:] not in _TERMINAL
                )
                if continues:
                    glue = "" if previous.text.endswith("-") else " "
                    previous.text = f"{previous.text}{glue}{content}"
                else:
                    add("paragraph", 0, content)
            page_break_pending = False
        for unit in units:
            unit.sentences = split_sentences(unit.text) if unit.kind != "heading" else [unit.text]
        return units

    def resolve_doc(self, key: str) -> str:
        """Accept a full id or a unique prefix such as '02'."""
        matches = [doc for doc in self.units if doc == key or doc.startswith(key)]
        if len(matches) != 1:
            raise KeyError(f"Document key {key!r} matches {matches}")
        return matches[0]


# --------------------------------------------------------------------------------------
# Specifications and extraction
# --------------------------------------------------------------------------------------
@dataclass
class Part:
    """One passage of a response: where it starts and how much to take."""

    doc: str
    anchor: str
    under: str | None = None  # restrict to units whose section heading starts with this text
    n: int | str = 1  # number of sentences, or "rest" for the remainder of the unit
    bullets: int | None = None  # take this many consecutive bullet units instead of sentences
    label: str | None = None
    strip_prefix: str | None = None  # remove this exact leading tag such as '(Design pattern) ' from the passage
    as_bullet: bool = False  # render a sentence passage as one '- ' list item
    join: str = "new"  # "new" = own paragraph, "same" = continue the previous paragraph, "line" = next line


@dataclass
class PairSpec:
    """Specification of one instruction-response pair."""

    id: str
    area: str
    category: str
    complexity: str
    concept: str
    instruction: str
    parts: list[Part]


@dataclass
class Extracted:
    text: str
    doc_id: str
    page: int
    section: str
    anchor_text: str
    sentences: list[str]


def load_specs(spec_dir: Path) -> list[PairSpec]:
    """Load every `*.json` specification file in `spec_dir` (sorted by name) and check the schema."""
    specs: list[PairSpec] = []
    for path in sorted(Path(spec_dir).glob("*.json")):
        for raw in json.loads(path.read_text(encoding="utf-8")):
            parts = [Part(**part) for part in raw.pop("parts")]
            specs.append(PairSpec(parts=parts, **raw))
    ids = [s.id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate spec ids: {[i for i, c in Counter(ids).items() if c > 1]}")
    for spec in specs:
        if spec.area not in AREAS:
            raise ValueError(f"{spec.id}: unknown area {spec.area!r}")
        if spec.category not in CATEGORIES:
            raise ValueError(f"{spec.id}: unknown category {spec.category!r}")
        if spec.complexity not in COMPLEXITY_LEVELS:
            raise ValueError(f"{spec.id}: unknown complexity {spec.complexity!r}")
    return specs


def _find_unit(corpus: Corpus, part: Part, doc_id: str) -> tuple[Unit, int]:
    """Locate the unique sentence that starts with the anchor; returns (unit, sentence index)."""
    anchor = normalize(part.anchor).lstrip("\"'([ ")
    scope = normalize(part.under) if part.under else None
    hits = []
    for unit in corpus.units[doc_id]:
        if unit.kind == "heading":
            continue
        if scope and not normalize(unit.section).startswith(scope):
            continue
        for index, sentence in enumerate(unit.sentences):
            if normalize(sentence).lstrip("\"'([ ").startswith(anchor):
                hits.append((unit, index))
                break
    if len(hits) != 1:
        where = [f"p{u.page} {u.section[:40]!r}" for u, _ in hits]
        raise LookupError(f"Anchor {part.anchor!r} in {doc_id} matched {len(hits)} units {where}")
    return hits[0]


def _clean(text: str) -> str:
    """Remove exam-relevance tags from an extracted passage and tidy the spacing they leave behind."""
    return re.sub(r"[ \t]+", " ", RELEVANCE_TAG.sub("", text)).strip()


def extract_part(corpus: Corpus, part: Part) -> Extracted:
    """Pull the passage a part points at, verbatim, from the corpus."""
    doc_id = corpus.resolve_doc(part.doc)
    unit, index = _find_unit(corpus, part, doc_id)
    if part.bullets:
        run = []
        for follower in corpus.units[doc_id][unit.index:]:
            if follower.kind != "bullet":
                break
            run.append(follower)
            if len(run) == part.bullets:
                break
        if len(run) < part.bullets:
            raise LookupError(f"Only {len(run)} consecutive bullets after {part.anchor!r}")
        lines = [f"{'  ' * (b.level - run[0].level)}- {_clean(b.text)}" for b in run]
        return Extracted("\n".join(lines), doc_id, unit.page, unit.section, part.anchor, [_clean(b.text) for b in run])
    take = unit.sentences[index:] if part.n == "rest" else unit.sentences[index:index + int(part.n)]
    text = _clean(" ".join(take))
    if part.strip_prefix:
        if not text.startswith(part.strip_prefix):
            raise LookupError(f"Passage for {part.anchor!r} does not start with {part.strip_prefix!r}")
        text = text[len(part.strip_prefix):].lstrip()
    return Extracted(text, doc_id, unit.page, unit.section, part.anchor, [_clean(s) for s in take])


@dataclass
class Record:
    """A built pair with the metadata needed for traceability (kept out of the JSONL files)."""

    id: str
    area: str
    category: str
    complexity: str
    concept: str
    instruction: str
    response: str
    sources: list[dict]
    passages: list[str]  # verbatim extracted text, one entry per part (without labels)
    sentences: list[str]
    labels: list[str] = field(default_factory=list)  # the only words the builder adds: concept names before a passage

    def row(self) -> dict:
        """The exact two-field JSONL row."""
        return {"instruction": self.instruction, "response": self.response}


def build_record(corpus: Corpus, spec: PairSpec) -> Record:
    """Assemble one response from the verbatim passages named by a spec."""
    blocks, passages, sources, sentences, labels = [], [], [], [], []
    for part in spec.parts:
        got = extract_part(corpus, part)
        passages.append(got.text)
        sentences.extend(got.sentences)
        if part.label:
            labels.append(part.label)
        sources.append({"doc_id": got.doc_id, "page": got.page, "section": got.section, "anchor": got.anchor_text})
        if part.bullets:
            piece = f"{part.label}:\n{got.text}" if part.label else got.text
        else:
            body = f"- {got.text}" if part.as_bullet else got.text
            piece = f"{part.label}: {body}" if part.label else body
        if part.join == "same" and blocks:
            blocks[-1] = f"{blocks[-1]} {piece}"
        elif part.join == "line" and blocks:
            blocks[-1] = f"{blocks[-1]}\n{piece}"
        else:
            blocks.append(piece)
    return Record(spec.id, spec.area, spec.category, spec.complexity, spec.concept, spec.instruction.strip(),
                  "\n\n".join(blocks).strip(), sources, passages, sentences, labels)


def build_records(corpus: Corpus, specs: list[PairSpec]) -> tuple[list[Record], list[dict]]:
    """Build every spec; specs whose anchors cannot be resolved are reported, never silently dropped."""
    records, failures = [], []
    for spec in specs:
        try:
            records.append(build_record(corpus, spec))
        except (LookupError, KeyError) as exc:
            failures.append({"id": spec.id, "error": str(exc)})
    return records, failures


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
DANGLING_REFERENCE = re.compile(
    r"\b(?:see also|also see|refer to)\s+(?!\[)|\bsee (?:figure|table|section|the)\b|\b(?:figure|table|section) \d",
    re.IGNORECASE,
)
MOJIBAKE = re.compile(r"[\u00c3\u0393\u2500-\u257f\ue000-\uf8ff]")


def quality_issues(record: Record, min_words: int = 15, max_words: int = 260) -> list[str]:
    """Problems that make a pair unsuitable for fine-tuning."""
    issues = []
    n_words = len(record.response.split())
    if not record.instruction.strip() or not record.response.strip():
        return ["missing instruction or response"]
    if n_words < min_words:
        issues.append(f"response too short ({n_words} words)")
    if n_words > max_words:
        issues.append(f"response too long ({n_words} words)")
    last_line = record.response.rstrip().splitlines()[-1].lstrip()
    if record.response.rstrip()[-1:] not in ".!?)\"'\u201d]" and not last_line.startswith("- "):
        issues.append("response does not end with sentence punctuation")
    if record.response[:1].islower() and not re.match(r"^[^\n:]{1,70}:", record.response):
        issues.append("response starts mid-sentence")
    if "[Page" in record.response or re.search(r"^#{1,3} ", record.response, re.MULTILINE):
        issues.append("page marker or heading markup leaked into the response")
    if DANGLING_REFERENCE.search(record.response):
        issues.append("response points at a figure, table, section or 'see also' that is not included")
    if re.search(r"https?://|www\.", record.response):
        issues.append("response contains a URL")
    if MOJIBAKE.search(record.response) or MOJIBAKE.search(record.instruction):
        issues.append("encoding artefact")
    if not record.instruction.rstrip().endswith(("?", ".")):
        issues.append("instruction does not end with '?' or '.'")
    seen = Counter(normalize(s) for s in record.sentences)
    if any(count > 1 for count in seen.values()):
        issues.append("a sentence is repeated inside the response")
    return issues


def grounding_report(record: Record, corpus: Corpus) -> dict:
    """Check, independently of the builder, that the response text comes from the cited corpus passages."""
    problems = []
    verbatim = 0
    for passage, source in zip(record.passages, record.sources):
        reference = corpus.fulltext[source["doc_id"]]
        pieces = [re.sub(r"^- ", "", line.strip()) for line in passage.split("\n")]
        for piece in pieces:
            if normalize(piece) in reference:
                verbatim += 1
            else:
                problems.append(f"not found verbatim in {source['doc_id']}: {piece[:60]!r}")
    instruction_norm = normalize(record.instruction)
    section_text = " ".join(normalize(s["section"]) for s in record.sources)
    response_text = record.response
    for label in record.labels:  # added words must name a concept from the question or the cited section
        if normalize(label) not in instruction_norm and normalize(label) not in section_text:
            problems.append(f"label {label!r} is not in the question or the cited section")
        response_text = response_text.replace(f"{label}:", "", 1)
    source_vocabulary: set[str] = set()
    for source in record.sources:
        source_vocabulary |= set(words(corpus.fulltext[source["doc_id"]]))
    unsupported = [w for w in words(response_text) if w not in source_vocabulary]
    if unsupported:
        problems.append(f"words absent from the cited documents: {unsupported[:5]}")
    return {"id": record.id, "grounded": not problems, "verbatim_pieces": verbatim, "problems": problems}


def relevance_report(record: Record) -> dict:
    """Does the answer address the question? Concept tokens must appear in the response or its source section."""

    def stem(token: str) -> str:
        return token[:-1] if len(token) > 3 and token.endswith("s") else token

    concept_tokens = {stem(t) for t in content_tokens(record.concept)}
    haystack = {stem(t) for t in words(record.response)} | {stem(t) for t in words(" ".join(s["section"] for s in record.sources))}
    concept_hit = bool(concept_tokens) and len(concept_tokens & haystack) / len(concept_tokens) >= 0.5
    question_tokens = {stem(t) for t in content_tokens(record.instruction)}
    overlap = len(question_tokens & haystack) / len(question_tokens) if question_tokens else 0.0
    return {"id": record.id, "concept_in_answer_or_section": concept_hit, "question_term_coverage": round(overlap, 2)}


def question_similarity(a: str, b: str) -> float:
    """Content-word Jaccard of two questions, or the fuzzy token-sort ratio when that is >= 0.9 (rewordings)."""
    token_score = jaccard(content_tokens(a), content_tokens(b))
    fuzzy_score = fuzz.token_sort_ratio(normalize(a), normalize(b)) / 100
    return max(token_score, fuzzy_score if fuzzy_score >= 0.9 else 0.0)


def answer_overlap(a: Record, b: Record) -> float:
    """How much of one response is contained verbatim in the other (the larger of the two directions).

    Containment is tested on normalised text, so a sentence that appears inside a longer bullet of the other
    response still counts. Very short sentences (under 5 words) are ignored unless nothing else is left.
    """

    def contained(source: Record, target: Record) -> float:
        pieces = [normalize(s) for s in source.sentences]
        pieces = [p for p in pieces if len(p.split()) >= 5] or pieces
        text = normalize(target.response)
        return sum(1 for p in pieces if p and p in text) / len(pieces) if pieces else 0.0

    return max(contained(a, b), contained(b, a))


def remove_duplicate_questions(
    records: list[Record], near_question: float = 0.85, related_question: float = 0.6, related_answer: float = 0.6
) -> tuple[list[Record], list[dict], list[dict]]:
    """Drop exact and near-duplicate questions; also drop a repeat when a similar question has the same answer.

    Returns (kept, removed, closest) where `closest` lists the most similar surviving pairs as evidence.
    """
    kept: list[Record] = []
    removed: list[dict] = []
    for record in records:
        verdict = None
        for other in kept:
            sim = question_similarity(record.instruction, other.instruction)
            if normalize(record.instruction) == normalize(other.instruction):
                verdict = ("exact duplicate question", other, 1.0)
            elif sim >= near_question:
                verdict = ("near-duplicate question", other, sim)
            elif sim >= related_question and answer_overlap(record, other) >= related_answer:
                verdict = ("similar question with the same answer", other, sim)
            if verdict:
                break
        if verdict:
            removed.append({"id": record.id, "kept_id": verdict[1].id, "reason": verdict[0],
                            "similarity": round(verdict[2], 3), "instruction": record.instruction})
        else:
            kept.append(record)
    pairs = []
    for i, a in enumerate(kept):
        for b in kept[i + 1:]:
            pairs.append((question_similarity(a.instruction, b.instruction), a, b))
    pairs.sort(key=lambda item: -item[0])
    closest = [{"similarity": round(s, 3), "first": a.id, "second": b.id,
                "first_question": a.instruction, "second_question": b.instruction} for s, a, b in pairs[:5]]
    return kept, removed, closest


def contradiction_review(records: list[Record]) -> list[dict]:
    """Group records by shared concept for review: only records about the same concept can contradict."""
    groups: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        groups[normalize(record.concept)].append(record)
    return [
        {"concept": group[0].concept, "records": [r.id for r in group],
         "documents": sorted({s["doc_id"][:2] for r in group for s in r.sources})}
        for group in groups.values() if len(group) > 1
    ]


# --------------------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------------------
def _groups(records: list[Record], related_question: float, related_answer: float) -> list[list[Record]]:
    """Connect records whose questions are similar or whose answers share sentences (union-find)."""
    parent = list(range(len(records)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(records):
        for j in range(i + 1, len(records)):
            b = records[j]
            if (question_similarity(a.instruction, b.instruction) >= related_question
                    or answer_overlap(a, b) >= related_answer):
                parent[find(i)] = find(j)
    clusters: dict[int, list[Record]] = defaultdict(list)
    for index, record in enumerate(records):
        clusters[find(index)].append(record)
    return list(clusters.values())


def split_dataset(
    records: list[Record], eval_fraction: float = 0.2, seed: int = 42,
    related_question: float = 0.6, related_answer: float = 0.5,
) -> tuple[list[Record], list[Record], dict]:
    """80/20 split with a fixed seed, stratified by knowledge area, keeping related records together.

    Records whose questions are similar, or whose answers share sentences, form a group and always land
    on the same side, so no equivalent question and no shared answer sentence crosses the train/eval boundary.
    """
    rng = random.Random(seed)
    groups = _groups(sorted(records, key=lambda r: r.id), related_question, related_answer)
    by_area: dict[str, list[list[Record]]] = defaultdict(list)
    for group in groups:
        by_area[Counter(r.area for r in group).most_common(1)[0][0]].append(group)
    eval_ids: set[str] = set()
    total_target = round(len(records) * eval_fraction)
    area_targets = {area: len(records_) for area, records_ in
                    ((a, [r for r in records if r.area == a]) for a in by_area)}
    for area in sorted(by_area):
        target = round(area_targets[area] * eval_fraction)
        shuffled = sorted(by_area[area], key=lambda g: g[0].id)
        rng.shuffle(shuffled)
        taken = 0
        for group in shuffled:  # whole groups only; prefer groups that do not overshoot the area target
            if taken >= target:
                break
            if taken + len(group) <= target + 1:
                eval_ids.update(r.id for r in group)
                taken += len(group)
    eval_set = [r for r in sorted(records, key=lambda r: r.id) if r.id in eval_ids]
    train_set = [r for r in sorted(records, key=lambda r: r.id) if r.id not in eval_ids]
    rng.shuffle(train_set)
    rng.shuffle(eval_set)
    info = {
        "seed": seed, "eval_fraction_requested": eval_fraction, "target_eval_total": total_target,
        "groups": len(groups), "largest_group": max(len(g) for g in groups),
        "group_size_counts": dict(Counter(len(g) for g in groups)),
    }
    return train_set, eval_set, info


def cross_split_check(train: list[Record], eval_: list[Record], threshold: float = 0.6) -> dict:
    """Largest question similarity and answer overlap between any train/eval pair, plus exact repeats."""
    best_q, best_a, pair_q, pair_a = 0.0, 0.0, None, None
    train_questions = {normalize(r.instruction) for r in train}
    exact = [r.id for r in eval_ if normalize(r.instruction) in train_questions]
    for e in eval_:
        for t in train:
            q = question_similarity(e.instruction, t.instruction)
            a = answer_overlap(e, t)
            if q > best_q:
                best_q, pair_q = q, (e.id, t.id)
            if a > best_a:
                best_a, pair_a = a, (e.id, t.id)
    return {
        "exact_duplicate_questions_across_splits": exact,
        "max_question_similarity": round(best_q, 3), "max_question_similarity_pair": pair_q,
        "max_answer_sentence_overlap": round(best_a, 3), "max_answer_overlap_pair": pair_a,
        "passes": not exact and best_q < threshold and best_a < 0.5,
    }


# --------------------------------------------------------------------------------------
# Files and statistics
# --------------------------------------------------------------------------------------
def instruction_hash(instruction: str) -> str:
    """Short stable key that links a JSONL row to its metadata row."""
    return hashlib.sha1(normalize(instruction).encode("utf-8")).hexdigest()[:12]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write one JSON object per line (UTF-8, no ASCII escaping)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_jsonl(path: Path) -> dict:
    """Re-read a JSONL file and check syntax, exact keys and missing values line by line."""
    problems, count = [], 0
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            problems.append(f"line {number}: blank line")
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"line {number}: invalid JSON ({exc.msg})")
            continue
        count += 1
        if set(row) != {"instruction", "response"}:
            problems.append(f"line {number}: keys are {sorted(row)}")
        elif not all(isinstance(row[k], str) and row[k].strip() for k in row):
            problems.append(f"line {number}: empty or non-string value")
    return {"file": Path(path).name, "rows": count, "valid": not problems, "problems": problems[:5]}


def token_statistics(records: list[Record], tokenizer, render_prompt) -> list[dict]:
    """Per-record token counts in the exact format used for training (chat template, no system prompt)."""
    rows = []
    for record in records:
        prompt = render_prompt(tokenizer, record.instruction)
        completion = record.response + tokenizer.eos_token
        prompt_tokens = len(tokenizer(prompt, add_special_tokens=False).input_ids)
        completion_tokens = len(tokenizer(completion, add_special_tokens=False).input_ids)
        rows.append({
            "id": record.id,
            "instruction_tokens": len(tokenizer(record.instruction, add_special_tokens=False).input_ids),
            "prompt_tokens": prompt_tokens,
            "response_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "response_words": len(record.response.split()),
            "response_chars": len(record.response),
        })
    return rows


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0-100)."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))]


def length_summary(rows: list[dict]) -> dict:
    """Mean, median, percentiles and maximum for the token and word counts."""
    summary = {}
    for key in ("response_words", "response_chars", "instruction_tokens", "response_tokens", "total_tokens"):
        values = [r[key] for r in rows]
        summary[key] = {"mean": round(statistics.mean(values), 1), "median": statistics.median(values),
                        "p95": percentile(values, 95), "max": max(values), "min": min(values)}
    return summary


# --------------------------------------------------------------------------------------
# Evaluation-prompt overlap (Part B3 must stay a fair test)
# --------------------------------------------------------------------------------------
EVAL_TOPIC_KEYWORDS = {
    "P1": ("dependency inversion",),
    "P2": ("factory", "strategy"),
    "P3": ("high-level", "low-level", "dependency inversion"),
}


def eval_prompt_overlap(records: list[Record], eval_prompts, wording_threshold: float = 0.5) -> dict:
    """Compare training questions with the three Part B3 prompts.

    Wording overlap (a near-copy of an evaluation prompt) is not allowed. Topic overlap (a record about the
    same concept) is unavoidable when the corpus covers the topic, so it is reported per record instead.
    """
    closest, topic = [], defaultdict(list)
    for record in records:
        best = max(((question_similarity(record.instruction, p.text), p.prompt_id) for p in eval_prompts))
        closest.append((best[0], best[1], record.id))
        haystack = normalize(f"{record.instruction} {record.concept}")
        for prompt_id, keywords in EVAL_TOPIC_KEYWORDS.items():
            if any(keyword in haystack for keyword in keywords):
                topic[prompt_id].append(record.id)
    closest.sort(reverse=True)
    return {
        "max_wording_similarity": round(closest[0][0], 3),
        "max_wording_similarity_pair": {"record": closest[0][2], "eval_prompt": closest[0][1]},
        "records_above_threshold": [c[2] for c in closest if c[0] >= wording_threshold],
        "topic_overlap": {k: sorted(v) for k, v in topic.items()},
        "passes": closest[0][0] < wording_threshold,
    }


# --------------------------------------------------------------------------------------
# End-to-end pipeline
# --------------------------------------------------------------------------------------
@dataclass
class DatasetResult:
    """Everything the notebook reports about the dataset."""

    records: list[Record]  # final, after all filters
    train: list[Record]
    eval: list[Record]
    steps: list[dict]  # counts after each validation step
    failures: list[dict]
    removed: list[dict]
    rejected: list[dict]
    closest_questions: list[dict]
    contradiction_groups: list[dict]
    split_info: dict
    cross_split: dict
    eval_overlap: dict
    token_rows: list[dict]


def run_dataset_pipeline(
    corpus: Corpus, specs: list[PairSpec], tokenizer, render_prompt, eval_prompts, seed: int = 42
) -> DatasetResult:
    """Build, validate, deduplicate and split the dataset; every removal is recorded, none is silent."""
    steps = [{"step": "specifications", "kept": len(specs), "removed": 0}]
    records, failures = build_records(corpus, specs)
    steps.append({"step": "built from corpus (anchors resolved)", "kept": len(records), "removed": len(failures)})

    rejected: list[dict] = []

    def keep(label: str, predicate) -> None:
        nonlocal records
        survivors = []
        for record in records:
            reason = predicate(record)
            if reason:
                rejected.append({"id": record.id, "step": label, "reason": reason, "instruction": record.instruction})
            else:
                survivors.append(record)
        steps.append({"step": label, "kept": len(survivors), "removed": len(records) - len(survivors)})
        records = survivors

    keep("no missing or empty values, quality rules pass",
         lambda r: "; ".join(quality_issues(r)) or None)
    keep("response grounded verbatim in the corpus",
         lambda r: "; ".join(grounding_report(r, corpus)["problems"]) or None)
    keep("answer relevant to the question",
         lambda r: None if relevance_report(r)["concept_in_answer_or_section"] else "concept not found in the answer")
    records, removed, closest = remove_duplicate_questions(records)
    steps.append({"step": "exact and near-duplicate questions removed", "kept": len(records), "removed": len(removed)})

    overlap = eval_prompt_overlap(records, eval_prompts)
    keep("question not a near-copy of a Part B3 evaluation prompt",
         lambda r: "wording too close to an evaluation prompt" if r.id in overlap["records_above_threshold"] else None)
    train, eval_, split_info = split_dataset(records, seed=seed)
    cross = cross_split_check(train, eval_)
    token_rows = token_statistics(records, tokenizer, render_prompt)
    return DatasetResult(records, train, eval_, steps, failures, removed, rejected, closest,
                         contradiction_review(records), split_info, cross, overlap, token_rows)


def save_dataset(result: DatasetResult, directory: Path, files: dict[str, Path]) -> dict:
    """Write the three JSONL files (exactly `instruction` and `response`) and a metadata file linking rows to sources.

    `files` keys: all, train, eval, metadata. Returns the JSONL validation report for the three data files.
    """
    ordered = sorted(result.records, key=lambda r: r.id)
    write_jsonl(files["all"], [r.row() for r in ordered])
    write_jsonl(files["train"], [r.row() for r in result.train])
    write_jsonl(files["eval"], [r.row() for r in result.eval])
    split_of = {r.id: "train" for r in result.train} | {r.id: "eval" for r in result.eval}
    tokens = {row["id"]: row for row in result.token_rows}
    overlap = {pid: ids for pid, ids in result.eval_overlap["topic_overlap"].items()}
    write_jsonl(files["metadata"], [
        {
            "key": instruction_hash(r.instruction), "id": r.id, "split": split_of[r.id], "area": r.area,
            "category": r.category, "complexity": r.complexity, "concept": r.concept,
            "sources": r.sources, "labels_added": r.labels,
            "total_tokens": tokens[r.id]["total_tokens"],
            "topic_overlaps_eval_prompt": sorted(pid for pid, ids in overlap.items() if r.id in ids),
        }
        for r in ordered
    ])
    return {name: validate_jsonl(files[name]) for name in ("all", "train", "eval")}


def validator_self_test(result: DatasetResult, corpus: Corpus) -> list[dict]:
    """Feed deliberately damaged copies of real records to each validator and report whether it notices.

    The pipeline removed nothing from the real data, so this is the evidence that the checks can fail.
    """
    import tempfile
    from dataclasses import replace

    base = result.records[0]
    other = next(r for r in result.records if r.area != base.area)
    first_words = base.response.split()
    rows = []

    def add(defect: str, check: str, detected: bool) -> None:
        rows.append({"defect": defect, "check": check, "detected": bool(detected)})

    add("empty response", "quality_issues", quality_issues(replace(base, response="")))
    add("response cut off mid-sentence", "quality_issues",
        quality_issues(replace(base, response=" ".join(first_words[:25]).rstrip(".!?)"))))
    add("page marker leaked into response", "quality_issues",
        quality_issues(replace(base, response=base.response + " [Page 12]")))
    add("response with a URL", "quality_issues",
        quality_issues(replace(base, response=base.response + " See https://example.org for details.")))
    add("passage altered so it is no longer verbatim in the corpus", "grounding_report",
        not grounding_report(
            replace(base, passages=base.passages[:-1] + [base.passages[-1] + " Quantum blockchain microservices guarantee perfect maintainability."]),
            corpus)["grounded"])
    add("answer with words that are not in the cited documents", "grounding_report",
        not grounding_report(replace(base, response=base.response + " Quantum blockchain microservices guarantee perfect maintainability."), corpus)["grounded"])
    add("answer belonging to a different topic", "relevance_report",
        not relevance_report(replace(base, response=other.response, sources=other.sources))["concept_in_answer_or_section"])
    twin = replace(base, id="TEST-EXACT")
    add("exact duplicate question", "remove_duplicate_questions",
        len(remove_duplicate_questions([base, twin])[1]) == 1)
    reworded = replace(base, id="TEST-NEAR", instruction="Please " + base.instruction[0].lower() + base.instruction[1:])
    add("reworded duplicate question", "remove_duplicate_questions",
        len(remove_duplicate_questions([base, reworded])[1]) == 1)
    leaked = replace(result.eval[0], id="TEST-LEAK")
    add("eval question also present in train", "cross_split_check",
        not cross_split_check(result.train + [leaked], result.eval)["passes"])

    with tempfile.TemporaryDirectory() as folder:
        for defect, payload in (
            ("invalid JSON line", '{"instruction": "a", "response": \n'),
            ("missing response key", '{"instruction": "a"}\n'),
            ("empty value", '{"instruction": "a", "response": "  "}\n'),
            ("extra key", '{"instruction": "a", "response": "b", "id": 1}\n'),
        ):
            path = Path(folder) / "bad.jsonl"
            path.write_text(payload, encoding="utf-8")
            add(defect, "validate_jsonl", not validate_jsonl(path)["valid"])
    return rows
