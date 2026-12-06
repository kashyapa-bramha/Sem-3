"""Natural-language understanding: preprocessing, entity extraction and intent classification.

Deliberately rule-based (regex + fuzzy token matching): deterministic, testable and fast, and the
domain vocabulary is small and closed. An LLM front-end is planned as a Phase II option.
"""
from __future__ import annotations

import difflib
import re
from collections import defaultdict
from datetime import date

from .dateparse import MONTHS, WEEKDAYS, extract_date
from .models import Entities, NLUResult

_STOP = {
    "the", "and", "for", "can", "you", "are", "was", "have", "has", "with", "that", "this", "what", "which",
    "when", "where", "how", "our", "any", "all", "from", "does", "will", "its", "into", "about", "need",
    "want", "yes", "not", "but", "also", "please", "show", "list", "book", "check", "there", "here",
}
_WEAK = {"old", "city", "grand", "central", "main", "new"}

PERMIT_PATTERNS = [
    ("FILMING_PERMIT", r"film(?:ing)?\s+(?:permit|permission|licen[cs]e)|shoot(?:ing)?\s+permit|municipal\s+permit"),
    ("OWNER_CONSENT", r"owner(?:'s)?\s+(?:consent|permission|approval)|landlord|property\s+owner"),
    ("HERITAGE_APPROVAL", r"heritage\s+(?:approval|clearance|permit|permission|consent)"),
    ("ROAD_CLOSURE", r"road\s+closure|street\s+closure|traffic\s+(?:permit|diversion)"),
    ("POLICE_NOC", r"police\s+(?:noc|clearance|permission|approval|permit)"),
    ("PARKS_DEPT_CONSENT", r"parks?(?:\s+dep\w*)?\s+(?:consent|approval|permit|permission)"),
    ("COASTAL_CLEARANCE", r"coastal\s+(?:clearance|zone|permit|approval)"),
    ("RAILWAY_NOC", r"railway\s+(?:noc|clearance|permit|permission|approval)"),
    ("FIRE_SAFETY", r"fire\s+(?:safety|noc|clearance|certificate)"),
    ("DRONE_PERMIT", r"drone\s+(?:permit|permission|clearance|licen[cs]e)"),
    ("NIGHT_SHOOT_PERMIT", r"night\s+(?:shoot|shooting|filming)\s+(?:permit|permission|clearance)|night\s+permit"),
]
_PERMIT_RE = [(k, re.compile(p, re.I)) for k, p in PERMIT_PATTERNS]
_ALL_PERMITS_RE = re.compile(r"\b(all|every|everything|missing|outstanding|remaining|required|needed)\b", re.I)

_FLAG_PATTERNS = {
    "night": r"night\s+shoot\w*|night\s+(?:scene|filming|work)\w*|at\s+night|overnight|after\s+dark|night\s+time|nighttime|night",
    "drone": r"drones?|aerial",
    "pyro": r"pyro\w*|fireworks?|explosions?|open\s+flames?|fire\s+stunts?|flame\s+effects?",
}
_FLAG_RE = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in _FLAG_PATTERNS.items()}
_NEGATION = re.compile(r"\b(no|without|not|never|won't|don't|dont)\b[^.?!]{0,20}$", re.I)

_CREW_RE = [
    re.compile(r"(-?\d{1,6})\s*(?:\+\s*)?(?:crew|people|persons|members|staff|pax|crew\s+members|cast\s+and\s+crew)\b", re.I),
    re.compile(r"\bcrew\s*(?:size\s*)?(?:of|is|:|=)?\s*(-?\d{1,6})\b", re.I),
]
_BARE_NUM_RE = re.compile(r"^\s*#?(-?\d{1,6})\s*(?:people|crew|persons|members|pax)?\s*[.!]?\s*$", re.I)
_BOOKING_ID_RE = re.compile(r"(?:booking|reservation)\s*(?:id|no\.?|number)?\s*#?\s*(\d+)|#\s*(\d+)", re.I)
_ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "last": -1}
_TYPE_WORDS = {
    "warehouse": r"warehouses?", "heritage": r"heritage|fort|monument", "street": r"streets?|roads?",
    "park": r"parks?", "beach": r"beach(?:es)?|coast", "transit": r"stations?|railway|platforms?",
    "interior": r"hotels?|ballrooms?|indoor|interiors?",
}
_UNKNOWN_LOC_RES = [
    re.compile(r"\b(?:at|in|for|to)\s+(?:the\s+)?([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){0,3})"),
    re.compile(r"(?i:book|reserve|schedule|secure)\s+(?:the\s+)?([A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+){0,3})"),
]
_PRODUCTION_RES = [
    re.compile(r"[\"\u201c]([^\"\u201d]{2,50})[\"\u201d]"),
    re.compile(r"(?i:\b(?:production|film|movie|series|project|show)\s+(?:is\s+|called\s+|named\s+|titled\s+))([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,4})"),
    re.compile(r"(?i:\b(?:we're|we are|i'm|i am)\s+(?:shooting|filming|working\s+on|working\s+with|with|from)\s+(?:the\s+(?:film|movie|production|series)\s+)?)([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,4})"),
]

_NON_PLACE = set(MONTHS) | set(WEEKDAYS) | {"i", "we", "it", "monday", "today", "tomorrow"}

_CONFIRM_RE = re.compile(
    r"^(?:yes|yep|yeah|yup|y|sure|ok|okay|confirm|confirmed|proceed|go ahead|do it|please do|correct|looks good|affirmative|absolutely)"
    r"(?:[\s,.!]+(?:please|do it|go ahead|confirm|proceed|book it|submit it|apply|cancel it|that's right|thanks|thank you))*[\s.!]*$", re.I)
_DENY_RE = re.compile(
    r"^(?:no|n|nope|nah|stop|abort|never ?mind|don't|do not|dont|cancel that|cancel it|not now|negative|scrap that)"
    r"(?:[\s,.!]+(?:thanks|thank you|please|don't|do not|cancel|stop|it|that))*[\s.!]*$", re.I)

INTENT_RULES: list[tuple[str, re.Pattern]] = [
    ("RESET", re.compile(r"\b(reset|start over|start again|new (?:chat|conversation|session)|clear (?:everything|context))\b", re.I)),
    ("HELP", re.compile(r"^\s*(?:help|\?)\s*[!.?]*\s*$|\bwhat can you do\b|\bhow (?:do|does) (?:this|it) work\b|\bcapabilities\b", re.I)),
    ("OUT_OF_SCOPE", re.compile(r"\b(weather|forecast|flights?|visa|catering|lunch|actors?|casting|script|budget|salary|payroll|rent a camera|equipment rental|stocks?|jokes?|poem|news|cab|taxi|hotel room|accommodation)\b", re.I)),
    ("APPLY_PERMIT", re.compile(r"\b(apply|applying|submit|file|raise|request|initiate)\b.*\b(permits?|permission|clearance|noc|consent|approvals?|applications?)\b", re.I)),
    ("CANCEL_BOOKING", re.compile(r"\b(cancel|withdraw|drop|release)\b.*\b(bookings?|reservations?|#\s*\d+)", re.I)),
    ("LIST_BOOKINGS", re.compile(r"\b(show|list|view|display|see|get|what)\b.*\b(bookings|reservations)\b|\b(my|our|existing|current)\s+(?:bookings|reservations)\b|what (?:have we|did we|do we have) (?:booked|reserved)", re.I)),
    ("BOOK", re.compile(r"\b(book|reserve|schedule|secure|lock in|make a booking|go ahead and book)\b|\b(?:want|need|like|plan|hoping|looking)\s+to\s+(?:shoot|film|book|use|reserve)\b|\bwe(?:'ll| will)\s+(?:shoot|film)\b|\bwe(?:'re| are)\s+(?:shooting|filming)\s+(?:at|in)\b", re.I)),
    ("RESTRICTIONS", re.compile(r"\b(restrictions?|rules?|limits?|curfew|quiet hours|max(?:imum)? crew|crew limit|allowed|permitted)\b|\bcan we (?:fly|use|bring|have|do)\b.*\b(drones?|aerial|pyro\w*|fireworks?|night|smoke|flames?|stunts?)\b", re.I)),
    ("CHECK_PERMITS", re.compile(r"\b(permits?|permissions?|approvals?|approved|clearances?|noc|consents?|cleared|licen[cs]es?|paperwork)\b", re.I)),
    ("LIST_LOCATIONS", re.compile(r"\b(list|show|which|what|any|suggest|recommend|options?)\b.*\b(locations?|places|venues|sites|spots|warehouses|parks|streets|beaches|ballrooms)\b|\blocations?\s+(?:available|catalogue|catalog|list)\b", re.I)),
    ("AVAILABILITY", re.compile(r"\b(available|availability|free|vacant|booked|clash|conflict|taken|occupied)\b|\b(?:can|could|may)\s+we\s+(?:shoot|film|get|use|have)\b", re.I)),
    ("SET_PRODUCTION", re.compile(r"\b(?:we're|we are|i'm|i am)\s+(?:shooting|filming|working\s+(?:on|with)|with|from)\b|\b(?:our|my)\s+(?:production|film|movie|series|project)\b|\bproduction\s+(?:is|name|title)\b|\bregister\s+(?:a |our |my )?(?:new )?production\b", re.I)),
    ("GREET", re.compile(r"^\s*(hi|hello|hey|good\s+(?:morning|afternoon|evening)|namaste)\b", re.I)),
]


def normalise(text: str) -> str:
    """Preprocessing: unify quotes/whitespace, strip control characters."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\t\n")
    return re.sub(r"\s+", " ", text).strip()


class EntityExtractor:
    def __init__(self, locations: list[dict]):
        self.locations = locations
        self.vocab: dict[str, set[str]] = defaultdict(set)
        for loc in locations:
            for tok in re.findall(r"[a-z]+", loc["name"].lower()):
                if len(tok) >= 3 and tok not in _STOP:
                    self.vocab[tok].add(loc["id"])
            for alias in loc["aliases"]:
                for tok in re.findall(r"[a-z]+", alias.lower()):
                    if len(tok) >= 4 and tok not in _STOP and tok not in {"warehouse"}:
                        self.vocab[tok].add(loc["id"])
        self.phrases = {loc["id"]: [loc["name"].lower(), *[a.lower() for a in loc["aliases"]]] for loc in locations}

    def resolve_location(self, low: str) -> tuple[str | None, list[str]]:
        scores: dict[str, float] = defaultdict(float)
        for word in set(re.findall(r"[a-z]+", low)):
            if word in _STOP or len(word) < 3:
                continue
            if word in self.vocab:
                hits = [word]
            elif len(word) >= 5:
                hits = difflib.get_close_matches(word, list(self.vocab), n=1, cutoff=0.84)
            else:
                hits = []
            for tok in hits:
                weight = 0.3 if tok in _WEAK else 1.0
                for lid in self.vocab[tok]:
                    scores[lid] += weight
        for lid, phrases in self.phrases.items():
            if any(re.search(rf"\b{re.escape(p)}\b", low) for p in phrases):
                scores[lid] += 3.0
        eligible = {lid: s for lid, s in scores.items() if s >= 1.0}
        if not eligible:
            return None, []
        best = max(eligible.values())
        winners = [loc["id"] for loc in self.locations if eligible.get(loc["id"]) == best]
        if len(winners) == 1:
            return winners[0], []
        return None, winners

    def extract(self, text: str, today: date, productions: list[str]) -> Entities:
        ent = Entities()
        low = text.lower()

        d = extract_date(text, today)
        ent.date, ent.invalid_date = d.date, d.invalid
        masked = low
        if d.span:
            masked = low[: d.span[0]] + " " * (d.span[1] - d.span[0]) + low[d.span[1]:]

        ent.location_id, ent.location_candidates = self.resolve_location(masked)
        if not ent.location_id and not ent.location_candidates:
            for rx in _UNKNOWN_LOC_RES:
                m = rx.search(text)
                if m:
                    cand = m.group(1).strip()
                    first = cand.split()[0].lower()
                    if first in _NON_PLACE or any(cand.lower() in p.lower() for p in productions):
                        continue
                    ent.unknown_location = cand
                    break

        for title in productions:
            if re.search(rf"\b{re.escape(title.lower())}\b", low):
                ent.production_title = title
                break
        if not ent.production_title:
            for rx in _PRODUCTION_RES:
                m = rx.search(text)
                if m:
                    ent.new_production_title = m.group(1).strip(" .,'\"")
                    break

        for rx in _CREW_RE:
            m = rx.search(masked)
            if m:
                ent.crew_size = int(m.group(1))
                break
        m = _BARE_NUM_RE.match(text)
        if m:
            ent.bare_number = int(m.group(1))

        for flag, rx in _FLAG_RE.items():
            m = rx.search(low)
            if m:
                ent.flags[flag] = not _NEGATION.search(low[: m.start()])

        for ptype, rx in _PERMIT_RE:
            if rx.search(low):
                ent.permit_type = ptype
                break
        if not ent.permit_type and _ALL_PERMITS_RE.search(low):
            ent.permit_type = "ALL"

        m = _BOOKING_ID_RE.search(text)
        if m:
            ent.booking_id = int(m.group(1) or m.group(2))

        for key, pattern in _TYPE_WORDS.items():
            if re.search(rf"\b(?:{pattern})\b", low):
                ent.loc_type = key
                break

        ent.asks_crew_limit = bool(re.search(r"crew\s+(?:limit|size)|max(?:imum)?\s+crew|how many (?:people|crew)", low))
        for word, idx in _ORDINALS.items():
            if re.search(rf"\b{word}\b", low):
                ent.choice_index = idx
                break
        return ent


class NLU:
    def __init__(self, locations: list[dict]):
        self.extractor = EntityExtractor(locations)

    def parse(self, text: str, today: date, productions: list[str]) -> NLUResult:
        text = normalise(text)
        ent = self.extractor.extract(text, today, productions)

        if _CONFIRM_RE.match(text):
            return NLUResult("CONFIRM", ent, 0.95, text)
        if _DENY_RE.match(text):
            return NLUResult("DENY", ent, 0.95, text)
        for intent, rx in INTENT_RULES:
            if rx.search(text):
                return NLUResult(intent, ent, 0.9, text)
        has_info = (
            ent.location_id or ent.location_candidates or ent.date or ent.invalid_date or ent.crew_size is not None
            or ent.bare_number is not None or ent.production_title or ent.flags
            or (ent.permit_type and ent.permit_type != "ALL")
            or ent.choice_index is not None or ent.new_production_title
        )
        if has_info:
            return NLUResult("PROVIDE_INFO", ent, 0.6, text)
        return NLUResult("UNKNOWN", ent, 0.0, text)
