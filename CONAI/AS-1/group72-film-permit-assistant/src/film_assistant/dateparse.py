"""Date extraction from free text. Day-level only; time of day is out of scope for Phase I."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DMY_NUM = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b")
_DMY_NAME = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}\b\.?,?(?:\s+(\d{{4}}))?", re.I)
_MDY_NAME = re.compile(rf"\b{_MON}\b\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", re.I)
_REL_IN = re.compile(r"\bin\s+(\d{1,3})\s+(day|days|week|weeks)\b", re.I)
_WEEKDAY = re.compile(rf"\b(?:(next|this|coming)\s+)?({'|'.join(WEEKDAYS)})\b", re.I)


@dataclass
class DateResult:
    date: str | None = None
    invalid: str | None = None
    span: tuple[int, int] | None = None


def _build(day: int, month: int, year: int | None, today: date) -> date | None:
    if year is not None:
        try:
            return date(year, month, day)
        except ValueError:
            return None
    for y in range(today.year, today.year + 5):
        try:
            candidate = date(y, month, day)
        except ValueError:
            continue
        if candidate >= today:
            return candidate
    return None


def extract_date(text: str, today: date) -> DateResult:
    invalid: str | None = None

    for pattern, order in ((_ISO, "ymd"), (_DMY_NUM, "dmy")):
        m = pattern.search(text)
        if m:
            a, b, c = (int(g) for g in m.groups())
            day, month, year = (c, b, a) if order == "ymd" else (a, b, c)
            built = _build(day, month, year, today)
            if built:
                return DateResult(built.isoformat(), None, m.span())
            invalid = invalid or m.group(0)

    m = _DMY_NAME.search(text)
    if m:
        day, month = int(m.group(1)), MONTHS[m.group(2).lower()]
        year = int(m.group(3)) if m.group(3) else None
        built = _build(day, month, year, today)
        if built:
            return DateResult(built.isoformat(), None, m.span())
        invalid = invalid or m.group(0).strip()

    m = _MDY_NAME.search(text)
    if m:
        month, day = MONTHS[m.group(1).lower()], int(m.group(2))
        year = int(m.group(3)) if m.group(3) else None
        built = _build(day, month, year, today)
        if built:
            return DateResult(built.isoformat(), None, m.span())
        invalid = invalid or m.group(0).strip()

    if invalid:
        return DateResult(None, invalid, None)

    low = text.lower()
    m = re.search(r"\bday after tomorrow\b", low)
    if m:
        return DateResult((today + timedelta(days=2)).isoformat(), None, m.span())
    m = re.search(r"\btomorrow\b", low)
    if m:
        return DateResult((today + timedelta(days=1)).isoformat(), None, m.span())
    m = re.search(r"\btoday\b", low)
    if m:
        return DateResult(today.isoformat(), None, m.span())

    m = _REL_IN.search(text)
    if m:
        n = int(m.group(1)) * (7 if m.group(2).lower().startswith("week") else 1)
        return DateResult((today + timedelta(days=n)).isoformat(), None, m.span())

    m = _WEEKDAY.search(text)
    if m:
        ahead = (WEEKDAYS.index(m.group(2).lower()) - today.weekday()) % 7 or 7
        return DateResult((today + timedelta(days=ahead)).isoformat(), None, m.span())

    return DateResult()
