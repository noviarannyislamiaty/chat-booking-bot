"""Rule-based natural-language date and time parsing (English + Indonesian).

Conventions (documented in README):
* plain weekday ("friday", "jumat") / "this friday"  -> next occurrence, today included
* "next friday" / "jumat depan"                      -> that weekday in the following calendar week
* numeric dates are day-first ("23/12")
* a date that already passed this year/month rolls forward to the next one
* an hour without am/pm: 1-7 -> afternoon, 8-11 -> morning, 12 -> noon
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

WEEKDAYS = {
    "monday": 0, "mon": 0, "senin": 0,
    "tuesday": 1, "tue": 1, "tues": 1, "selasa": 1,
    "wednesday": 2, "wed": 2, "rabu": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "kamis": 3,
    "friday": 4, "fri": 4, "jumat": 4, "jum'at": 4,
    "saturday": 5, "sat": 5, "sabtu": 5,
    "sunday": 6, "sun": 6, "minggu": 6, "ahad": 6,
}

MONTHS = {
    "january": 1, "jan": 1, "januari": 1,
    "february": 2, "feb": 2, "februari": 2,
    "march": 3, "mar": 3, "maret": 3,
    "april": 4, "apr": 4,
    "may": 5, "mei": 5,
    "june": 6, "jun": 6, "juni": 6,
    "july": 7, "jul": 7, "juli": 7,
    "august": 8, "aug": 8, "agustus": 8, "agu": 8, "agt": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "oktober": 10, "okt": 10,
    "november": 11, "nov": 11, "nopember": 11,
    "december": 12, "dec": 12, "desember": 12, "des": 12,
}

_WD = "|".join(sorted(WEEKDAYS, key=len, reverse=True))
_WD_NO_MINGGU = "|".join(sorted((w for w in WEEKDAYS if w != "minggu"), key=len, reverse=True))
_MON = "|".join(sorted(MONTHS, key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th)?"


@dataclass
class ParsedDateTime:
    date: date | None = None
    time: time | None = None


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _roll_year(today: date, m: int, d: int, y: int | None) -> date | None:
    if y is not None:
        if y < 100:
            y += 2000
        return _safe_date(y, m, d)
    cand = _safe_date(today.year, m, d)
    if cand is not None and cand < today:
        cand = _safe_date(today.year + 1, m, d)
    return cand


def parse_date(text: str, today: date) -> tuple[date | None, str]:
    """Return (date, text_with_date_removed)."""
    d, span = find_date(text, today)
    if span is None:
        return None, text
    return d, text[: span[0]] + " " * (span[1] - span[0]) + text[span[1]:]


def find_date(text: str, today: date) -> tuple[date | None, tuple[int, int] | None]:
    """Return (date, (start, end) span of the matched expression)."""
    t = text.lower()

    rules: list[tuple[str, object]] = [
        (r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b",
         lambda m: _safe_date(int(m[1]), int(m[2]), int(m[3]))),
        (r"\b(\d{1,2})[/](\d{1,2})(?:[/](\d{2,4}))?\b",
         lambda m: _roll_year(today, int(m[2]), int(m[1]), int(m[3]) if m[3] else None)),
        (rf"\b(\d{{1,2}}){_ORD}\s+(?:of\s+)?({_MON})\.?(?:\s+(\d{{4}}))?\b",
         lambda m: _roll_year(today, MONTHS[m[2]], int(m[1]), int(m[3]) if m[3] else None)),
        (rf"\b({_MON})\.?\s+(\d{{1,2}}){_ORD}(?:,?\s+(\d{{4}}))?\b",
         lambda m: _roll_year(today, MONTHS[m[1]], int(m[2]), int(m[3]) if m[3] else None)),
        (r"\b(?:the\s+day\s+after\s+tomorrow|day\s+after\s+tomorrow|lusa)\b",
         lambda m: today + timedelta(days=2)),
        (r"\b(?:today|tonight|hari\s+ini)\b", lambda m: today),
        (r"\b(?:tomorrow|tmrw|tmr|besok|besoknya)\b", lambda m: today + timedelta(days=1)),
        (r"\bin\s+(\d{1,2})\s+days?\b", lambda m: today + timedelta(days=int(m[1]))),
        (r"\b(\d{1,2})\s+hari\s+lagi\b", lambda m: today + timedelta(days=int(m[1]))),
        (rf"\bnext\s+({_WD})\b", lambda m: _next_week(today, WEEKDAYS[m[1]])),
        (rf"\b(?:hari\s+)?({_WD_NO_MINGGU})\s+(?:minggu\s+)?depan\b",
         lambda m: _next_week(today, WEEKDAYS[m[1]])),
        (r"\bhari\s+minggu\s+depan\b", lambda m: _next_week(today, 6)),
        (r"\bnext\s+week\b|\bminggu\s+depan\b", lambda m: _next_week(today, 0)),
        (rf"\b(?:this\s+|on\s+|hari\s+|this\s+coming\s+)?({_WD})\b",
         lambda m: today + timedelta(days=(WEEKDAYS[m[1]] - today.weekday()) % 7)),
        (r"\b(?:on\s+)?the\s+(\d{1,2})(?:st|nd|rd|th)\b|\btanggal\s+(\d{1,2})\b",
         lambda m: _day_of_month(today, int(m[1] or m[2]))),
    ]
    for pattern, fn in rules:
        m = re.search(pattern, t)
        if m:
            d = fn(m)  # type: ignore[operator]
            if d is not None:
                return d, m.span()
    return None, None


def _next_week(today: date, weekday: int) -> date:
    start_next_week = today + timedelta(days=7 - today.weekday())
    return start_next_week + timedelta(days=weekday)


def _day_of_month(today: date, day: int) -> date | None:
    cand = _safe_date(today.year, today.month, day)
    if cand is not None and cand >= today:
        return cand
    y, m = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
    return _safe_date(y, m, day)


_PERIOD_PM = {"pm", "p.m.", "p.m", "sore", "malam", "petang", "in the afternoon", "in the evening", "afternoon", "evening"}
_PERIOD_AM = {"am", "a.m.", "a.m", "pagi", "in the morning", "morning"}


def _apply_period(hour: int, period: str | None) -> int | None:
    p = (period or "").strip().lower()
    if p in _PERIOD_PM:
        if hour < 12:
            hour += 12
    elif p in _PERIOD_AM:
        if hour == 12:
            hour = 0
    elif p == "siang":
        if hour <= 4:
            hour += 12
    elif not p:
        if 1 <= hour <= 7:
            hour += 12
    if not 0 <= hour <= 23:
        return None
    return hour


_PERIOD_RE = r"(?:(am|pm|a\.m\.?|p\.m\.?|pagi|siang|sore|malam|petang|in the morning|in the afternoon|in the evening)(?![a-z]))"


def parse_time(text: str) -> tuple[time | None, str]:
    tm, span = find_time(text)
    if span is None:
        return None, text
    return tm, text[: span[0]] + " " * (span[1] - span[0]) + text[span[1]:]


def find_time(text: str) -> tuple[time | None, tuple[int, int] | None]:
    t = text.lower()
    rules = [
        rf"\b(\d{{1,2}})[:.](\d{{2}})\s*{_PERIOD_RE}?",
        rf"\b(\d{{1,2}})\s*{_PERIOD_RE}",
        rf"(?:\bat|\bjam|\bpukul|\baround|\bsekitar|@)\s*(\d{{1,2}})\b(?![/:.]\d)\s*{_PERIOD_RE}?",
    ]
    for i, pattern in enumerate(rules):
        m = re.search(pattern, t)
        if not m:
            continue
        if i == 0:
            hour, minute, period = int(m[1]), int(m[2]), m[3]
        elif i == 1:
            hour, minute, period = int(m[1]), 0, m[2]
        else:
            hour, minute, period = int(m[1]), 0, m[2]
        if minute > 59:
            continue
        h = _apply_period(hour, period)
        if h is None:
            continue
        return time(h, minute), m.span()
    m = re.search(r"\b(?:noon|midday|tengah\s+hari)\b", t)
    if m:
        return time(12, 0), m.span()
    m = re.search(r"\bhalf\s+past\s+(\d{1,2})\b", t)
    if m:
        h = _apply_period(int(m[1]), None)
        if h is not None:
            return time(h, 30), m.span()
    return None, None


def extract_datetime(text: str, now: datetime) -> ParsedDateTime:
    d, rest = parse_date(text, now.date())
    tm, _ = parse_time(rest)
    return ParsedDateTime(d, tm)
