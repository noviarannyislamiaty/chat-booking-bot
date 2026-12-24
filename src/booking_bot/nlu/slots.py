"""Slot extraction: service, stylist, date, time and option numbers."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time

from ..config import ANY_STYLIST, SERVICES, STYLISTS
from .dates import extract_datetime, find_date, find_time

_ANY_PATTERNS = re.compile(
    r"\b(any(one|body)?|no preference|doesn'?t matter|don'?t mind|whoever|first available|"
    r"siapa\s+(saja|aja)|bebas|terserah|yang\s+mana\s+saja|yang\s+ada)\b"
)

# Synonym -> service key, longest synonyms first so "men's haircut" beats "haircut".
_SYNONYMS: list[tuple[str, str]] = sorted(
    ((syn, key) for key, s in SERVICES.items() for syn in s.synonyms),
    key=lambda x: len(x[0]),
    reverse=True,
)
_SINGLE_WORD_SYNONYMS = {syn: key for syn, key in _SYNONYMS if " " not in syn and len(syn) >= 5}
_MULTI_WORD_SYNONYMS = {syn: key for syn, key in _SYNONYMS if " " in syn}

_MENS_CONTEXT = re.compile(r"\b(men'?s?|man'?s|for (him|my (son|husband|boyfriend))|pria|cowok|laki-laki|laki)\b")

_NUMBER_WORDS = {
    "first": 1, "one": 1, "satu": 1, "pertama": 1, "1st": 1,
    "second": 2, "two": 2, "dua": 2, "kedua": 2, "2nd": 2,
    "third": 3, "three": 3, "tiga": 3, "ketiga": 3, "3rd": 3,
}


@dataclass
class Slots:
    service: str | None = None
    stylist: str | None = None
    date: date | None = None
    time: time | None = None
    option: int | None = None
    extras: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "service": self.service,
            "stylist": self.stylist,
            "date": self.date.isoformat() if self.date else None,
            "time": self.time.strftime("%H:%M") if self.time else None,
            "option": self.option,
        }


def _normalise(text: str) -> str:
    t = text.lower().replace("\u2019", "'")
    return re.sub(r"\s+", " ", t)


def extract_service(text: str) -> str | None:
    t = _normalise(text)
    found = None
    # 1) exact multi-word synonyms ("beard trim" must win over "trim")
    for syn, key in _SYNONYMS:
        if " " in syn and re.search(rf"(?<![\w']){re.escape(syn)}s?(?![\w'])", t):
            found = key
            break
    # 2) fuzzy multi-word synonyms on word bigrams ("beadr trim")
    if found is None:
        words = re.findall(r"[a-z']+", t)
        bigrams = [f"{a} {b}" for a, b in zip(words, words[1:])]
        for bg in bigrams:
            match = difflib.get_close_matches(bg, list(_MULTI_WORD_SYNONYMS), n=1, cutoff=0.85)
            if match:
                found = _MULTI_WORD_SYNONYMS[match[0]]
                break
    # 3) exact single-word synonyms
    if found is None:
        for syn, key in _SYNONYMS:
            if " " not in syn and re.search(rf"(?<![\w']){re.escape(syn)}s?(?![\w'])", t):
                found = key
                break
    # 4) fuzzy single tokens ("manicur", "hiarcut")
    if found is None:
        for token in re.findall(r"[a-z']{5,}", t):
            match = difflib.get_close_matches(token, list(_SINGLE_WORD_SYNONYMS), n=1, cutoff=0.84)
            if match:
                found = _SINGLE_WORD_SYNONYMS[match[0]]
                break
    # Men's context turns a generic haircut into a men's cut.
    if found == "cut_style" and _MENS_CONTEXT.search(t):
        return "mens_cut"
    return found


def extract_stylist(text: str) -> str | None:
    t = _normalise(text)
    for key, st in STYLISTS.items():
        if re.search(rf"\b{re.escape(st.name.lower())}\b", t):
            return key
    for token in re.findall(r"[a-z]{4,}", t):
        match = difflib.get_close_matches(token, [s.name.lower() for s in STYLISTS.values()], n=1, cutoff=0.8)
        if match:
            return next(k for k, s in STYLISTS.items() if s.name.lower() == match[0])
    if _ANY_PATTERNS.search(t):
        return ANY_STYLIST
    return None


def extract_option(text: str) -> int | None:
    t = _normalise(text).strip()
    m = re.fullmatch(r"(?:option|opsi|no\.?|nomor|number|#)?\s*([1-9])\s*[.!)]?", t)
    if m:
        return int(m[1])
    m = re.search(r"\b(?:option|opsi|nomor|number|#)\s*([1-9])\b", t)
    if m:
        return int(m[1])
    for word, n in _NUMBER_WORDS.items():
        if re.search(rf"\b(the\s+)?{word}\s+(one|option|slot|yang)\b|^\s*(the\s+)?{word}\s*$|\byang\s+{word}\b", t):
            return n
    return None


def extract_slots(text: str, now: datetime) -> Slots:
    dt = extract_datetime(text, now)
    return Slots(
        service=extract_service(text),
        stylist=extract_stylist(text),
        date=dt.date,
        time=dt.time,
        option=extract_option(text),
    )


def delexicalize(text: str, now: datetime | None = None) -> str:
    """Replace entity mentions with placeholder tokens so the intent model learns
    sentence structure ("book a xsvcx xdatex") rather than specific values."""
    today = (now or datetime(2026, 1, 1)).date()
    t = _normalise(text)
    for _ in range(3):
        _, span = find_date(t, today)
        if span is None:
            break
        t = t[: span[0]] + " xdatex " + t[span[1]:]
    for _ in range(3):
        _, span = find_time(t)
        if span is None:
            break
        t = t[: span[0]] + " xtimex " + t[span[1]:]
    for syn, _key in _SYNONYMS:
        t = re.sub(rf"(?<![\w']){re.escape(syn)}s?(?![\w'])", " xsvcx ", t)
    for st in STYLISTS.values():
        t = re.sub(rf"\b{re.escape(st.name.lower())}\b", " xstylistx ", t)
    return re.sub(r"\s+", " ", t).strip()
