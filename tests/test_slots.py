from datetime import datetime

import pytest

from booking_bot.config import ANY_STYLIST
from booking_bot.nlu.slots import delexicalize, extract_option, extract_service, extract_slots, extract_stylist

NOW = datetime(2026, 12, 21, 9, 0)


@pytest.mark.parametrize("text,key", [
    ("I'd like a haircut", "cut_style"),
    ("men's haircut please", "mens_cut"),
    ("a haircut for my son", "mens_cut"),
    ("beard trim", "beard_trim"),
    ("just a trim", "cut_style"),
    ("balayage", "highlights"),
    ("hair color", "colour"),
    ("blowout", "blow_dry"),
    ("nails done", "manicure"),
    ("pedicure", "pedicure"),
    ("potong rambut pria", "mens_cut"),
    ("cat rambut", "colour"),
    ("manikur", "manicure"),
])
def test_service_synonyms(text, key):
    assert extract_service(text) == key


@pytest.mark.parametrize("text,key", [
    ("manicur", "manicure"),
    ("pedicre", "pedicure"),
    ("beadr trim", "beard_trim"),
    ("men's hiarcut", "mens_cut"),
])
def test_service_typos(text, key):
    assert extract_service(text) == key


def test_no_service():
    assert extract_service("hello there, what time is it") is None


@pytest.mark.parametrize("text,key", [
    ("with Mira", "mira"), ("theo please", "theo"), ("SASHA", "sasha"), ("Diion", "dion"),
    ("anyone is fine", ANY_STYLIST), ("no preference", ANY_STYLIST), ("siapa saja", ANY_STYLIST),
    ("bebas", ANY_STYLIST),
])
def test_stylist(text, key):
    assert extract_stylist(text) == key


def test_no_stylist():
    assert extract_stylist("tomorrow at 3") is None


@pytest.mark.parametrize("text,n", [("2", 2), ("option 3", 3), ("the first one", 1), ("yang kedua", 2), ("#1", 1)])
def test_option(text, n):
    assert extract_option(text) == n


def test_option_not_inside_sentence_numbers():
    assert extract_option("book at 3pm") is None


def test_extract_all_slots():
    s = extract_slots("book a facial with Sasha next monday at 2:30pm", NOW)
    d = s.as_dict()
    assert d == {"service": "facial", "stylist": "sasha", "date": "2026-12-28", "time": "14:30", "option": None}


def test_delexicalize_replaces_entities():
    out = delexicalize("Book a manicure with Dion tomorrow at 3pm")
    assert out == "book a xsvcx with xstylistx xdatex at xtimex"
