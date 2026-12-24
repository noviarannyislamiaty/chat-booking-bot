from datetime import date, datetime, time

import pytest

from booking_bot.nlu.dates import extract_datetime, parse_date, parse_time

TODAY = date(2026, 12, 21)  # Monday
NOW = datetime(2026, 12, 21, 9, 0)


@pytest.mark.parametrize("text,expected", [
    ("tomorrow", date(2026, 12, 22)),
    ("book me in tmrw", date(2026, 12, 22)),
    ("today please", date(2026, 12, 21)),
    ("the day after tomorrow", date(2026, 12, 23)),
    ("friday", date(2026, 12, 25)),
    ("this friday", date(2026, 12, 25)),
    ("on monday", date(2026, 12, 21)),
    ("next friday", date(2027, 1, 1)),
    ("next monday", date(2026, 12, 28)),
    ("in 3 days", date(2026, 12, 24)),
    ("Dec 23", date(2026, 12, 23)),
    ("23 december", date(2026, 12, 23)),
    ("december 23rd", date(2026, 12, 23)),
    ("23/12", date(2026, 12, 23)),
    ("2/1", date(2027, 1, 2)),
    ("2027-01-05", date(2027, 1, 5)),
    ("on the 30th", date(2026, 12, 30)),
    ("on the 5th", date(2027, 1, 5)),
    ("jan 3", date(2027, 1, 3)),
    ("besok", date(2026, 12, 22)),
    ("lusa", date(2026, 12, 23)),
    ("hari ini", date(2026, 12, 21)),
    ("hari jumat", date(2026, 12, 25)),
    ("jumat depan", date(2027, 1, 1)),
    ("kamis minggu depan", date(2026, 12, 31)),
    ("minggu depan", date(2026, 12, 28)),
    ("tanggal 24", date(2026, 12, 24)),
    ("24 desember", date(2026, 12, 24)),
    ("2 hari lagi", date(2026, 12, 23)),
])
def test_parse_date(text, expected):
    assert parse_date(text, TODAY)[0] == expected


@pytest.mark.parametrize("text", ["hello", "a haircut please", "with Mira", "3pm"])
def test_no_date(text):
    assert parse_date(text, TODAY)[0] is None


def test_invalid_calendar_date_is_ignored():
    assert parse_date("31/2", TODAY)[0] is None


@pytest.mark.parametrize("text,expected", [
    ("3pm", time(15, 0)),
    ("3 pm", time(15, 0)),
    ("3:30 pm", time(15, 30)),
    ("11:30am", time(11, 30)),
    ("15:00", time(15, 0)),
    ("at 4", time(16, 0)),
    ("at 10", time(10, 0)),
    ("at 9 am", time(9, 0)),
    ("noon", time(12, 0)),
    ("12pm", time(12, 0)),
    ("12am", time(0, 0)),
    ("half past 2", time(14, 30)),
    ("jam 3 sore", time(15, 0)),
    ("jam 10 pagi", time(10, 0)),
    ("pukul 14.00", time(14, 0)),
    ("jam 1 siang", time(13, 0)),
    ("jam 7 malam", time(19, 0)),
])
def test_parse_time(text, expected):
    assert parse_time(text)[0] == expected


@pytest.mark.parametrize("text", ["tomorrow", "a manicure", "3 amazing ideas", "25:00"])
def test_no_time(text):
    assert parse_time(text)[0] is None


def test_date_numbers_are_not_read_as_times():
    dt = extract_datetime("23/12 at 3pm", NOW)
    assert dt.date == date(2026, 12, 23) and dt.time == time(15, 0)
    dt = extract_datetime("in 3 days", NOW)
    assert dt.date == date(2026, 12, 24) and dt.time is None


def test_combined_natural_language():
    dt = extract_datetime("can I come in tomorrow at 3pm?", NOW)
    assert (dt.date, dt.time) == (date(2026, 12, 22), time(15, 0))
    dt = extract_datetime("mau booking besok jam 3 sore", NOW)
    assert (dt.date, dt.time) == (date(2026, 12, 22), time(15, 0))
