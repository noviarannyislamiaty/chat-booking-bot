import threading
from datetime import date, datetime, time, timedelta

import pytest

from booking_bot.config import ANY_STYLIST
from booking_bot.schedule import BookingError, Schedule

NOW = datetime(2026, 12, 21, 9, 0)  # Monday
TUE = date(2026, 12, 22)


@pytest.fixture
def sched():
    s = Schedule(":memory:", seed_csv=None)
    yield s
    s.close()


def at(d, hh, mm=0):
    return datetime.combine(d, time(hh, mm))


@pytest.mark.parametrize("service,stylist,start,code", [
    ("facial", "sasha", at(date(2026, 12, 27), 10), "closed_day"),        # Sunday
    ("facial", "sasha", at(TUE, 10), "stylist_off"),                      # Sasha off Tuesdays
    ("pedicure", "mira", at(TUE, 10), "not_qualified"),
    ("colour", "mira", at(TUE, 18), "outside_hours"),                     # 120 min past 19:00
    ("cut_style", "mira", at(TUE, 8), "outside_hours"),
    ("cut_style", "mira", at(TUE, 10, 15), "off_grid"),
    ("cut_style", "mira", at(date(2026, 12, 20), 10), "in_past"),
    ("cut_style", "mira", at(date(2027, 3, 1), 10), "too_far"),
    ("massage", "mira", at(TUE, 10), "unknown_service"),
    ("cut_style", "zed", at(TUE, 10), "unknown_stylist"),
])
def test_business_rules(sched, service, stylist, start, code):
    with pytest.raises(BookingError) as e:
        sched.book("u1", "A", service, stylist, start, NOW)
    assert e.value.code == code


def test_saturday_closes_early(sched):
    sat = date(2026, 12, 26)
    with pytest.raises(BookingError):
        sched.book("u1", "A", "cut_style", "theo", at(sat, 16, 30), NOW)
    assert sched.book("u1", "A", "cut_style", "theo", at(sat, 16), NOW).end == at(sat, 17)


def test_no_double_booking_and_partial_overlap(sched):
    sched.book("u1", "A", "colour", "mira", at(TUE, 10), NOW)        # 10:00-12:00
    for start in (at(TUE, 10), at(TUE, 11), at(TUE, 9, 30)):
        with pytest.raises(BookingError) as e:
            sched.book("u2", "B", "cut_style", "mira", start, NOW)
        assert e.value.code == "slot_taken"
    # back-to-back is fine, and another stylist is unaffected
    assert sched.book("u2", "B", "cut_style", "mira", at(TUE, 12), NOW)
    assert sched.book("u3", "C", "cut_style", "theo", at(TUE, 10), NOW)


def test_concurrent_requests_cannot_double_book(tmp_path):
    s = Schedule(tmp_path / "race.db", seed_csv=None)
    results = []

    def worker(i):
        try:
            s.book(f"u{i}", "X", "cut_style", "mira", at(TUE, 14), NOW)
            results.append("ok")
        except BookingError:
            results.append("taken")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 1 and results.count("taken") == 11
    s.close()


def test_cancel_frees_slot(sched):
    a = sched.book("u1", "A", "cut_style", "mira", at(TUE, 10), NOW)
    assert not sched.is_available("cut_style", "mira", at(TUE, 10), NOW)
    sched.cancel(a.id, "u1", NOW)
    assert sched.is_available("cut_style", "mira", at(TUE, 10), NOW)


def test_cancel_requires_owner(sched):
    a = sched.book("u1", "A", "cut_style", "mira", at(TUE, 10), NOW)
    with pytest.raises(BookingError):
        sched.cancel(a.id, "intruder", NOW)


def test_reschedule_ignores_own_slot(sched):
    a = sched.book("u1", "A", "colour", "mira", at(TUE, 10), NOW)
    moved = sched.reschedule(a.id, "u1", at(TUE, 11), NOW)   # overlaps only itself
    assert moved.start == at(TUE, 11) and moved.end == at(TUE, 13)


def test_reschedule_into_taken_slot_fails(sched):
    sched.book("u2", "B", "cut_style", "mira", at(TUE, 15), NOW)
    a = sched.book("u1", "A", "cut_style", "mira", at(TUE, 10), NOW)
    with pytest.raises(BookingError):
        sched.reschedule(a.id, "u1", at(TUE, 15), NOW)
    assert sched.get(a.id).start == at(TUE, 10)


def test_free_slots_and_any_stylist(sched):
    free = sched.free_slots("pedicure", TUE, "dion", NOW)
    assert free[0].start == at(TUE, 9) and free[-1].start == at(TUE, 18)   # 60 min must end by 19:00
    assert all(s.start.minute in (0, 30) for s in free)
    sched.book("u1", "A", "cut_style", "mira", at(TUE, 10), NOW)
    slot = sched.find_slot("cut_style", ANY_STYLIST, at(TUE, 10), NOW)
    assert slot is not None and slot.stylist_id == "theo"


def test_alternatives_are_free_and_nearest(sched):
    sched.book("u1", "A", "cut_style", "mira", at(TUE, 15), NOW)
    alts = sched.alternatives("cut_style", "mira", at(TUE, 15), NOW)
    assert len(alts) == 3
    assert all(sched.is_available("cut_style", "mira", a.start, NOW) for a in alts)
    assert {a.start for a in alts} <= {at(TUE, 14), at(TUE, 16), at(TUE, 13, 30), at(TUE, 14, 30), at(TUE, 16, 30)}


def test_seed_is_anchored_and_consistent():
    s = Schedule(":memory:", anchor=NOW.date())
    appts = s.all_booked()
    assert len(appts) > 50
    assert all(a.start.date() >= NOW.date() for a in appts)
    # seeding itself must respect the no-overlap rule
    by_stylist = {}
    for a in appts:
        by_stylist.setdefault(a.stylist_id, []).append(a)
    for items in by_stylist.values():
        items.sort(key=lambda a: a.start)
        for x, y in zip(items, items[1:]):
            assert x.end <= y.start
    s.close()


def test_upcoming_excludes_past_and_cancelled(sched):
    a = sched.book("u1", "A", "cut_style", "mira", at(TUE, 10), NOW)
    b = sched.book("u1", "A", "cut_style", "mira", at(TUE, 12), NOW)
    sched.cancel(b.id, "u1", NOW)
    assert [x.id for x in sched.upcoming_for_user("u1", NOW)] == [a.id]
    assert sched.upcoming_for_user("u1", NOW + timedelta(days=2)) == []
