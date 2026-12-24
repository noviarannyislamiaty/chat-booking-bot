"""SQLite-backed salon diary: availability, booking, rescheduling, cancelling.

Rules enforced here (not in the dialogue layer, so every entry point gets them):
* opening hours per weekday and closed days
* the stylist must work that weekday and be qualified for the service
* the whole service duration must fit before closing time
* start times on the SLOT_MINUTES grid
* no overlapping 'booked' appointments for the same stylist (checked inside a
  BEGIN IMMEDIATE transaction, so concurrent requests cannot double book)
"""
from __future__ import annotations

import csv
import sqlite3
import threading
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from .config import (ANY_STYLIST, DATA_DIR, MAX_ALTERNATIVES, MAX_DAYS_AHEAD, OPENING_HOURS,
                     SERVICES, SLOT_MINUTES, STYLISTS)

SCHEMA = """
CREATE TABLE IF NOT EXISTS stylists (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, skills TEXT NOT NULL, workdays TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS appointments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    customer_name TEXT,
    service TEXT NOT NULL,
    stylist_id TEXT NOT NULL REFERENCES stylists(id),
    start TEXT NOT NULL,
    end TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'booked' CHECK (status IN ('booked', 'cancelled')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_appt_stylist_start ON appointments(stylist_id, start);
CREATE INDEX IF NOT EXISTS ix_appt_user ON appointments(user_id, status);
CREATE TABLE IF NOT EXISTS handoffs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL, reason TEXT, last_message TEXT,
    status TEXT NOT NULL DEFAULT 'open', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class BookingError(Exception):
    """Raised when a booking request violates a business rule."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class Appointment:
    id: int
    user_id: str
    customer_name: str | None
    service: str
    stylist_id: str
    start: datetime
    end: datetime
    status: str


@dataclass(frozen=True)
class Slot:
    stylist_id: str
    start: datetime

    @property
    def stylist_name(self) -> str:
        return STYLISTS[self.stylist_id].name


def _row_to_appt(r: sqlite3.Row) -> Appointment:
    return Appointment(r["id"], r["user_id"], r["customer_name"], r["service"], r["stylist_id"],
                       datetime.fromisoformat(r["start"]), datetime.fromisoformat(r["end"]), r["status"])


class Schedule:
    def __init__(self, db_path: str | Path = ":memory:", seed_csv: Path | None = DATA_DIR / "seed_appointments.csv",
                 anchor: date | None = None):
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None, timeout=10)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        if self.db_path != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(SCHEMA)
        self._init_stylists()
        if seed_csv is not None and self._meta("seeded") is None:
            self._seed(seed_csv, anchor or date.today())

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------ setup
    def _meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def _init_stylists(self) -> None:
        with self._lock:
            for st in STYLISTS.values():
                self.conn.execute(
                    "INSERT OR REPLACE INTO stylists(id, name, skills, workdays) VALUES (?,?,?,?)",
                    (st.key, st.name, ",".join(sorted(st.skills)), ",".join(map(str, sorted(st.workdays)))),
                )

    def _seed(self, seed_csv: Path, anchor: date) -> None:
        """Load seeded busy appointments relative to `anchor` (the init day)."""
        with open(seed_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        loaded = 0
        for r in rows:
            day = anchor + timedelta(days=int(r["day_offset"]))
            hh, mm = map(int, r["start"].split(":"))
            start = datetime.combine(day, time(hh, mm))
            try:
                self.book(f"seed-{loaded}", "Seed Customer", r["service"], r["stylist"], start,
                          now=datetime.combine(anchor, time(0, 0)), enforce_grid=False)
                loaded += 1
            except BookingError:
                continue  # closed day, day off, or overlaps another seed row
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('seeded', ?)", (str(loaded),))

    # --------------------------------------------------------------- queries
    @staticmethod
    def opening_hours(day: date) -> tuple[time, time] | None:
        hours = OPENING_HOURS[day.weekday()]
        if hours is None:
            return None
        return time(hours[0], 0), time(hours[1], 0)

    def validate(self, service: str, stylist_id: str, start: datetime, now: datetime,
                 enforce_grid: bool = True) -> datetime:
        """Check all static rules; return the computed end time or raise BookingError."""
        if service not in SERVICES:
            raise BookingError("unknown_service")
        if stylist_id not in STYLISTS:
            raise BookingError("unknown_stylist")
        if start < now:
            raise BookingError("in_past")
        if start.date() > now.date() + timedelta(days=MAX_DAYS_AHEAD):
            raise BookingError("too_far")
        hours = self.opening_hours(start.date())
        if hours is None:
            raise BookingError("closed_day")
        if enforce_grid and (start.minute % SLOT_MINUTES or start.second):
            raise BookingError("off_grid")
        stylist = STYLISTS[stylist_id]
        if service not in stylist.skills:
            raise BookingError("not_qualified")
        if start.weekday() not in stylist.workdays:
            raise BookingError("stylist_off")
        end = start + timedelta(minutes=SERVICES[service].duration)
        open_t, close_t = hours
        if start.time() < open_t or end.time() > close_t or end.date() != start.date():
            raise BookingError("outside_hours")
        return end

    def _overlaps(self, stylist_id: str, start: datetime, end: datetime, exclude_id: int | None = None) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM appointments WHERE stylist_id = ? AND status = 'booked' "
            "AND start < ? AND end > ? AND (? IS NULL OR id != ?) LIMIT 1",
            (stylist_id, end.isoformat(), start.isoformat(), exclude_id, exclude_id),
        ).fetchone()
        return row is not None

    def is_available(self, service: str, stylist_id: str, start: datetime, now: datetime,
                     exclude_id: int | None = None) -> bool:
        try:
            end = self.validate(service, stylist_id, start, now)
        except BookingError:
            return False
        return not self._overlaps(stylist_id, start, end, exclude_id)

    def qualified_stylists(self, service: str, day: date | None = None) -> list[str]:
        return [k for k, s in STYLISTS.items()
                if service in s.skills and (day is None or day.weekday() in s.workdays)]

    def free_slots(self, service: str, day: date, stylist: str, now: datetime,
                   exclude_id: int | None = None) -> list[Slot]:
        """All free start times that day. stylist may be ANY_STYLIST."""
        hours = self.opening_hours(day)
        if hours is None:
            return []
        candidates = self.qualified_stylists(service, day) if stylist == ANY_STYLIST else [stylist]
        out: list[Slot] = []
        t = datetime.combine(day, hours[0])
        close = datetime.combine(day, hours[1])
        while t < close:
            for st in candidates:
                if self.is_available(service, st, t, now, exclude_id):
                    out.append(Slot(st, t))
                    break  # one stylist per start time is enough for "any"
            t += timedelta(minutes=SLOT_MINUTES)
        return out

    def find_slot(self, service: str, stylist: str, start: datetime, now: datetime,
                  exclude_id: int | None = None) -> Slot | None:
        candidates = self.qualified_stylists(service, start.date()) if stylist == ANY_STYLIST else [stylist]
        for st in candidates:
            if self.is_available(service, st, start, now, exclude_id):
                return Slot(st, start)
        return None

    def alternatives(self, service: str, stylist: str, start: datetime, now: datetime,
                     limit: int = MAX_ALTERNATIVES, exclude_id: int | None = None,
                     search_days: int = 7) -> list[Slot]:
        """Nearest free slots: same day first (closest in time), then following days."""
        same_day = self.free_slots(service, start.date(), stylist, now, exclude_id)
        same_day.sort(key=lambda s: abs((s.start - start).total_seconds()))
        result = same_day[:limit]
        day = start.date()
        for _ in range(search_days):
            if len(result) >= limit:
                break
            day += timedelta(days=1)
            target = datetime.combine(day, start.time())
            day_slots = self.free_slots(service, day, stylist, now, exclude_id)
            day_slots.sort(key=lambda s: abs((s.start - target).total_seconds()))
            for s in day_slots:
                result.append(s)
                if len(result) >= limit:
                    break
        result = result[:limit]
        result.sort(key=lambda s: s.start)
        return result

    def get(self, appt_id: int) -> Appointment | None:
        r = self.conn.execute("SELECT * FROM appointments WHERE id = ?", (appt_id,)).fetchone()
        return _row_to_appt(r) if r else None

    def upcoming_for_user(self, user_id: str, now: datetime) -> list[Appointment]:
        rows = self.conn.execute(
            "SELECT * FROM appointments WHERE user_id = ? AND status = 'booked' AND start >= ? ORDER BY start",
            (user_id, now.isoformat()),
        ).fetchall()
        return [_row_to_appt(r) for r in rows]

    def all_booked(self) -> list[Appointment]:
        rows = self.conn.execute("SELECT * FROM appointments WHERE status = 'booked' ORDER BY start").fetchall()
        return [_row_to_appt(r) for r in rows]

    # -------------------------------------------------------------- commands
    def book(self, user_id: str, customer_name: str | None, service: str, stylist_id: str, start: datetime,
             now: datetime, enforce_grid: bool = True) -> Appointment:
        end = self.validate(service, stylist_id, start, now, enforce_grid)
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                if self._overlaps(stylist_id, start, end):
                    raise BookingError("slot_taken")
                ts = now.isoformat()
                cur = self.conn.execute(
                    "INSERT INTO appointments(user_id, customer_name, service, stylist_id, start, end, status,"
                    " created_at, updated_at) VALUES (?,?,?,?,?,?, 'booked', ?, ?)",
                    (user_id, customer_name, service, stylist_id, start.isoformat(), end.isoformat(), ts, ts),
                )
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
        return self.get(cur.lastrowid)  # type: ignore[return-value]

    def reschedule(self, appt_id: int, user_id: str, new_start: datetime, now: datetime,
                   new_stylist: str | None = None) -> Appointment:
        appt = self.get(appt_id)
        if appt is None or appt.user_id != user_id or appt.status != "booked":
            raise BookingError("not_found")
        stylist = new_stylist or appt.stylist_id
        end = self.validate(appt.service, stylist, new_start, now)
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                if self._overlaps(stylist, new_start, end, exclude_id=appt_id):
                    raise BookingError("slot_taken")
                self.conn.execute(
                    "UPDATE appointments SET start = ?, end = ?, stylist_id = ?, updated_at = ? WHERE id = ?",
                    (new_start.isoformat(), end.isoformat(), stylist, now.isoformat(), appt_id),
                )
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
        return self.get(appt_id)  # type: ignore[return-value]

    def cancel(self, appt_id: int, user_id: str, now: datetime) -> Appointment:
        appt = self.get(appt_id)
        if appt is None or appt.user_id != user_id or appt.status != "booked":
            raise BookingError("not_found")
        with self._lock:
            self.conn.execute("UPDATE appointments SET status = 'cancelled', updated_at = ? WHERE id = ?",
                              (now.isoformat(), appt_id))
        return self.get(appt_id)  # type: ignore[return-value]

    def open_handoff(self, user_id: str, reason: str, last_message: str, now: datetime) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO handoffs(user_id, reason, last_message, created_at) VALUES (?,?,?,?)",
                (user_id, reason, last_message, now.isoformat()),
            )
        return int(cur.lastrowid)

    def close_handoffs(self, user_id: str) -> int:
        with self._lock:
            cur = self.conn.execute("UPDATE handoffs SET status = 'closed' WHERE user_id = ? AND status = 'open'",
                                    (user_id,))
        return cur.rowcount

    def open_handoffs(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM handoffs WHERE status = 'open' ORDER BY id").fetchall()
        return [dict(r) for r in rows]
