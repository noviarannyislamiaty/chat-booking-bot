"""Per-user dialogue sessions: an in-memory cache in front of SQLite.

Reads hit the dict first; every save is written through to SQLite, so a
process restart (or a second worker sharing the DB file) can resume the
conversation. Sessions idle longer than the TTL are reset.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

from .config import SESSION_TTL_MINUTES

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    user_id TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS processed_events (
    event_id TEXT PRIMARY KEY, received_at TEXT NOT NULL
);
"""


@dataclass
class Session:
    user_id: str
    state: str = "IDLE"
    lang: str = "en"
    name: str | None = None
    slots: dict = field(default_factory=dict)          # service, stylist, date (iso), time (HH:MM)
    stylist_asked: bool = False
    alternatives: list = field(default_factory=list)   # [{"stylist": .., "start": iso}]
    candidates: list = field(default_factory=list)     # appointment ids to choose from
    target_appt: int | None = None
    flow: str | None = None                            # "book" | "reschedule" | "cancel"
    expecting: str | None = None                       # what the last bot question asked for
    offer: dict = field(default_factory=dict)          # e.g. {"type": "book", "service": "facial"}
    fallback_count: int = 0
    turns: int = 0
    updated_at: str = ""

    def reset_task(self) -> None:
        self.state = "IDLE"
        self.slots = {}
        self.stylist_asked = False
        self.alternatives = []
        self.candidates = []
        self.target_appt = None
        self.flow = None
        self.expecting = None
        self.offer = {}
        self.fallback_count = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> "Session":
        return cls(**json.loads(raw))


class SessionStore:
    def __init__(self, conn: sqlite3.Connection, ttl_minutes: int = SESSION_TTL_MINUTES):
        self.conn = conn
        self.ttl = timedelta(minutes=ttl_minutes)
        self._cache: dict[str, Session] = {}
        self._lock = threading.RLock()
        self.conn.executescript(SCHEMA)

    def get(self, user_id: str, now: datetime) -> Session:
        with self._lock:
            s = self._cache.get(user_id)
            if s is None:
                row = self.conn.execute("SELECT data FROM sessions WHERE user_id = ?", (user_id,)).fetchone()
                s = Session.from_json(row[0]) if row else Session(user_id=user_id)
            if s.updated_at and now - datetime.fromisoformat(s.updated_at) > self.ttl and s.state != "HANDOFF":
                s.reset_task()
            self._cache[user_id] = s
            return s

    def save(self, session: Session, now: datetime) -> None:
        with self._lock:
            session.updated_at = now.isoformat()
            self._cache[session.user_id] = session
            self.conn.execute(
                "INSERT INTO sessions(user_id, data, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
                (session.user_id, session.to_json(), session.updated_at),
            )

    def drop_cache(self) -> None:
        """Forget the in-memory layer (simulates a restart; SQLite still has the data)."""
        with self._lock:
            self._cache.clear()

    def seen_event(self, event_id: str, now: datetime) -> bool:
        """Record an event id; return True if it had been processed before (idempotency)."""
        with self._lock:
            try:
                self.conn.execute("INSERT INTO processed_events(event_id, received_at) VALUES (?,?)",
                                  (event_id, now.isoformat()))
                return False
            except sqlite3.IntegrityError:
                return True
