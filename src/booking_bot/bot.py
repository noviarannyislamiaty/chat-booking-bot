"""Wiring: build a ready-to-use DialogueManager."""
from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Callable

from .dialogue import DialogueManager
from .llm import ClaudeIntentFallback
from .nlu.intent import IntentClassifier
from .schedule import Schedule
from .sessions import SessionStore


@lru_cache(maxsize=4)
def _trained_classifier() -> IntentClassifier:
    return IntentClassifier.from_data()


def fixed_clock(dt: datetime) -> Callable[[], datetime]:
    return lambda: dt


def clock_from_env() -> Callable[[], datetime]:
    """BOOKING_BOT_NOW=2026-12-21T09:00 freezes the clock (demos/tests)."""
    raw = os.environ.get("BOOKING_BOT_NOW")
    return fixed_clock(datetime.fromisoformat(raw)) if raw else datetime.now


def build_bot(db_path: str | Path = ":memory:", clock: Callable[[], datetime] | None = None,
              llm_fallback=None, use_env_llm: bool = True, seed: bool = True) -> DialogueManager:
    clock = clock or clock_from_env()
    schedule = Schedule(db_path, anchor=clock().date()) if seed else Schedule(db_path, seed_csv=None)
    sessions = SessionStore(schedule.conn)
    base = _trained_classifier()
    if llm_fallback is None and use_env_llm:
        llm_fallback = ClaudeIntentFallback.from_env()
    classifier = IntentClassifier(base.threshold, llm_fallback)
    classifier.pipeline, classifier.labels = base.pipeline, base.labels
    return DialogueManager(schedule, sessions, classifier, clock)
