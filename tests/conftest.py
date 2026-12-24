import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from booking_bot.bot import build_bot, fixed_clock  # noqa: E402

NOW = datetime(2026, 12, 21, 9, 0)  # Monday


@pytest.fixture
def now():
    return NOW


@pytest.fixture
def empty_bot():
    """Bot with an empty diary (no seeded appointments) and a frozen clock."""
    bot = build_bot(":memory:", clock=fixed_clock(NOW), use_env_llm=False, seed=False)
    yield bot
    bot.schedule.close()


@pytest.fixture
def seeded_bot():
    bot = build_bot(":memory:", clock=fixed_clock(NOW), use_env_llm=False, seed=True)
    yield bot
    bot.schedule.close()


def talk(bot, user, *turns, lang="en"):
    replies = []
    for t in turns:
        replies.append(bot.handle(user, t, "Tester", lang))
    return replies
