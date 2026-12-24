import random
from datetime import date, time

from booking_bot.nlu.dates import parse_date, parse_time
from booking_bot.simulator import SIM_NOW, run_scripted, run_simulation, say_date, say_time, typo


def test_scripted_dialogues_all_pass():
    results = run_scripted()
    failed = [r["name"] for r in results if not r["passed"]]
    assert failed == []
    assert len(results) >= 12


def test_simulation_is_deterministic_and_succeeds():
    a, _ = run_simulation(40, seed=3, typo_rate=0.1, block=20)
    b, _ = run_simulation(40, seed=3, typo_rate=0.1, block=20)
    assert a == b
    assert a["task_success_rate"] >= 0.9
    assert set(a["by_goal"]) <= {"book", "reschedule", "cancel", "faq", "handoff"}


def test_noisier_users_need_more_turns():
    calm, _ = run_simulation(60, seed=5, typo_rate=0.0, offscript_rate=0.0)
    noisy, _ = run_simulation(60, seed=5, typo_rate=0.25, offscript_rate=0.3)
    assert noisy["fallback_turn_rate"] > calm["fallback_turn_rate"]


def test_simulator_phrasings_round_trip_through_parser():
    rng = random.Random(0)
    today = SIM_NOW.date()
    for delta in range(0, 12):
        d = date.fromordinal(today.toordinal() + delta)
        for lang in ("en", "id"):
            for _ in range(5):
                assert parse_date(say_date(d, today, lang, rng), today)[0] == d
    for hh in range(9, 19):
        for mm in (0, 30):
            for lang in ("en", "id"):
                for _ in range(5):
                    assert parse_time(say_time(time(hh, mm), lang, rng))[0] == time(hh, mm)


def test_typo_changes_one_word():
    rng = random.Random(1)
    out = typo("please cancel my appointment", rng)
    assert out != "please cancel my appointment" and len(out) == len("please cancel my appointment")
