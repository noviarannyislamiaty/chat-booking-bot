from datetime import datetime, time, timedelta

from booking_bot.bot import fixed_clock
from booking_bot.sessions import Session
from booking_bot.templates import detect_language, fmt_hours, render
from conftest import NOW, talk

TUE = NOW.date() + timedelta(days=1)


def test_full_booking_step_by_step(empty_bot):
    r = talk(empty_bot, "u1", "I'd like to book a haircut", "Mira", "tomorrow", "3pm", "yes")
    assert r[0].expecting == "stylist"
    assert r[1].expecting == "date"
    assert r[2].expecting == "time" and r[2].quick_replies
    assert r[3].state == "CONFIRM" and "$55" in r[3].text
    assert r[4].event["type"] == "booked" and r[4].state == "IDLE"
    appt = empty_bot.schedule.get(r[4].event["appointment_id"])
    assert (appt.service, appt.stylist_id, appt.start) == ("cut_style", "mira", datetime.combine(TUE, time(15)))


def test_all_slots_in_one_message_goes_straight_to_confirm(empty_bot):
    r = talk(empty_bot, "u1", "book a manicure with Dion tomorrow at 2pm")
    assert r[0].state == "CONFIRM"


def test_no_booking_without_explicit_yes(empty_bot):
    r = talk(empty_bot, "u1", "book a manicure with Dion tomorrow at 2pm", "ok wait", "hmm let me think")
    assert all(x.event is None for x in r)
    assert r[-1].state == "CONFIRM"
    assert empty_bot.schedule.upcoming_for_user("u1", NOW) == []


def test_taken_slot_offers_alternatives_and_books_choice(empty_bot):
    empty_bot.schedule.book("other", "O", "cut_style", "mira", datetime.combine(TUE, time(15)), NOW)
    r = talk(empty_bot, "u1", "book a haircut with Mira tomorrow at 3pm")
    assert r[0].expecting == "option" and r[0].quick_replies == ["1", "2", "3"]
    r = talk(empty_bot, "u1", "2", "yes")
    assert r[-1].event["type"] == "booked"
    booked = empty_bot.schedule.get(r[-1].event["appointment_id"])
    assert booked.start != datetime.combine(TUE, time(15))
    assert empty_bot.schedule.is_available("cut_style", "mira", booked.start, NOW) is False


def test_deny_at_confirmation_then_change_time(empty_bot):
    r = talk(empty_bot, "u1", "book a men's cut with Theo tomorrow at 10am", "no", "time", "4pm", "yes")
    assert r[1].expecting == "change"
    assert r[2].expecting == "time"
    appt = empty_bot.schedule.get(r[-1].event["appointment_id"])
    assert appt.start.time() == time(16)


def test_correction_inside_confirmation(empty_bot):
    r = talk(empty_bot, "u1", "book a facial with Dion tomorrow at 10am", "make it 11am instead", "yes")
    assert r[1].state == "CONFIRM" and "11:00 AM" in r[1].text
    assert empty_bot.schedule.get(r[-1].event["appointment_id"]).start.time() == time(11)


def test_closed_day_and_outside_hours(empty_bot):
    r = talk(empty_bot, "u1", "book a facial with Sasha on sunday")
    assert "closed" in r[0].text.lower() and r[0].expecting == "date"
    r = talk(empty_bot, "u1", "monday", "6:30pm")
    assert r[-1].expecting == "time" and "60 min" in r[-1].text


def test_unqualified_stylist_is_explained(empty_bot):
    r = talk(empty_bot, "u1", "book a pedicure with Mira")
    assert "doesn't do" in r[0].text and r[0].expecting == "stylist"


def test_faq_mid_booking_resumes(empty_bot):
    r = talk(empty_bot, "u1", "I need highlights", "what are your opening hours?")
    assert "opening hours" in r[1].text.lower()
    assert "back to your booking" in r[1].text.lower()
    assert r[1].state == "COLLECT"


def test_faq_answers(empty_bot):
    r = talk(empty_bot, "u1", "how much is a pedicure", "where are you located", "are you open on sunday")
    assert "$38" in r[0].text
    assert "Juniper Lane" in r[1].text
    assert fmt_hours("en") in r[2].text


def test_reschedule_single_appointment(empty_bot):
    a = empty_bot.schedule.book("u1", "A", "colour", "sasha", datetime.combine(NOW.date() + timedelta(days=2), time(10)), NOW)
    r = talk(empty_bot, "u1", "I need to reschedule my appointment", "friday at 1pm", "yes")
    assert r[0].expecting == "date"
    assert r[-1].event == {"type": "rescheduled", "appointment_id": a.id}
    assert empty_bot.schedule.get(a.id).start == datetime(2026, 12, 25, 13, 0)


def test_cancel_with_selection(empty_bot):
    a = empty_bot.schedule.book("u1", "A", "pedicure", "dion", datetime.combine(NOW.date(), time(11)), NOW)
    b = empty_bot.schedule.book("u1", "A", "facial", "dion", datetime.combine(NOW.date(), time(15)), NOW)
    r = talk(empty_bot, "u1", "please cancel my appointment", "2", "yes")
    assert r[0].state == "SELECT_APPT"
    assert "24 hours" in r[1].text  # late-cancellation note (appointment is later today)
    assert r[-1].event == {"type": "cancelled", "appointment_id": b.id}
    assert empty_bot.schedule.get(a.id).status == "booked"


def test_no_late_note_for_distant_appointment(empty_bot):
    empty_bot.schedule.book("u1", "A", "facial", "dion", datetime(2026, 12, 29, 15, 0), NOW)
    r = talk(empty_bot, "u1", "please cancel my appointment")
    assert r[0].state == "CANCEL_CONFIRM" and "24 hours" not in r[0].text


def test_cancel_declined_keeps_appointment(empty_bot):
    a = empty_bot.schedule.book("u1", "A", "pedicure", "dion", datetime.combine(TUE, time(11)), NOW)
    talk(empty_bot, "u1", "cancel my booking", "no")
    assert empty_bot.schedule.get(a.id).status == "booked"


def test_no_appointments_offers_booking(empty_bot):
    r = talk(empty_bot, "u1", "cancel my appointment", "yes")
    assert "can't find" in r[0].text
    assert r[1].state == "COLLECT" and r[1].expecting == "service"


def test_handoff_and_return(empty_bot):
    r = talk(empty_bot, "u1", "I want to talk to a human", "hello??", "book a haircut", "bot")
    assert r[0].handoff and r[0].state == "HANDOFF"
    assert r[1].handoff and r[2].state == "HANDOFF"      # bot stays silent while staff own the chat
    assert r[3].state == "IDLE"
    assert empty_bot.schedule.open_handoffs() == []


def test_weak_handoff_guess_is_not_a_handoff(empty_bot):
    r = talk(empty_bot, "u1", "book a facial", "hmm let me think")
    assert not r[1].handoff


def test_repeated_misunderstanding_offers_human(empty_bot):
    r = talk(empty_bot, "u1", "purple monkey dishwasher", "zzzz qqq", "yes")
    assert r[1].state == "OFFER_HANDOFF"
    assert r[2].state == "HANDOFF"
    assert len(empty_bot.schedule.open_handoffs()) == 1


def test_indonesian_conversation(empty_bot):
    r = talk(empty_bot, "u9", "halo", "mau booking potong rambut besok jam 3 sore", "siapa saja", "ya", lang="id")
    assert r[0].lang == "id" and "Selamat datang" in r[0].text
    assert "Mohon konfirmasi" in r[2].text
    assert r[3].event["type"] == "booked" and "Berhasil" in r[3].text


def test_language_detection():
    assert detect_language("mau booking besok jam 3") == "id"
    assert detect_language("can I book tomorrow at 3") == "en"
    assert detect_language("3pm", default="id") == "id"


def test_templates_have_both_languages():
    from booking_bot.templates import T
    assert all({"en", "id"} <= set(v) for v in T.values())
    assert render("thanks", "fr") == "You're welcome!"   # unknown language falls back to English


def test_session_survives_restart(empty_bot):
    talk(empty_bot, "u1", "book a facial with Dion")
    empty_bot.sessions.drop_cache()                       # simulate a process restart
    r = talk(empty_bot, "u1", "tomorrow", "10am", "yes")
    assert r[-1].event["type"] == "booked"


def test_session_expires_after_ttl(empty_bot):
    talk(empty_bot, "u1", "book a facial with Dion")
    empty_bot.clock = fixed_clock(NOW + timedelta(hours=2))
    r = talk(empty_bot, "u1", "tomorrow")
    assert r[0].expecting == "service"                    # old task was dropped


def test_start_over_resets(empty_bot):
    r = talk(empty_bot, "u1", "book a facial with Dion", "start over")
    assert r[1].state == "IDLE"
    assert empty_bot.sessions.get("u1", NOW).slots == {}


def test_session_json_roundtrip():
    s = Session(user_id="x", state="COLLECT", slots={"service": "facial"}, alternatives=[{"stylist": "dion", "start": "t"}])
    assert Session.from_json(s.to_json()) == s


def test_users_are_isolated(empty_bot):
    talk(empty_bot, "a", "book a facial with Dion tomorrow at 10am")
    r = talk(empty_bot, "b", "yes")
    assert r[0].event is None
    assert empty_bot.schedule.upcoming_for_user("b", NOW) == []
