"""Conversation simulator.

1. Scripted dialogues: fixed multi-turn conversations with an expected outcome
   (used for sample transcripts and regression tests).
2. Agenda-based user simulator: seeded random goals (book / reschedule /
   cancel / FAQ / handoff). The simulated user answers whatever the bot asks
   (it reads the bot's `expecting` field, as a platform test harness would),
   phrases things with its own templates, sometimes in Indonesian, sometimes
   with typos, accepts the first alternative when its time is taken, and
   rejects a confirmation summary that does not match its goal.
3. Held-out intent evaluation (template-level split, see datagen.py).

Success is judged against the SQLite diary, not against the bot's own words.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .bot import build_bot, fixed_clock
from .config import OUTPUT_DIR, SERVICES, STYLISTS
from .datagen import load_utterances
from .dialogue import DialogueManager
from .nlu.intent import IntentClassifier
from .templates import fmt_hours

SIM_NOW = datetime(2026, 12, 21, 9, 0)   # a Monday morning
MAX_TURNS = 15

EN_SERVICE = {
    "cut_style": ["haircut", "cut and style", "trim"], "mens_cut": ["men's cut", "men's haircut"],
    "blow_dry": ["blow dry", "blowout"], "colour": ["hair colour", "color", "colour"],
    "highlights": ["highlights", "balayage"], "manicure": ["manicure", "mani"], "pedicure": ["pedicure"],
    "facial": ["facial"], "beard_trim": ["beard trim"],
}
ID_SERVICE = {
    "cut_style": ["potong rambut"], "mens_cut": ["potong rambut pria", "cukur"], "blow_dry": ["blow dry"],
    "colour": ["cat rambut", "warna rambut"], "highlights": ["highlight"], "manicure": ["manikur"],
    "pedicure": ["pedikur"], "facial": ["facial"], "beard_trim": ["rapikan jenggot"],
}
ID_DAYS = ["senin", "selasa", "rabu", "kamis", "jumat", "sabtu", "minggu"]
EN_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
EN_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
ID_MONTHS = ["januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus", "september",
             "oktober", "november", "desember"]


@dataclass
class Goal:
    kind: str
    lang: str
    service: str | None = None
    stylist: str | None = None          # None = no preference
    date: date | None = None
    time: time | None = None
    upfront: tuple = ()
    faq: str | None = None
    appt_id: int | None = None


@dataclass
class DialogueResult:
    goal: dict
    success: bool
    turns: int
    accepted_alternative: bool
    transcript: list = field(default_factory=list)
    failure: str = ""


# ---------------------------------------------------------------- phrasing
def say_date(d: date, today: date, lang: str, rng: random.Random) -> str:
    delta = (d - today).days
    opts = []
    if lang == "id":
        if delta == 0:
            opts.append("hari ini")
        if delta == 1:
            opts.append("besok")
        if delta == 2:
            opts.append("lusa")
        if 0 < delta <= 6 and d.weekday() >= today.weekday():
            opts.append(f"hari {ID_DAYS[d.weekday()]}")
        start_next = today + timedelta(days=7 - today.weekday())
        if start_next <= d < start_next + timedelta(days=7):
            opts.append(f"{ID_DAYS[d.weekday()]} depan")
        opts += [f"tanggal {d.day}" if d.month == today.month or d.day < today.day else f"{d.day} {ID_MONTHS[d.month - 1]}",
                 f"{d.day} {ID_MONTHS[d.month - 1]}"]
    else:
        if delta == 0:
            opts.append("today")
        if delta == 1:
            opts.append("tomorrow")
        if 0 < delta <= 6:
            opts.append(EN_DAYS[d.weekday()])
            opts.append(f"this {EN_DAYS[d.weekday()]}")
        start_next = today + timedelta(days=7 - today.weekday())
        if start_next <= d < start_next + timedelta(days=7):
            opts.append(f"next {EN_DAYS[d.weekday()]}")
        if 2 <= delta <= 9:
            opts.append(f"in {delta} days")
        opts += [f"{EN_MONTHS[d.month - 1]} {d.day}", f"{d.day} {EN_MONTHS[d.month - 1]}", f"{d.day}/{d.month}"]
    return rng.choice(opts)


def say_time(t: time, lang: str, rng: random.Random) -> str:
    h12 = t.hour % 12 or 12
    if lang == "id":
        period = "pagi" if t.hour < 11 else ("siang" if t.hour < 15 else "sore")
        opts = [f"pukul {t.hour:02d}.{t.minute:02d}"]
        opts.append(f"jam {h12} {period}" if t.minute == 0 else f"jam {h12}.30 {period}")
        return rng.choice(opts)
    ampm = "am" if t.hour < 12 else "pm"
    opts = [f"{t.hour:02d}:{t.minute:02d}", f"{h12}:{t.minute:02d}{ampm}", f"{h12}:{t.minute:02d} {ampm}"]
    if t.minute == 0:
        opts += [f"{h12}{ampm}", f"{h12} {ampm}"]
        if 9 <= t.hour <= 11 or 13 <= t.hour <= 19:
            opts.append(f"at {h12}")
        if t.hour == 12:
            opts.append("noon")
    return rng.choice(opts)


def say_service(key: str, lang: str, rng: random.Random) -> str:
    return rng.choice((ID_SERVICE if lang == "id" else EN_SERVICE)[key])


def typo(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 5]
    if not idx:
        return text
    i = rng.choice(idx)
    w = list(words[i])
    j = rng.randrange(1, len(w) - 1)
    w[j], w[j + 1] = w[j + 1], w[j]
    words[i] = "".join(w)
    return " ".join(words)


# ------------------------------------------------------------ user simulator
class SimulatedUser:
    OFFSCRIPT_EN = ["hmm let me think", "what?", "sorry, my phone died", "is it raining there?", "ok wait",
                    "lol", "one sec"]
    OFFSCRIPT_ID = ["hmm bentar", "apa?", "tunggu ya", "wkwk", "sebentar kak"]

    def __init__(self, goal: Goal, today: date, rng: random.Random, typo_rate: float = 0.08,
                 offscript_rate: float = 0.0):
        self.offscript_rate = offscript_rate
        self._last_offscript = False
        self.g = goal
        self.today = today
        self.rng = rng
        self.typo_rate = typo_rate
        self.accepted_alternative = False
        self.used_alternative = False
        self._mismatch: str | None = None
        self.rephrases = 0
        self.given: set[str] = set(goal.upfront)

    def _maybe_typo(self, text: str) -> str:
        return typo(text, self.rng) if self.rng.random() < self.typo_rate else text

    def opening(self) -> str:
        g, r, lang = self.g, self.rng, self.g.lang
        if g.kind == "book":
            parts = []
            if "service" in g.upfront:
                parts.append(say_service(g.service, lang, r))
            if "stylist" in g.upfront and g.stylist:
                parts.append(("sama " if lang == "id" else "with ") + STYLISTS[g.stylist].name)
            if "date" in g.upfront:
                parts.append(say_date(g.date, self.today, lang, r))
            if "time" in g.upfront:
                parts.append(say_time(g.time, lang, r))
            body = " ".join(parts)
            if lang == "id":
                lead = r.choice(["mau booking", "saya mau pesan", "bisa reservasi", "aku mau booking"])
            else:
                lead = r.choice(["i'd like to book", "can i book", "book me in for", "hi, i want to schedule",
                                 "could i get an appointment for"])
            if not body:
                return self._maybe_typo(r.choice(["i'd like to make an appointment", "can i book an appointment?"])
                                        if lang == "en" else "saya mau buat janji")
            return self._maybe_typo(f"{lead} {body}".strip())
        if g.kind == "reschedule":
            if "date" in g.upfront:
                d, t = say_date(g.date, self.today, lang, r), say_time(g.time, lang, r)
                self.given |= {"date", "time"}
                return self._maybe_typo(f"tolong pindah jadwal saya ke {d} {t}" if lang == "id"
                                        else f"can i move my appointment to {d} at {t}")
            return self._maybe_typo("saya mau ganti jadwal" if lang == "id" else
                                    r.choice(["i need to reschedule my appointment", "can i change my booking?"]))
        if g.kind == "cancel":
            return self._maybe_typo("tolong batalkan booking saya" if lang == "id" else
                                    r.choice(["please cancel my appointment", "i need to cancel my booking"]))
        if g.kind == "handoff":
            return "saya mau bicara dengan admin" if lang == "id" else r.choice(
                ["can i talk to a real person", "i want to speak to a human please"])
        # faq
        en = {"faq_hours": "what time are you open on saturday", "faq_location": "where is the salon?",
              "faq_prices": f"how much is a {say_service(g.service, 'en', r)}",
              "faq_services": "what services do you have"}
        idn = {"faq_hours": "salon buka jam berapa", "faq_location": "alamat salonnya di mana",
               "faq_prices": f"harga {say_service(g.service, 'id', r)} berapa",
               "faq_services": "layanan apa saja yang ada"}
        return (idn if lang == "id" else en)[g.faq]

    def respond(self, reply, session_slots: dict) -> str | None:
        g, r, lang = self.g, self.rng, self.g.lang
        exp = reply.expecting
        if exp == "yes_no" and reply.state == "OFFER_HANDOFF":
            # a real user who still wants their task done declines the human and retries
            self._last_offscript = False
            return "tidak" if lang == "id" else "no"
        if exp is not None and not self._last_offscript and r.random() < self.offscript_rate:
            self._last_offscript = True
            return r.choice(self.OFFSCRIPT_ID if lang == "id" else self.OFFSCRIPT_EN)
        self._last_offscript = False
        if exp == "service":
            self.given.add("service")
            return self._maybe_typo(say_service(g.service, lang, r))
        if exp == "stylist":
            self.given.add("stylist")
            if g.stylist:
                return STYLISTS[g.stylist].name
            return r.choice(["siapa saja", "bebas"]) if lang == "id" else r.choice(["anyone", "no preference", "anyone is fine"])
        if exp == "date":
            if "date" in self.given and reply.state == "COLLECT" and g.kind in ("book", "reschedule") \
                    and session_slots.get("date") is None and self._bot_rejected_date(reply):
                g.date = self._next_open_day(g.date)
            self.given.add("date")
            text = say_date(g.date, self.today, lang, r)
            if g.kind == "reschedule" and "time" not in self.given:
                self.given.add("time")
                text += " " + say_time(g.time, lang, r)
            return text
        if exp == "time":
            if "time" in self.given and session_slots.get("time") is None and reply.quick_replies \
                    and self._bot_rejected_time(reply):
                # the bot explained why that time cannot work: take one of the times it suggested
                self.accepted_alternative = True
                return reply.quick_replies[0] if reply.quick_replies[0][0].isdigit() else "1"
            self.given.add("time")
            return say_time(g.time, lang, r)
        if exp == "option":
            alt = reply.quick_replies[0] if reply.quick_replies else "1"
            self.accepted_alternative = True
            return r.choice([alt, "the first one", "1"]) if lang == "en" else r.choice([alt, "yang pertama"])
        if exp == "appointment":
            return "1"
        if exp == "change":
            field_ = self._mismatch or "time"
            words = {"en": {"service": "the service", "stylist": "stylist", "date": "the date", "time": "time"},
                     "id": {"service": "layanan", "stylist": "stylist", "date": "tanggal", "time": "jam"}}
            return words[lang][field_]
        if exp is None and reply.state == "IDLE" and g.kind in ("book", "reschedule", "cancel") \
                and self.rephrases < 2:
            # the bot did not understand: rephrase the request (without typos)
            self.rephrases += 1
            saved, self.typo_rate = self.typo_rate, 0.0
            text = self.opening()
            self.typo_rate = saved
            return text
        if exp == "yes_no":
            if reply.state == "CONFIRM":
                ok = self._summary_matches(session_slots)
                return ("ya" if ok else "tidak") if lang == "id" else ("yes" if ok else "no")
            return "ya" if lang == "id" else "yes"
        return None

    def _bot_rejected_date(self, reply) -> bool:
        txt = reply.text.lower()
        return any(k in txt for k in ("closed", "tutup", "fully booked", "penuh", "doesn't work", "tidak bertugas"))

    def _bot_rejected_time(self, reply) -> bool:
        txt = reply.text.lower()
        return any(k in txt for k in ("pick a time that fits", "jam yang sesuai", "hour or half hour",
                                      "setengah jam", "already passed", "sudah lewat"))

    def _next_open_day(self, d: date) -> date:
        d += timedelta(days=1)
        while d.weekday() == 6:
            d += timedelta(days=1)
        return d

    def _summary_matches(self, sl: dict) -> bool:
        self._mismatch = self._find_mismatch(sl)
        return self._mismatch is None

    def _find_mismatch(self, sl: dict) -> str | None:
        g = self.g
        if g.kind == "book" and sl.get("service") != g.service:
            return "service"
        if self.accepted_alternative and sl.get("time") and sl.get("date"):
            # the user accepted a slot the bot offered: that slot becomes the goal
            hh, mm = map(int, sl["time"].split(":"))
            g.time = time(hh, mm)
            g.date = date.fromisoformat(sl["date"])
            self.accepted_alternative = False
            self.used_alternative = True
        if sl.get("date") != g.date.isoformat():
            return "date"
        if g.stylist and sl.get("resolved_stylist") != g.stylist:
            return "stylist"
        if sl.get("time") != g.time.strftime("%H:%M"):
            return "time"
        return None


# ------------------------------------------------------------------ goals
def _random_goal(rng: random.Random, dm: DialogueManager, user_id: str, today: date, now: datetime) -> Goal:
    kind = rng.choices(["book", "reschedule", "cancel", "faq", "handoff"], weights=[60, 14, 12, 9, 5])[0]
    lang = "id" if rng.random() < 0.2 else "en"
    service = rng.choice(list(SERVICES))
    if kind == "faq":
        return Goal("faq", lang, service=service, faq=rng.choice(["faq_hours", "faq_location", "faq_prices", "faq_services"]))
    if kind == "handoff":
        return Goal("handoff", lang)
    d = today + timedelta(days=rng.randint(1, 10))
    if d.weekday() == 6 and rng.random() < 0.7:
        d += timedelta(days=1)  # ~30% of Sunday goals stay, testing the closed-day path
    dur = SERVICES[service].duration
    close_h = 17 if d.weekday() == 5 else 19
    latest = close_h * 60 - dur
    minute = rng.randrange(9 * 60, max(9 * 60 + 1, latest + 1), 30)
    t = time(minute // 60, minute % 60)
    qualified = [k for k, s in STYLISTS.items() if service in s.skills and d.weekday() in s.workdays]
    stylist = rng.choice(qualified) if qualified and rng.random() < 0.5 else None
    goal = Goal(kind, lang, service, stylist, d, t)
    if kind == "book":
        goal.upfront = tuple(x for x in ("service", "stylist", "date", "time") if rng.random() < 0.5)
        if d.weekday() == 6 and "date" not in goal.upfront:
            goal.upfront = goal.upfront + ("date",)
        return goal
    # reschedule / cancel: create an existing appointment for this user first
    for _ in range(200):
        od = today + timedelta(days=rng.randint(1, 12))
        if od.weekday() == 6:
            continue
        stylist_old = rng.choice([k for k, s in STYLISTS.items() if service in s.skills])
        om = rng.randrange(9 * 60, 16 * 60, 30)
        start = datetime.combine(od, time(om // 60, om % 60))
        if dm.schedule.is_available(service, stylist_old, start, now):
            appt = dm.schedule.book(user_id, "Sim User", service, stylist_old, start, now)
            goal.appt_id = appt.id
            goal.stylist = stylist_old
            if goal.date.weekday() == 6:
                goal.date += timedelta(days=1)
            break
    if goal.appt_id is None:   # diary too full to create the pre-existing appointment
        goal.kind = "book"
        goal.upfront = ("service",)
        return goal
    goal.upfront = ("date",) if kind == "reschedule" and rng.random() < 0.4 else ()
    return goal


def _check_success(goal: Goal, dm: DialogueManager, user_id: str, last_reply, now: datetime) -> tuple[bool, str]:
    sched = dm.schedule
    if goal.kind == "book":
        appts = sched.upcoming_for_user(user_id, now)
        for a in appts:
            if a.service == goal.service and a.start == datetime.combine(goal.date, goal.time) and \
                    (goal.stylist is None or a.stylist_id == goal.stylist):
                return True, ""
        return False, "no matching booking in diary"
    if goal.kind == "reschedule":
        a = sched.get(goal.appt_id)  # type: ignore[arg-type]
        if a and a.status == "booked" and a.start == datetime.combine(goal.date, goal.time):
            return True, ""
        return False, "appointment not moved to goal slot"
    if goal.kind == "cancel":
        a = sched.get(goal.appt_id)  # type: ignore[arg-type]
        return (a is not None and a.status == "cancelled"), "appointment not cancelled"
    if goal.kind == "handoff":
        return last_reply.state == "HANDOFF", "no handoff"
    txt = last_reply.text
    expected = {
        "faq_hours": fmt_hours(goal.lang).split(",")[0],
        "faq_location": "Juniper Lane",
        "faq_prices": f"${SERVICES[goal.service].price}" if goal.service else "$",
        "faq_services": SERVICES["facial"].name(goal.lang),
    }[goal.faq]  # type: ignore[index]
    return expected in txt, f"FAQ answer missing '{expected}'"


def _is_fallback(bot_text: str) -> bool:
    low = bot_text.lower()
    return low.startswith(("sorry, i didn't", "maaf, saya belum", "maaf, saya kurang"))


def run_simulation(n: int = 300, seed: int = 7, typo_rate: float = 0.08, offscript_rate: float = 0.0,
                   block: int = 30) -> tuple[dict, list[DialogueResult]]:
    rng = random.Random(seed)
    today = SIM_NOW.date()
    results: list[DialogueResult] = []
    dm = None
    for i in range(n):
        if i % block == 0:
            # a fresh, seeded diary per block: one block ~ one busy day of chat traffic
            if dm is not None:
                dm.schedule.close()
            dm = build_bot(":memory:", clock=fixed_clock(SIM_NOW), use_env_llm=False)
        uid = f"sim-{i}"
        goal = _random_goal(rng, dm, uid, today, SIM_NOW)
        user = SimulatedUser(goal, today, rng, typo_rate, offscript_rate)
        goal_snapshot = asdict(goal)
        transcript = []
        text = user.opening()
        reply = None
        turns = 0
        while text is not None and turns < MAX_TURNS:
            turns += 1
            reply = dm.handle(uid, text, "Sim User", goal.lang)
            transcript.append({"user": text, "bot": reply.text, "state": reply.state, "intent": reply.intent})
            if reply.event or reply.state == "HANDOFF" or goal.kind == "faq":
                break
            sess = dm.sessions.get(uid, SIM_NOW)
            text = user.respond(reply, dict(sess.slots))
        ok, why = _check_success(goal, dm, uid, reply, SIM_NOW)
        results.append(DialogueResult(goal_snapshot, ok, turns, user.used_alternative or user.accepted_alternative, transcript,
                                      "" if ok else why))
    if dm is not None:
        dm.schedule.close()
    by_kind: dict[str, dict] = {}
    for r in results:
        k = r.goal["kind"]
        d = by_kind.setdefault(k, {"n": 0, "success": 0, "turns": []})
        d["n"] += 1
        d["success"] += int(r.success)
        d["turns"].append(r.turns)
    summary = {
        "dialogues": n,
        "seed": seed,
        "typo_rate": typo_rate,
        "offscript_rate": offscript_rate,
        "diary_reset_every": block,
        "task_success_rate": round(sum(r.success for r in results) / n, 4),
        "avg_turns_all": round(sum(r.turns for r in results) / n, 2),
        "avg_turns_successful": round(sum(r.turns for r in results if r.success) / max(1, sum(r.success for r in results)), 2),
        "bot_turns": sum(len(r.transcript) for r in results),
        "fallback_turn_rate": round(
            sum(_is_fallback(t["bot"]) for r in results for t in r.transcript)
            / max(1, sum(len(r.transcript) for r in results)), 4),
        "handoff_offered_dialogues": sum(any(t["state"] == "OFFER_HANDOFF" for t in r.transcript) for r in results),
        "alternative_accepted_share": round(sum(r.accepted_alternative for r in results) / n, 4),
        "by_goal": {k: {"n": v["n"], "success_rate": round(v["success"] / v["n"], 4),
                        "avg_turns": round(sum(v["turns"]) / v["n"], 2)} for k, v in sorted(by_kind.items())},
        "language_split": {lang: sum(1 for r in results if r.goal["lang"] == lang) for lang in ("en", "id")},
    }
    return summary, results


def evaluate_intents() -> dict:
    clf = IntentClassifier.from_data()
    rows = load_utterances("utterances_test.csv")
    y = [r["intent"] for r in rows]
    model_pred = [clf.predict_model(r["text"])[0] for r in rows]
    full_pred = [clf.classify(r["text"]).intent for r in rows]
    labels = sorted(set(y))
    return {
        "test_size": len(rows),
        "train_size": len(load_utterances("utterances_train.csv")),
        "split": "template-level hold-out (test phrasings never seen in training)",
        "model_only_accuracy": round(accuracy_score(y, model_pred), 4),
        "model_only_macro_f1": round(f1_score(y, model_pred, average="macro"), 4),
        "with_threshold_and_keyword_fallback_accuracy": round(accuracy_score(y, full_pred), 4),
        "with_fallback_macro_f1": round(f1_score(y, full_pred, average="macro", labels=labels), 4),
        "unknown_rate": round(sum(p == "unknown" for p in full_pred) / len(rows), 4),
        "per_language_accuracy": {
            lang: round(accuracy_score([a for a, r in zip(y, rows) if r["lang"] == lang],
                                       [p for p, r in zip(full_pred, rows) if r["lang"] == lang]), 4)
            for lang in ("en", "id")
        },
        "labels": labels,
        "confusion_matrix": confusion_matrix(y, model_pred, labels=labels).tolist(),
        "report": classification_report(y, model_pred, labels=labels, output_dict=True, zero_division=0),
    }


# -------------------------------------------------------------- scripted
SCRIPTED: list[dict] = [
    {"name": "01_book_all_in_one_en", "lang": "en",
     "turns": ["Hi", "Can I book a haircut with Mira tomorrow at 11:30am?", "yes"],
     "expect": {"event": "booked"}},
    {"name": "02_book_step_by_step_en", "lang": "en",
     "turns": ["I'd like to make an appointment", "a manicure", "anyone is fine", "thursday", "2pm", "yes"],
     "expect": {"event": "booked"}},
    {"name": "03_slot_taken_alternatives_en", "lang": "en",
     "turns": ["book a cut and style with Mira tomorrow at 3pm", "2", "yes"],
     "expect": {"event": "booked"}},
    {"name": "04_closed_sunday_then_monday_en", "lang": "en",
     "turns": ["I want a facial on sunday", "Sasha", "next monday", "10am", "1", "yes"],
     "expect": {"event": "booked"}},
    {"name": "05_change_time_at_confirmation_en", "lang": "en",
     "turns": ["book a men's cut with Theo on friday at 10am", "no", "time", "3pm", "yes"],
     "expect": {"event": "booked"}},
    {"name": "06_faq_mid_booking_en", "lang": "en",
     "turns": ["I need highlights", "how much are highlights?", "Sasha", "dec 30", "4pm", "yes"],
     "expect": {"event": "booked"}},
    {"name": "07_reschedule_en", "lang": "en", "preset": [("colour", "sasha", 2, "10:00")],
     "turns": ["I need to reschedule my appointment", "next wednesday at 9am", "yes"],
     "expect": {"event": "rescheduled"}},
    {"name": "08_cancel_two_appointments_en", "lang": "en",
     "preset": [("pedicure", "dion", 1, "11:00"), ("facial", "dion", 3, "15:00")],
     "turns": ["please cancel my appointment", "2", "yes"],
     "expect": {"event": "cancelled"}},
    {"name": "09_handoff_en", "lang": "en",
     "turns": ["hi", "this is confusing, can I talk to a real person?", "hello?", "bot"],
     "expect": {"handoff_seen": True, "final_state": "IDLE"}},
    {"name": "10_book_id", "lang": "id",
     "turns": ["Halo", "mau booking potong rambut besok jam 3 sore", "siapa saja", "ya"],
     "expect": {"event": "booked"}},
    {"name": "11_reschedule_id", "lang": "id", "preset": [("manicure", "dion", 3, "13:00")],
     "turns": ["saya mau ganti jadwal", "jumat depan jam 10 pagi", "iya"],
     "expect": {"event": "rescheduled"}},
    {"name": "12_unknown_then_offer_handoff_en", "lang": "en",
     "turns": ["purple monkey dishwasher", "zzzz qqq", "yes"],
     "expect": {"final_state": "HANDOFF"}},
    {"name": "13_unqualified_stylist_en", "lang": "en",
     "turns": ["book a pedicure with Mira", "Dion", "tomorrow", "noon", "yes"],
     "expect": {"event": "booked"}},
    {"name": "14_faq_only_en", "lang": "en",
     "turns": ["what are your opening hours?", "where are you located?", "thanks", "bye"],
     "expect": {"final_state": "IDLE"}},
]


def run_scripted(dm: DialogueManager | None = None, now: datetime = SIM_NOW) -> list[dict]:
    dm = dm or build_bot(":memory:", clock=fixed_clock(now), use_env_llm=False)
    out = []
    for sc in SCRIPTED:
        uid = f"script-{sc['name']}"
        for service, stylist, offset, hhmm in sc.get("preset", []):
            hh, mm = map(int, hhmm.split(":"))
            start = datetime.combine(now.date() + timedelta(days=offset), time(hh, mm))
            # free the slot if a seeded booking sits there, so presets are deterministic
            for a in dm.schedule.all_booked():
                if a.stylist_id == stylist and a.start < start + timedelta(minutes=SERVICES[service].duration) and a.end > start:
                    dm.schedule.cancel(a.id, a.user_id, now)
            dm.schedule.book(uid, "Scripted User", service, stylist, start, now)
        log, events, handoff_seen, last = [], [], False, None
        for t in sc["turns"]:
            last = dm.handle(uid, t, "Ana" if sc["lang"] == "en" else "Sari", sc["lang"])
            log.append({"user": t, "bot": last.text, "state": last.state, "intent": last.intent,
                        "confidence": round(last.confidence, 2), "quick_replies": last.quick_replies})
            if last.event:
                events.append(last.event["type"])
            handoff_seen = handoff_seen or last.handoff
        exp = sc["expect"]
        ok = True
        if "event" in exp:
            ok &= exp["event"] in events
        if "final_state" in exp:
            ok &= last is not None and last.state == exp["final_state"]
        if exp.get("handoff_seen"):
            ok &= handoff_seen
        out.append({"name": sc["name"], "lang": sc["lang"], "passed": bool(ok), "events": events, "log": log})
    return out


def transcript_text(result: dict) -> str:
    lines = [f"# {result['name']}  ({'PASS' if result['passed'] else 'FAIL'})", ""]
    for turn in result["log"]:
        lines.append(f"USER: {turn['user']}")
        for i, line in enumerate(turn["bot"].split("\n")):
            lines.append(("BOT:  " if i == 0 else "      ") + line)
        lines.append(f"      [state={turn['state']} intent={turn['intent']} conf={turn['confidence']}]")
        lines.append("")
    return "\n".join(lines)


def save_json(obj, name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, ensure_ascii=False)


