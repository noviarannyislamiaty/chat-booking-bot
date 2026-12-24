"""Finite-state dialogue manager.

States
------
IDLE            no task in progress
COLLECT         filling slots for flow "book" or "reschedule"
CONFIRM         waiting for yes/no on a booking or reschedule summary
SELECT_APPT     user has several appointments; waiting for which one
CANCEL_CONFIRM  waiting for yes/no on a cancellation
OFFER_HANDOFF   bot offered a human; waiting for yes/no
HANDOFF         a human owns the conversation; bot stays silent except for 'bot'
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Callable

from .config import ANY_STYLIST, MAX_DAYS_AHEAD, SERVICES, STYLISTS
from .nlu.dates import parse_time
from .nlu.intent import IntentClassifier, IntentResult, keyword_intent
from .nlu.slots import Slots, extract_slots
from .schedule import Appointment, BookingError, Schedule, Slot
from .sessions import Session, SessionStore
from .templates import (detect_language, fmt_date, fmt_hours, fmt_price, fmt_time, fmt_when,
                        lang_or_default, render, service_examples)

IDLE, COLLECT, CONFIRM, SELECT_APPT = "IDLE", "COLLECT", "CONFIRM", "SELECT_APPT"
CANCEL_CONFIRM, OFFER_HANDOFF, HANDOFF = "CANCEL_CONFIRM", "OFFER_HANDOFF", "HANDOFF"

HANDOFF_MIN_CONFIDENCE = 0.70

_RESET_RE = re.compile(r"^\s*(start over|restart|reset|mulai (lagi|dari awal)|ulang( dari awal)?)\s*[.!]?\s*$")
_BOT_RE = re.compile(r"^\s*(bot|menu|back to (the )?bot|kembali( ke bot)?)\s*[.!]?\s*$")
_YES_WORDS = (r"y|yes|yeah|yep|yup|sure|ok|okay|confirm\w*|correct|right|perfect|sounds good|go ahead|great|"
              r"please do|do it|book it|that works|works for me|absolutely|definitely|ya|iya|oke|betul|benar|bener|"
              r"boleh|sip|setuju|lanjut\w*|siap|please|thanks|thank you|kak|dong|ya kak")
_YES_RE = re.compile(rf"^\s*(?:{_YES_WORDS})(?:[\s,!.]+(?:{_YES_WORDS}))*[\s!.]*$")
_HESITATION_RE = re.compile(r"\b(wait|hold on|hmm+|let me think|one sec|a sec|not sure|maybe|idk|tunggu|bentar|"
                            r"sebentar|nanti dulu|mikir|ragu)\b")
_NO_RE = re.compile(r"^\s*(n|no|nope|nah|not|don'?t|never ?mind|forget it|tidak|nggak|gak|enggak|bukan|jangan|"
                    r"gak jadi|nggak jadi|tidak usah|ga usah)\b")
_APPT_WORDS = re.compile(r"\b(appointment|booking|reservation|janji|reservasi|jadwal)\b")
_CHANGE_FIELD = {
    "service": re.compile(r"\b(service|treatment|layanan)\b"),
    "stylist": re.compile(r"\b(stylist|person|someone else|orang)\b"),
    "date": re.compile(r"\b(date|day|tanggal|hari)\b"),
    "time": re.compile(r"\b(time|hour|jam|waktu)\b"),
}


@dataclass
class BotReply:
    messages: list[str]
    quick_replies: list[str] = field(default_factory=list)
    state: str = IDLE
    intent: str = "unknown"
    confidence: float = 0.0
    intent_source: str = "none"
    expecting: str | None = None
    handoff: bool = False
    event: dict | None = None      # {"type": "booked"|"rescheduled"|"cancelled", "appointment_id": ..}
    lang: str = "en"

    @property
    def text(self) -> str:
        return "\n".join(self.messages)

    def to_dict(self) -> dict:
        return {
            "replies": [{"type": "text", "text": m} for m in self.messages],
            "quick_replies": self.quick_replies,
            "state": self.state,
            "intent": self.intent,
            "confidence": round(self.confidence, 3),
            "intent_source": self.intent_source,
            "expecting": self.expecting,
            "handoff": self.handoff,
            "event": self.event,
            "lang": self.lang,
        }


class DialogueManager:
    def __init__(self, schedule: Schedule, sessions: SessionStore, classifier: IntentClassifier,
                 clock: Callable[[], datetime] = datetime.now):
        self.schedule = schedule
        self.sessions = sessions
        self.nlu = classifier
        self.clock = clock

    # ================================================================ entry
    def handle(self, user_id: str, text: str, name: str | None = None, locale: str | None = None) -> BotReply:
        now = self.clock().replace(second=0, microsecond=0)
        s = self.sessions.get(user_id, now)
        if name:
            s.name = name
        if s.turns == 0 and locale:
            s.lang = lang_or_default(locale[:2].lower())
        s.lang = detect_language(text, default=s.lang)
        s.turns += 1
        reply = self._dispatch(s, (text or "").strip(), now)
        reply.state = s.state
        reply.expecting = s.expecting
        reply.lang = s.lang
        self.sessions.save(s, now)
        return reply

    def handle_non_text(self, user_id: str, locale: str | None = None) -> BotReply:
        lang = lang_or_default((locale or "en")[:2])
        return BotReply([render("non_text", lang)], lang=lang)

    def release_handoff(self, user_id: str) -> None:
        now = self.clock()
        s = self.sessions.get(user_id, now)
        self.schedule.close_handoffs(user_id)
        s.reset_task()
        self.sessions.save(s, now)

    # ============================================================= dispatch
    def _dispatch(self, s: Session, text: str, now: datetime) -> BotReply:
        low = text.lower()
        if s.state == HANDOFF:
            if _BOT_RE.match(low):
                self.schedule.close_handoffs(s.user_id)
                s.reset_task()
                return BotReply([render("reset", s.lang)])
            return BotReply([render("handoff_waiting", s.lang)], handoff=True)
        if _RESET_RE.match(low):
            s.reset_task()
            return BotReply([render("reset", s.lang)])

        nlu = self.nlu.classify(text)
        slots = extract_slots(text, now)
        if s.expecting == "time" and slots.time is None:
            m = re.fullmatch(r"\s*(\d{1,2})(?:[:.](\d{2}))?\s*", low)
            if m and not s.alternatives:
                slots.time, _ = parse_time(f"at {low.strip()}") if not m[2] else parse_time(low)

        if nlu.intent == "handoff" and nlu.source != "keyword" and nlu.confidence < HANDOFF_MIN_CONFIDENCE \
                and keyword_intent(text) != "handoff":
            # handing a customer to staff is costly; weak model guesses ("hmm let me think") don't count
            nlu = IntentResult("unknown", nlu.confidence, "none")
        if nlu.intent == "handoff":
            reply = self._handoff(s, text, "user_request", now)
        else:
            handler = {
                IDLE: self._on_idle, COLLECT: self._on_collect, CONFIRM: self._on_confirm,
                SELECT_APPT: self._on_select, CANCEL_CONFIRM: self._on_cancel_confirm,
                OFFER_HANDOFF: self._on_offer_handoff,
            }[s.state]
            reply = handler(s, text, nlu, slots, now)
        reply.intent, reply.confidence, reply.intent_source = nlu.intent, nlu.confidence, nlu.source
        return reply

    # =========================================================== helpers
    @staticmethod
    def _yes_no(text: str, nlu: IntentResult) -> str | None:
        """Strict yes/no: a booking is only committed on an unambiguous yes."""
        low = text.lower().strip()
        if _HESITATION_RE.search(low):
            return None
        if _NO_RE.match(low) or (nlu.intent == "deny" and nlu.confidence >= 0.6):
            return "no"
        if _YES_RE.match(low) or (nlu.intent == "affirm" and nlu.confidence >= 0.85):
            return "yes"
        return None

    @staticmethod
    def _has_booking_info(slots: Slots) -> bool:
        return any([slots.service, slots.stylist, slots.date, slots.time])

    def _merge(self, s: Session, slots: Slots) -> None:
        if slots.service:
            s.slots["service"] = slots.service
        if slots.stylist:
            s.slots["stylist"] = slots.stylist
            s.slots.pop("hint", None)
            s.stylist_asked = True
        if slots.date:
            s.slots["date"] = slots.date.isoformat()
        if slots.time:
            s.slots["time"] = slots.time.strftime("%H:%M")

    def _pick_alternative(self, s: Session, slots: Slots) -> bool:
        """Apply a numbered or time-matched choice from offered alternatives."""
        if not s.alternatives:
            return False
        chosen = None
        if slots.option and 1 <= slots.option <= len(s.alternatives) and not slots.date:
            chosen = s.alternatives[slots.option - 1]
        elif slots.time:
            for alt in s.alternatives:
                start = datetime.fromisoformat(alt["start"])
                if start.time() == slots.time and (slots.date is None or slots.date == start.date()):
                    chosen = alt
                    break
        if chosen is None:
            return False
        start = datetime.fromisoformat(chosen["start"])
        s.slots["date"] = start.date().isoformat()
        s.slots["time"] = start.strftime("%H:%M")
        s.slots["hint"] = chosen["stylist"]
        s.alternatives = []
        return True

    def _options_text(self, alts: list[Slot], lang: str) -> str:
        return "\n".join(f"{i}. {fmt_when(a.start, lang)} ({a.stylist_name})" for i, a in enumerate(alts, 1))

    @staticmethod
    def _spread(slots: list[Slot], n: int = 4) -> list[Slot]:
        if len(slots) <= n:
            return slots
        step = (len(slots) - 1) / (n - 1)
        return [slots[round(i * step)] for i in range(n)]

    def _stylist_names(self, keys: list[str], lang: str) -> str:
        names = [STYLISTS[k].name for k in keys]
        if len(names) <= 1:
            return "".join(names)
        joiner = " dan " if lang == "id" else " and "
        return ", ".join(names[:-1]) + joiner + names[-1]

    def _with_stylist(self, stylist: str, lang: str) -> str:
        if stylist == ANY_STYLIST:
            return ""
        return f" {'dengan' if lang == 'id' else 'with'} {STYLISTS[stylist].name}"

    # ======================================================== state: IDLE
    def _on_idle(self, s: Session, text: str, nlu: IntentResult, slots: Slots, now: datetime) -> BotReply:
        intent = nlu.intent
        lang = s.lang
        if intent == "affirm" and s.offer.get("type") == "book":
            service = s.offer.get("service")
            s.reset_task()
            s.flow, s.state = "book", COLLECT
            if service:
                s.slots["service"] = service
            return self._advance(s, now)
        if intent == "deny" and s.offer:
            s.offer = {}
            return BotReply([render("booking_aborted", lang)])
        if intent in ("book", "inform") or (intent in ("unknown", "affirm") and self._has_booking_info(slots)):
            s.reset_task()
            s.flow, s.state = "book", COLLECT
            self._merge(s, slots)
            return self._advance(s, now)
        if intent in ("reschedule", "cancel"):
            return self._start_appt_flow(s, intent, slots, now)
        if intent == "check_booking":
            appts = self.schedule.upcoming_for_user(s.user_id, now)
            if not appts:
                s.offer = {"type": "book"}
                return BotReply([render("no_appointments", lang)], ["Yes", "No"] if lang == "en" else ["Ya", "Tidak"])
            return BotReply([render("list_appointments", lang, items=self._appt_list(appts, lang))])
        if intent.startswith("faq_"):
            return self._faq(s, intent, slots)
        if intent == "greet":
            s.fallback_count = 0
            name = s.name or ("there" if lang == "en" else "Kak")
            qr = ["Book", "Reschedule", "Cancel", "Opening hours", "Prices"] if lang == "en" else \
                ["Booking", "Ganti jadwal", "Batal", "Jam buka", "Harga"]
            return BotReply([render("greeting", lang, name=name)], qr)
        if intent == "thanks":
            return BotReply([render("thanks", lang)])
        if intent == "goodbye":
            s.reset_task()
            return BotReply([render("goodbye", lang)])
        return self._fallback(s, text, now)

    def _fallback(self, s: Session, text: str, now: datetime) -> BotReply:
        s.fallback_count += 1
        if s.fallback_count >= 2:
            s.state = OFFER_HANDOFF
            s.expecting = "yes_no"
            return BotReply([render("offer_handoff", s.lang)], ["Yes", "No"] if s.lang == "en" else ["Ya", "Tidak"])
        return BotReply([render("fallback", s.lang)])

    def _faq(self, s: Session, intent: str, slots: Slots) -> BotReply:
        lang = s.lang
        if intent == "faq_hours":
            return BotReply([render("hours", lang, hours=fmt_hours(lang))])
        if intent == "faq_location":
            return BotReply([render("location", lang)])
        if intent == "faq_prices":
            if slots.service:
                sv = SERVICES[slots.service]
                s.offer = {"type": "book", "service": sv.key}
                return BotReply([render("prices_one", lang, service=sv.name(lang), price=fmt_price(sv.price),
                                        duration=sv.duration)])
            items = "\n".join(f"- {sv.name(lang)}: {fmt_price(sv.price)} ({sv.duration} min)" for sv in SERVICES.values())
            return BotReply([render("prices_all", lang, items=items)])
        # faq_services
        if slots.service:
            sv = SERVICES[slots.service]
            s.offer = {"type": "book", "service": sv.key}
            return BotReply([render("services_one", lang, service=sv.name(lang), duration=sv.duration,
                                    price=fmt_price(sv.price))], ["Yes", "No"] if lang == "en" else ["Ya", "Tidak"])
        s.offer = {"type": "book"}
        return BotReply([render("services_all", lang, items=", ".join(sv.name(lang) for sv in SERVICES.values()))])

    def _handoff(self, s: Session, text: str, reason: str, now: datetime) -> BotReply:
        ticket = self.schedule.open_handoff(s.user_id, reason, text, now)
        s.reset_task()
        s.state = HANDOFF
        return BotReply([render("handoff", s.lang, ticket=ticket)], handoff=True)

    # ===================================================== state: COLLECT
    def _switch_task(self, s: Session, text: str, nlu: IntentResult, slots: Slots, now: datetime) -> BotReply | None:
        """Let the user jump to another task in the middle of a flow."""
        intent = nlu.intent
        if nlu.source not in ("model", "keyword", "keyword-guard"):
            return None
        if intent == "check_booking" or (intent == "reschedule" and s.flow != "reschedule") or \
                (intent == "cancel" and _APPT_WORDS.search(text.lower())):
            s.reset_task()
            return self._on_idle(s, text, nlu, slots, now)
        return None

    def _alternatives_prompt(self, s: Session) -> BotReply:
        alts = [Slot(a["stylist"], datetime.fromisoformat(a["start"])) for a in s.alternatives]
        s.expecting = "option"
        prefix = "Please reply with 1-{n} or another time." if s.lang == "en" else "Balas dengan nomor 1-{n} atau jam lain."
        return BotReply([prefix.format(n=len(alts)) + "\n" + self._options_text(alts, s.lang)],
                        [str(i) for i in range(1, len(alts) + 1)])

    def _on_collect(self, s: Session, text: str, nlu: IntentResult, slots: Slots, now: datetime) -> BotReply:
        switched = self._switch_task(s, text, nlu, slots, now)
        if switched is not None:
            return switched
        if s.alternatives and slots.option is None and not self._has_booking_info(slots) \
                and self._yes_no(text, nlu) == "yes":
            slots.option = 1  # "yes / ok / that works" accepts the first suggestion
        if s.alternatives and self._yes_no(text, nlu) == "no" and not self._has_booking_info(slots):
            s.alternatives = []
            s.expecting = "change"
            return BotReply([render("what_to_change", s.lang)])
        has_info = self._has_booking_info(slots) or (slots.option is not None and s.alternatives)
        faq_turn = nlu.intent.startswith("faq_") and nlu.source in ("model", "keyword") \
            and not (slots.date or slots.time or slots.stylist) and s.expecting != "change"
        if not has_info or faq_turn:
            if faq_turn:
                faq = self._faq(s, nlu.intent, slots)
                s.offer = {}
                if s.expecting == "stylist":
                    s.stylist_asked = False
                if s.alternatives:
                    alt = self._alternatives_prompt(s)
                    faq.messages.append(render("resume_booking", s.lang) + alt.messages[0])
                    faq.quick_replies = alt.quick_replies
                    return faq
                nxt = self._advance(s, now)
                faq.messages.append(render("resume_booking", s.lang) + nxt.messages[0])
                faq.messages.extend(nxt.messages[1:])
                faq.quick_replies = nxt.quick_replies
                return faq
            if nlu.intent in ("deny", "cancel", "goodbye") or _NO_RE.match(text.lower()):
                s.reset_task()
                return BotReply([render("booking_aborted", s.lang)])
            if s.expecting == "change":
                low = text.lower()
                for fld, rx in _CHANGE_FIELD.items():
                    if rx.search(low):
                        if fld == "stylist":
                            s.slots.pop("stylist", None)
                            s.slots.pop("hint", None)
                            s.stylist_asked = False
                        elif fld == "date":
                            s.slots.pop("date", None)
                            s.slots.pop("time", None)
                        else:
                            s.slots.pop(fld, None)
                        return self._advance(s, now)
                return BotReply([render("what_to_change", s.lang)])
            if s.expecting == "stylist" and nlu.intent in ("affirm",):
                s.slots["stylist"] = ANY_STYLIST
                return self._advance(s, now)
            s.fallback_count += 1
            if s.fallback_count >= 3:
                s.state, s.expecting = OFFER_HANDOFF, "yes_no"
                return BotReply([render("offer_handoff", s.lang)])
            if s.alternatives:
                return self._alternatives_prompt(s)
            nxt = self._advance(s, now)
            nxt.messages.insert(0, render("fallback", s.lang).split(".")[0] + ".")
            return nxt
        s.fallback_count = 0
        if not self._pick_alternative(s, slots):
            if s.alternatives and (slots.date or slots.time):
                s.alternatives = []
            if s.flow == "reschedule":
                slots.service = None  # the service of an existing appointment is fixed
            self._merge(s, slots)
        return self._advance(s, now)

    def _advance(self, s: Session, now: datetime) -> BotReply:
        """Ask for the next missing slot, validate, check availability, or move to CONFIRM."""
        lang = s.lang
        sl = s.slots
        yes_no = ["Yes", "No"] if lang == "en" else ["Ya", "Tidak"]

        service_key = sl.get("service")
        if not service_key:
            s.expecting = "service"
            qr = [SERVICES[k].name(lang) for k in ("cut_style", "mens_cut", "colour", "manicure", "facial")]
            return BotReply([render("ask_service", lang, examples=service_examples(lang))], qr)
        service = SERVICES[service_key]
        stylist = sl.get("stylist")
        day = date.fromisoformat(sl["date"]) if sl.get("date") else None

        if stylist and stylist != ANY_STYLIST and service_key not in STYLISTS[stylist].skills:
            bad = STYLISTS[stylist].name
            sl.pop("stylist", None)
            s.expecting = "stylist"
            qualified = self.schedule.qualified_stylists(service_key)
            return BotReply([render("not_qualified", lang, stylist=bad, service=service.name(lang),
                                    stylists=self._stylist_names(qualified, lang))],
                            [STYLISTS[k].name for k in qualified] + ["Anyone" if lang == "en" else "Siapa saja"])

        if not stylist and not s.stylist_asked:
            s.stylist_asked = True
            s.expecting = "stylist"
            qualified = self.schedule.qualified_stylists(service_key, day)
            if not qualified:
                qualified = self.schedule.qualified_stylists(service_key)
            key = "ask_stylist" if day else "ask_stylist_nodate"
            return BotReply([render(key, lang, service=service.name(lang),
                                    stylists=self._stylist_names(qualified, lang))],
                            [STYLISTS[k].name for k in qualified] + ["Anyone" if lang == "en" else "Siapa saja"])
        stylist = stylist or ANY_STYLIST
        sl["stylist"] = stylist

        if day is None:
            s.expecting = "date"
            qr = ["Today", "Tomorrow", "Next Monday"] if lang == "en" else ["Hari ini", "Besok", "Senin depan"]
            return BotReply([render("ask_date", lang)], qr)

        # ---- validate the day
        if day < now.date():
            sl.pop("date", None)
            sl.pop("time", None)
            s.expecting = "date"
            return BotReply([render("in_past", lang)])
        if day > now.date() + timedelta(days=MAX_DAYS_AHEAD):
            sl.pop("date", None)
            s.expecting = "date"
            return BotReply([render("too_far", lang, days=MAX_DAYS_AHEAD)])
        if self.schedule.opening_hours(day) is None:
            sl.pop("date", None)
            s.expecting = "date"
            return BotReply([render("closed_day", lang, date=fmt_date(day, lang), hours=fmt_hours(lang))])
        if stylist != ANY_STYLIST and day.weekday() not in STYLISTS[stylist].workdays:
            sl.pop("date", None)
            s.expecting = "date"
            return BotReply([render("stylist_off", lang, stylist=STYLISTS[stylist].name, date=fmt_date(day, lang))])

        exclude = s.target_appt if s.flow == "reschedule" else None
        free = self.schedule.free_slots(service_key, day, stylist, now, exclude)
        if not sl.get("time"):
            if not free:
                sl.pop("date", None)
                s.expecting = "date"
                return BotReply([render("day_full", lang, date=fmt_date(day, lang), service=service.name(lang),
                                        with_stylist=self._with_stylist(stylist, lang))])
            shown = self._spread(free)
            s.expecting = "time"
            times = ", ".join(fmt_time(x.start.time(), lang) for x in shown)
            return BotReply([render("ask_time", lang, date=fmt_date(day, lang), times=times)],
                            [fmt_time(x.start.time(), lang) for x in shown])

        hh, mm = map(int, sl["time"].split(":"))
        start = datetime.combine(day, time(hh, mm))
        try:
            self.schedule.validate(service_key, stylist if stylist != ANY_STYLIST else
                                   (self.schedule.qualified_stylists(service_key, day) or [""])[0], start, now)
        except BookingError as e:
            sl.pop("time", None)
            s.expecting = "time"
            times = ", ".join(fmt_time(x.start.time(), lang) for x in self._spread(free, 3)) or "-"
            if e.code == "in_past":
                return BotReply([render("in_past", lang)])
            if e.code == "off_grid":
                return BotReply([render("off_grid", lang, times=times)])
            if e.code == "outside_hours":
                open_t, close_t = self.schedule.opening_hours(day)  # type: ignore[misc]
                return BotReply([render("outside_hours", lang, date=fmt_date(day, lang), open=fmt_time(open_t, lang),
                                        close=fmt_time(close_t, lang), service=service.name(lang),
                                        duration=service.duration, times=times)])
            # any other rule violation: fall through to availability search below
            sl["time"] = start.strftime("%H:%M")

        slot = None
        hint = sl.get("hint")
        if hint and self.schedule.is_available(service_key, hint, start, now, exclude):
            slot = Slot(hint, start)
        if slot is None:
            slot = self.schedule.find_slot(service_key, stylist, start, now, exclude)
        if slot is None:
            alts = self.schedule.alternatives(service_key, stylist, start, now, exclude_id=exclude)
            sl.pop("time", None)
            if not alts:
                s.state, s.expecting = OFFER_HANDOFF, "yes_no"
                return BotReply([render("no_alternatives", lang, when=fmt_when(start, lang))], yes_no)
            s.alternatives = [{"stylist": a.stylist_id, "start": a.start.isoformat()} for a in alts]
            s.expecting = "option"
            return BotReply([render("unavailable", lang, when=fmt_when(start, lang),
                                    with_stylist=self._with_stylist(stylist, lang),
                                    options=self._options_text(alts, lang))],
                            [str(i) for i in range(1, len(alts) + 1)])

        sl["resolved_stylist"] = slot.stylist_id
        s.state, s.expecting = CONFIRM, "yes_no"
        if s.flow == "reschedule":
            appt = self.schedule.get(s.target_appt)  # type: ignore[arg-type]
            return BotReply([render("confirm_reschedule", lang, service=service.name(lang),
                                    old=fmt_when(appt.start, lang), new=fmt_when(start, lang),
                                    stylist=slot.stylist_name)], yes_no)
        return BotReply([render("confirm_booking", lang, service=service.name(lang), stylist=slot.stylist_name,
                                when=fmt_when(start, lang), duration=service.duration,
                                price=fmt_price(service.price))], yes_no)

    # ===================================================== state: CONFIRM
    def _on_confirm(self, s: Session, text: str, nlu: IntentResult, slots: Slots, now: datetime) -> BotReply:
        switched = self._switch_task(s, text, nlu, slots, now)
        if switched is not None:
            return switched
        if self._has_booking_info(slots):
            s.state = COLLECT
            if s.flow == "reschedule":
                slots.service = None
            if slots.date and not slots.time:
                s.slots.pop("time", None)
            self._merge(s, slots)
            s.slots.pop("resolved_stylist", None)
            return self._advance(s, now)
        if nlu.intent.startswith("faq_") and nlu.source in ("model", "keyword"):
            faq = self._faq(s, nlu.intent, slots)
            s.offer = {}
            s.state = COLLECT
            nxt = self._advance(s, now)
            faq.messages.append(render("resume_booking", s.lang) + nxt.messages[0])
            faq.quick_replies = nxt.quick_replies
            return faq
        answer = self._yes_no(text, nlu)
        if answer == "yes":
            return self._commit(s, now)
        if answer == "no":
            s.state, s.expecting = COLLECT, "change"
            return BotReply([render("what_to_change", s.lang)])
        return BotReply([render("confirm_yes_no", s.lang)], ["Yes", "No"] if s.lang == "en" else ["Ya", "Tidak"])

    def _commit(self, s: Session, now: datetime) -> BotReply:
        lang = s.lang
        sl = s.slots
        day = date.fromisoformat(sl["date"])
        hh, mm = map(int, sl["time"].split(":"))
        start = datetime.combine(day, time(hh, mm))
        stylist = sl["resolved_stylist"]
        service = SERVICES[sl["service"]]
        try:
            if s.flow == "reschedule":
                appt = self.schedule.reschedule(s.target_appt, s.user_id, start, now, new_stylist=stylist)  # type: ignore[arg-type]
                event = {"type": "rescheduled", "appointment_id": appt.id}
                msg = render("rescheduled", lang, service=service.name(lang), when=fmt_when(appt.start, lang),
                             stylist=STYLISTS[appt.stylist_id].name, ref=appt.id)
            else:
                appt = self.schedule.book(s.user_id, s.name, service.key, stylist, start, now)
                event = {"type": "booked", "appointment_id": appt.id}
                msg = render("booked", lang, service=service.name(lang), stylist=STYLISTS[stylist].name,
                             when=fmt_when(start, lang), ref=appt.id)
        except BookingError:
            # Someone else took the slot between confirmation prompt and commit.
            exclude = s.target_appt if s.flow == "reschedule" else None
            alts = self.schedule.alternatives(service.key, sl.get("stylist", ANY_STYLIST), start, now, exclude_id=exclude)
            s.state = COLLECT
            sl.pop("time", None)
            sl.pop("resolved_stylist", None)
            s.alternatives = [{"stylist": a.stylist_id, "start": a.start.isoformat()} for a in alts]
            s.expecting = "option"
            return BotReply([render("slot_taken_race", lang, options=self._options_text(alts, lang))],
                            [str(i) for i in range(1, len(alts) + 1)])
        s.reset_task()
        return BotReply([msg], event=event)

    # ================================================ appointment selection
    def _appt_list(self, appts: list[Appointment], lang: str) -> str:
        return "\n".join(f"{i}. {SERVICES[a.service].name(lang)} - {fmt_when(a.start, lang)} "
                         f"({STYLISTS[a.stylist_id].name}, #{a.id})" for i, a in enumerate(appts, 1))

    def _start_appt_flow(self, s: Session, flow: str, slots: Slots, now: datetime) -> BotReply:
        s.reset_task()
        appts = self.schedule.upcoming_for_user(s.user_id, now)
        if not appts:
            s.offer = {"type": "book"}
            return BotReply([render("no_appointments", s.lang)], ["Yes", "No"] if s.lang == "en" else ["Ya", "Tidak"])
        s.flow = flow
        if flow == "reschedule":
            # dates/times in the request describe the NEW slot
            if slots.date:
                s.slots["date"] = slots.date.isoformat()
            if slots.time:
                s.slots["time"] = slots.time.strftime("%H:%M")
            matches = [a for a in appts if slots.service is None or a.service == slots.service]
        else:
            matches = [a for a in appts
                       if (slots.service is None or a.service == slots.service)
                       and (slots.date is None or a.start.date() == slots.date)]
        if len(matches) == 1:
            return self._begin_flow(s, matches[0], now)
        pool = matches or appts
        if len(pool) == 1:
            return self._begin_flow(s, pool[0], now)
        s.state, s.expecting = SELECT_APPT, "appointment"
        s.candidates = [a.id for a in pool]
        return BotReply([render("pick_appointment", s.lang, items=self._appt_list(pool, s.lang))],
                        [str(i) for i in range(1, len(pool) + 1)])

    def _on_select(self, s: Session, text: str, nlu: IntentResult, slots: Slots, now: datetime) -> BotReply:
        appts = [self.schedule.get(i) for i in s.candidates]
        appts = [a for a in appts if a is not None and a.status == "booked"]
        chosen = None
        if slots.option and 1 <= slots.option <= len(appts):
            chosen = appts[slots.option - 1]
        else:
            m = [a for a in appts if (slots.service and a.service == slots.service)
                 or (slots.date and a.start.date() == slots.date)]
            if len(m) == 1:
                chosen = m[0]
        if chosen is None:
            if nlu.intent in ("deny", "goodbye") or _NO_RE.match(text.lower()):
                s.reset_task()
                return BotReply([render("kept", s.lang)])
            return BotReply([render("pick_appointment", s.lang, items=self._appt_list(appts, s.lang))],
                            [str(i) for i in range(1, len(appts) + 1)])
        return self._begin_flow(s, chosen, now)

    def _begin_flow(self, s: Session, appt: Appointment, now: datetime) -> BotReply:
        lang = s.lang
        s.target_appt = appt.id
        s.candidates = []
        if s.flow == "cancel":
            s.state, s.expecting = CANCEL_CONFIRM, "yes_no"
            policy = render("late_cancel_policy", lang) if appt.start - now < timedelta(hours=24) else ""
            return BotReply([render("confirm_cancel", lang, service=SERVICES[appt.service].name(lang),
                                    stylist=STYLISTS[appt.stylist_id].name, when=fmt_when(appt.start, lang),
                                    policy=policy)], ["Yes", "No"] if lang == "en" else ["Ya", "Tidak"])
        # reschedule
        s.state = COLLECT
        s.slots.update({"service": appt.service, "stylist": appt.stylist_id})
        s.stylist_asked = True
        if not s.slots.get("date") and not s.slots.get("time"):
            s.expecting = "date"
            return BotReply([render("ask_new_time", lang, service=SERVICES[appt.service].name(lang),
                                    when=fmt_when(appt.start, lang))])
        if s.slots.get("time") and not s.slots.get("date"):
            s.slots["date"] = appt.start.date().isoformat()
        return self._advance(s, now)

    # ============================================== cancel / offer handoff
    def _on_cancel_confirm(self, s: Session, text: str, nlu: IntentResult, slots: Slots, now: datetime) -> BotReply:
        answer = self._yes_no(text, nlu)
        if answer is None and nlu.intent == "cancel":
            answer = "yes"   # "yes cancel it" / "cancel it" while confirming
        if answer == "yes":
            appt = self.schedule.cancel(s.target_appt, s.user_id, now)  # type: ignore[arg-type]
            s.reset_task()
            return BotReply([render("cancelled", s.lang, service=SERVICES[appt.service].name(s.lang),
                                    when=fmt_when(appt.start, s.lang))],
                            event={"type": "cancelled", "appointment_id": appt.id})
        if answer == "no":
            s.reset_task()
            return BotReply([render("kept", s.lang)])
        return BotReply([render("confirm_yes_no", s.lang)], ["Yes", "No"] if s.lang == "en" else ["Ya", "Tidak"])

    def _on_offer_handoff(self, s: Session, text: str, nlu: IntentResult, slots: Slots, now: datetime) -> BotReply:
        answer = self._yes_no(text, nlu)
        if answer == "yes":
            return self._handoff(s, text, "bot_could_not_help", now)
        if answer == "no":
            s.reset_task()
            return BotReply([render("fallback", s.lang)])
        s.reset_task()
        return self._on_idle(s, text, nlu, slots, now)
