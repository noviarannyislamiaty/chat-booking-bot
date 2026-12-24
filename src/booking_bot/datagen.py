"""Seeded synthetic data generation.

* Intent utterances (English + Indonesian) built from templates. The held-out
  test set uses *different templates* from the training set, so the reported
  accuracy measures generalisation to unseen phrasings, not memorisation.
* A seeded set of existing appointments (day offsets relative to the day the
  database is initialised), so availability checks run against a busy diary.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

from .config import DATA_DIR, SERVICES, SLOT_MINUTES, STYLISTS

SEED = 20261219

SERVICE_WORDS_EN = ["haircut", "cut and style", "men's cut", "blow dry", "hair colour", "color",
                    "highlights", "balayage", "manicure", "pedicure", "facial", "beard trim", "nails"]
SERVICE_WORDS_ID = ["potong rambut", "cukur", "cat rambut", "highlight", "manikur", "pedikur",
                    "facial", "rapikan jenggot", "blow dry", "warna rambut"]
DATE_WORDS_EN = ["tomorrow", "today", "friday", "next monday", "saturday", "the 23rd",
                 "dec 28", "this thursday", "next week", "in 3 days", "wednesday"]
DATE_WORDS_ID = ["besok", "lusa", "hari jumat", "senin depan", "hari ini", "sabtu", "tanggal 24", "rabu"]
TIME_WORDS_EN = ["3pm", "10am", "at 4", "11:30", "noon", "2:30 pm", "5 pm", "at 9 am"]
TIME_WORDS_ID = ["jam 3 sore", "jam 10 pagi", "pukul 14.00", "jam 11", "jam 4 sore"]
STYLIST_WORDS = [s.name for s in STYLISTS.values()]

# Each intent: list of (language, template). Placeholders: {s} service, {d} date,
# {t} time, {p} stylist.
TEMPLATES: dict[str, list[tuple[str, str]]] = {
    "book": [
        ("en", "any openings {d}?"), ("en", "what slots are open {d} for a {s}"),
        ("en", "i'd love to get a {s} {d} if possible"), ("en", "can i come in {d} at {t}"),
        ("en", "please book {p} for my {s}"), ("en", "looking to book a {s} sometime {d}"),
        ("en", "hey can i grab an appointment for a {s}"), ("en", "is there availability for a {s} {d}"),
        ("en", "i want to schedule an appointment with {p}"), ("en", "new booking please"),
        ("id", "tolong bookingkan {s} {d}"), ("id", "mau jadwalkan {s} {d} {t}"),
        ("id", "ada jadwal kosong buat {s}?"), ("id", "bisa reservasi untuk {d}?"),
        ("id", "saya mau datang {d} jam {t} untuk {s}"), ("id", "mau booking sama {p} dong"),
        ("en", "i want to book a {s}"), ("en", "can i book a {s} {d}"),
        ("en", "book me in for a {s} {d} at {t}"), ("en", "i'd like an appointment"),
        ("en", "do you have any openings {d} for a {s}"), ("en", "i need a {s} with {p}"),
        ("en", "schedule a {s} for me"), ("en", "can i get an appointment {d}"),
        ("en", "reserve a slot for a {s}"), ("en", "i want to make a booking"),
        ("en", "is {p} free {d} at {t} for a {s}"), ("en", "need to get my hair done {d}"),
        ("en", "can you fit me in {d}"), ("en", "make an appointment for a {s} please"),
        ("en", "i would like to come in for a {s}"), ("en", "booking for {s} {d} {t}"),
        ("en", "got any availability {d}?"), ("en", "set me up with {p} for a {s}"),
        ("id", "saya mau booking {s}"), ("id", "mau pesan jadwal {s} {d}"),
        ("id", "bisa booking {s} {d} {t}?"), ("id", "saya ingin buat janji"),
        ("id", "ada slot kosong {d}?"), ("id", "mau reservasi {s} sama {p}"),
        ("id", "tolong jadwalkan {s} untuk saya"), ("id", "aku mau {s} {d}"),
        ("id", "bisa daftar {s} {d}?"), ("id", "pesan tempat buat {s} dong"),
    ],
    "reschedule": [
        ("en", "can i change my appointment time"), ("en", "need to move my appointment to another day"),
        ("en", "something came up, can we reschedule to {d}"), ("en", "bump my booking to {t}"),
        ("en", "can i rebook my {s} for {d}"), ("en", "change my booking please"),
        ("en", "is it possible to move my {s} with {p}"), ("en", "i'd like to switch the time of my appointment"),
        ("id", "ganti waktu booking saya"), ("id", "mau ubah jadwal ke {d}"),
        ("id", "jadwal saya bisa dipindah?"), ("id", "tolong mundurkan janji saya ke {t}"),
        ("id", "saya mau ganti hari booking"),
        ("en", "i need to reschedule my appointment"), ("en", "can i move my booking to {d}"),
        ("en", "change my appointment to {d} at {t}"), ("en", "reschedule please"),
        ("en", "i can't make it {d}, can we move it"), ("en", "push my appointment to {t}"),
        ("en", "can we change the time of my booking"), ("en", "move my {s} to {d}"),
        ("en", "i want a different time for my appointment"), ("en", "postpone my appointment"),
        ("en", "could i shift my booking to {d}"), ("en", "change the date of my {s}"),
        ("en", "need a new time for my booking"), ("en", "switch my appointment to {d} {t}"),
        ("id", "saya mau ganti jadwal"), ("id", "bisa pindah jadwal ke {d}?"),
        ("id", "tolong ubah jam booking saya ke {t}"), ("id", "reschedule janji saya ya"),
        ("id", "undur jadwal saya ke {d}"), ("id", "ganti waktu {s} saya"),
        ("id", "geser booking ke {d} {t} bisa?"),
    ],
    "cancel": [
        ("en", "please cancel it"), ("en", "i'd like to cancel my reservation"),
        ("en", "cancel the appointment with {p}"), ("en", "i don't need my appointment anymore"),
        ("en", "scratch my booking for {d}"), ("en", "remove my booking"),
        ("en", "can i cancel my {s}"), ("en", "i'm cancelling my appointment"),
        ("id", "mau batalin booking"), ("id", "tolong batalkan jadwal {s} saya"),
        ("id", "booking saya dibatalkan aja"), ("id", "cancel ya kak"),
        ("en", "cancel my appointment"), ("en", "i need to cancel my booking"),
        ("en", "please cancel my {s}"), ("en", "i won't be able to come, cancel it"),
        ("en", "cancel my booking for {d}"), ("en", "i want to cancel"),
        ("en", "call off my appointment"), ("en", "drop my reservation"),
        ("en", "can you cancel the {s} {d}"), ("en", "remove my appointment please"),
        ("en", "delete my booking"), ("en", "i have to cancel my {s} with {p}"),
        ("id", "batalkan booking saya"), ("id", "saya mau batal"),
        ("id", "tolong cancel janji saya {d}"), ("id", "batalin {s} saya"),
        ("id", "nggak jadi datang, batalkan ya"), ("id", "hapus reservasi saya"),
    ],
    "check_booking": [
        ("en", "what's my booking"), ("en", "do i have anything booked {d}"),
        ("en", "confirm my appointment time"), ("en", "is my {s} still on"),
        ("en", "check my reservation"), ("en", "what appointments do i have coming up"),
        ("id", "booking saya jam berapa"), ("id", "tolong cek jadwal saya"), ("id", "reservasi saya sudah ada?"),
        ("en", "when is my appointment"), ("en", "do i have a booking"),
        ("en", "show my appointments"), ("en", "what time is my {s}"),
        ("en", "can you check my booking"), ("en", "list my upcoming bookings"),
        ("en", "remind me when my appointment is"), ("en", "what bookings do i have"),
        ("en", "did my booking go through"), ("en", "my appointments please"),
        ("id", "jadwal saya kapan ya"), ("id", "cek booking saya"),
        ("id", "saya ada janji jam berapa"), ("id", "lihat reservasi saya"),
        ("id", "booking saya sudah masuk belum"),
    ],
    "faq_hours": [
        ("en", "are you open {d}"), ("en", "what time do you open"), ("en", "what are the salon hours"),
        ("en", "do you open on weekends"), ("en", "is the salon open now"), ("en", "when do you close {d}"),
        ("id", "salon buka hari apa saja"), ("id", "{d} buka nggak"), ("id", "jam berapa salon tutup"),
        ("en", "what are your opening hours"), ("en", "when are you open"),
        ("en", "are you open on sunday"), ("en", "what time do you close"),
        ("en", "what time do you open {d}"), ("en", "opening times?"),
        ("en", "are you open late"), ("en", "hours of operation"),
        ("en", "until what time are you open on saturday"), ("en", "is the salon open {d}"),
        ("id", "jam buka salon kapan"), ("id", "buka jam berapa"),
        ("id", "tutup jam berapa"), ("id", "hari minggu buka?"), ("id", "jam operasional"),
        ("id", "salonnya buka sampai jam berapa"),
    ],
    "faq_prices": [
        ("en", "how much do you charge for a {s}"), ("en", "what's the price of a {s}"),
        ("en", "pricing for {s}"), ("en", "do you have a price list"), ("en", "what does a {s} cost"),
        ("en", "how expensive is a {s}"), ("en", "show me the prices"),
        ("id", "harga layanan berapa saja"), ("id", "{s} berapa ya kak"), ("id", "biayanya berapa"),
        ("en", "how much is a {s}"), ("en", "what are your prices"),
        ("en", "price list please"), ("en", "how much does a {s} cost"),
        ("en", "what do you charge for {s}"), ("en", "is a {s} expensive"),
        ("en", "rates for {s}?"), ("en", "cost of a {s}"), ("en", "how much will it be"),
        ("en", "can i see the pricing"),
        ("id", "harga {s} berapa"), ("id", "berapa biaya {s}"), ("id", "daftar harga dong"),
        ("id", "{s} harganya berapa ya"), ("id", "tarifnya berapa"),
    ],
    "faq_services": [
        ("en", "what services are available"), ("en", "do you guys offer {s}"),
        ("en", "what treatments do you have"), ("en", "is {s} something you do"),
        ("en", "which services can i book"), ("id", "ada {s} nggak kak"), ("id", "layanannya apa aja"),
        ("en", "what services do you offer"), ("en", "do you do {s}"),
        ("en", "what treatments are available"), ("en", "do you offer {s}"),
        ("en", "service menu"), ("en", "can you do {s}"), ("en", "what can i book"),
        ("en", "list of services"), ("en", "what do you guys do"),
        ("id", "layanan apa saja yang ada"), ("id", "bisa {s} nggak"),
        ("id", "ada layanan {s}?"), ("id", "menu perawatan apa saja"), ("id", "salon ini melayani apa"),
    ],
    "faq_location": [
        ("en", "what's the address"), ("en", "where can i find you"), ("en", "where is your shop"),
        ("en", "how do i find the place"), ("id", "alamatnya di mana kak"), ("id", "salonnya letaknya dimana"),
        ("en", "where are you located"), ("en", "what is your address"),
        ("en", "how do i get to the salon"), ("en", "where is the salon"),
        ("en", "directions please"), ("en", "is there parking"), ("en", "which street are you on"),
        ("id", "alamat salon dimana"), ("id", "lokasinya di mana"), ("id", "salonnya di daerah mana"),
        ("id", "ada tempat parkir?"),
    ],
    "handoff": [
        ("en", "i'd like to speak with a person"), ("en", "is there a human i can talk to"),
        ("en", "get me an operator"), ("en", "can someone from the team contact me"),
        ("en", "talk to support"), ("id", "bisa bicara dengan staf?"), ("id", "mau ngobrol sama admin"),
        ("en", "i want to talk to a human"), ("en", "can i speak to a real person"),
        ("en", "connect me to staff"), ("en", "agent please"), ("en", "let me talk to someone"),
        ("en", "i need a human"), ("en", "this bot is not helping, get me a person"),
        ("en", "can a manager call me"), ("en", "transfer me to customer service"),
        ("en", "i have a complaint"), ("en", "speak to the front desk"),
        ("id", "mau bicara dengan admin"), ("id", "sambungkan ke CS"), ("id", "saya mau ngobrol sama orang"),
        ("id", "tolong hubungkan ke petugas"), ("id", "saya mau komplain"), ("id", "minta nomor admin"),
    ],
    "greet": [
        ("en", "hello there"), ("en", "hi team"), ("en", "good evening"), ("en", "heya"),
        ("id", "hai"), ("id", "halo kak"), ("id", "selamat sore"),
        ("en", "hi"), ("en", "hello"), ("en", "hey there"), ("en", "good morning"),
        ("en", "hi, is this the salon"), ("en", "hello velvet comb"), ("en", "good afternoon"),
        ("en", "yo"), ("en", "hiya"), ("en", "hey"),
        ("id", "halo"), ("id", "selamat pagi"), ("id", "hai kak"), ("id", "permisi"),
        ("id", "assalamualaikum"), ("id", "selamat siang"),
    ],
    "goodbye": [
        ("en", "ok bye"), ("en", "catch you later"), ("en", "bye for now"), ("en", "later!"),
        ("id", "sampai nanti"), ("id", "oke dadah"),
        ("en", "bye"), ("en", "goodbye"), ("en", "see you"), ("en", "that's all"),
        ("en", "talk later"), ("en", "have a good day"), ("en", "see ya"), ("en", "nothing else, bye"),
        ("id", "dadah"), ("id", "sampai jumpa"), ("id", "sudah itu saja"), ("id", "itu aja kak"),
    ],
    "thanks": [
        ("en", "thank you so much"), ("en", "thanks for your help"), ("en", "ty"), ("en", "appreciate it"),
        ("id", "makasih banyak"), ("id", "terima kasih banyak kak"),
        ("en", "thanks"), ("en", "thank you"), ("en", "thanks a lot"), ("en", "cheers"),
        ("en", "great, thank you"), ("en", "much appreciated"), ("en", "thx"), ("en", "awesome thanks"),
        ("id", "terima kasih"), ("id", "makasih"), ("id", "makasih kak"), ("id", "thanks ya"),
    ],
    "affirm": [
        ("en", "yes that's correct"), ("en", "works for me"), ("en", "yup"), ("en", "sure thing"),
        ("en", "okay"), ("en", "right"), ("en", "great, yes"),
        ("id", "ya betul"), ("id", "oke lanjutkan"), ("id", "iya boleh"), ("id", "bener"),
        ("en", "yes"), ("en", "yeah"), ("en", "yep"), ("en", "sure"), ("en", "correct"),
        ("en", "that's right"), ("en", "confirm"), ("en", "sounds good"), ("en", "ok"),
        ("en", "yes please"), ("en", "perfect"), ("en", "go ahead"), ("en", "absolutely"),
        ("en", "yes, book it"), ("en", "that works"), ("en", "definitely"),
        ("id", "ya"), ("id", "iya"), ("id", "betul"), ("id", "oke"), ("id", "boleh"),
        ("id", "setuju"), ("id", "iya benar"), ("id", "sip"), ("id", "lanjut"),
    ],
    "deny": [
        ("en", "no thank you"), ("en", "that's incorrect"), ("en", "no way"), ("en", "not that"),
        ("en", "nope, wrong"), ("en", "no, cancel that"),
        ("id", "nggak usah"), ("id", "enggak"), ("id", "bukan itu"), ("id", "tidak benar"),
        ("en", "no"), ("en", "nope"), ("en", "not really"), ("en", "no thanks"), ("en", "wrong"),
        ("en", "that's not right"), ("en", "nah"), ("en", "don't book it"), ("en", "never mind"),
        ("en", "no, that's wrong"), ("en", "not quite"), ("en", "forget it"),
        ("id", "tidak"), ("id", "nggak"), ("id", "bukan"), ("id", "gak jadi"), ("id", "jangan"),
        ("id", "salah"), ("id", "tidak usah"),
    ],
    "inform": [
        ("en", "{t} please"), ("en", "{d} would be great"), ("en", "on {d}"), ("en", "i'll take {t}"),
        ("en", "a {s} please"), ("en", "{p} if possible"), ("en", "i prefer {p}"), ("en", "no preference"),
        ("id", "{d} saja"), ("id", "{t} aja ya"), ("id", "maunya sama {p}"), ("id", "{s} ya"), ("id", "bebas"),
        ("en", "{d} at {t}"), ("en", "with {p}"), ("en", "{t}"), ("en", "{d}"), ("en", "a {s}"),
        ("en", "how about {d}"), ("en", "{t} works for me"), ("en", "{p} please"),
        ("en", "i'd prefer {d} {t}"), ("en", "just a {s}"), ("en", "{d} around {t}"),
        ("en", "{s} with {p}"), ("en", "maybe {t}?"), ("en", "anyone is fine"),
        ("en", "{p} on {d}"), ("en", "any stylist"),
        ("id", "{d} {t}"), ("id", "sama {p}"), ("id", "{t} aja"), ("id", "{d} bisa"),
        ("id", "siapa saja boleh"), ("id", "{s} saja"), ("id", "kalau {d} gimana"),
    ],
}

INTENTS = list(TEMPLATES)


def _fill(template: str, lang: str, rng: random.Random) -> str:
    s_words = SERVICE_WORDS_ID if lang == "id" else SERVICE_WORDS_EN
    d_words = DATE_WORDS_ID if lang == "id" else DATE_WORDS_EN
    t_words = TIME_WORDS_ID if lang == "id" else TIME_WORDS_EN
    out = template.format(
        s=rng.choice(s_words), d=rng.choice(d_words), t=rng.choice(t_words), p=rng.choice(STYLIST_WORDS)
    )
    r = rng.random()
    if r < 0.15:
        out = out.capitalize()
    elif r < 0.25:
        out = out + rng.choice(["!", "?", ".", " pls", " please", " :)"]) if lang == "en" else out + rng.choice([" ya", " kak", "?", " dong"])
    return out


def split_templates(templates: list[tuple[str, str]], every: int = 5) -> tuple[list, list]:
    """Deterministic template-level split: every `every`-th template is held out."""
    train = [t for i, t in enumerate(templates) if i % every != every - 1]
    test = [t for i, t in enumerate(templates) if i % every == every - 1]
    return train, test


def generate_utterances(seed: int = SEED, per_template_train: int = 6, per_template_test: int = 8):
    rng = random.Random(seed)
    train_rows, test_rows = [], []
    for intent, templates in TEMPLATES.items():
        train_t, test_t = split_templates(templates)
        for lang, tpl in train_t:
            n = per_template_train if "{" in tpl else 1
            seen = set()
            for _ in range(n):
                u = _fill(tpl, lang, rng)
                if u not in seen:
                    seen.add(u)
                    train_rows.append({"text": u, "intent": intent, "lang": lang})
        for lang, tpl in test_t:
            n = per_template_test if "{" in tpl else 1
            seen = set()
            for _ in range(n):
                u = _fill(tpl, lang, rng)
                if u not in seen:
                    seen.add(u)
                    test_rows.append({"text": u, "intent": intent, "lang": lang})
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def generate_seed_appointments(seed: int = SEED, days: int = 21, fill_rate: float = 0.35):
    """Existing bookings as (day_offset, start HH:MM, service, stylist) rows."""
    rng = random.Random(seed + 1)
    rows = []
    for offset in range(0, days):
        for st in STYLISTS.values():
            # weekday is resolved at DB init time; we store offsets plus a pattern
            # and let the schedule skip rows that fall on closed days / off days.
            cursor = 9 * 60
            while cursor < 19 * 60:
                service = rng.choice(sorted(st.skills))
                dur = SERVICES[service].duration
                if rng.random() < fill_rate:
                    rows.append({
                        "day_offset": offset,
                        "start": f"{cursor // 60:02d}:{cursor % 60:02d}",
                        "service": service,
                        "stylist": st.key,
                    })
                    cursor += dur
                cursor += SLOT_MINUTES * rng.choice([1, 2, 3])
    return rows


def write_all(data_dir: Path = DATA_DIR) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    train, test = generate_utterances()
    for name, rows in (("utterances_train.csv", train), ("utterances_test.csv", test)):
        with open(data_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["text", "intent", "lang"])
            w.writeheader()
            w.writerows(rows)
    appts = generate_seed_appointments()
    with open(data_dir / "seed_appointments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["day_offset", "start", "service", "stylist"])
        w.writeheader()
        w.writerows(appts)
    return {"train": len(train), "test": len(test), "seed_appointments": len(appts)}


def load_utterances(name: str, data_dir: Path = DATA_DIR) -> list[dict]:
    with open(data_dir / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

