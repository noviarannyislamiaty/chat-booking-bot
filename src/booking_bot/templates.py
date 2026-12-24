"""Multilingual message templates (English + Indonesian).

Adding a language = adding one key per template plus the date formatting
tables below. `render()` falls back to English for a missing translation.
"""
from __future__ import annotations

import re
from datetime import date, datetime, time

from .config import OPENING_HOURS, SALON_ADDRESS, SALON_NAME, SERVICES

SUPPORTED_LANGS = ("en", "id")

T: dict[str, dict[str, str]] = {
    "greeting": {
        "en": "Hi {name}! Welcome to {salon}. I can book, reschedule or cancel appointments, and answer "
              "questions about hours, prices and services. How can I help?",
        "id": "Halo {name}! Selamat datang di {salon}. Saya bisa membuat, mengubah, atau membatalkan janji, "
              "serta menjawab pertanyaan soal jam buka, harga, dan layanan. Ada yang bisa dibantu?",
    },
    "ask_service": {
        "en": "Which service would you like? For example: {examples}.",
        "id": "Layanan apa yang Anda inginkan? Contohnya: {examples}.",
    },
    "ask_stylist": {
        "en": "Do you have a preferred stylist for the {service}? {stylists} work that day, or say 'anyone'.",
        "id": "Ada stylist pilihan untuk {service}? Yang bisa: {stylists}, atau jawab 'siapa saja'.",
    },
    "ask_stylist_nodate": {
        "en": "Do you have a preferred stylist for the {service}? {stylists} can do it, or say 'anyone'.",
        "id": "Ada stylist pilihan untuk {service}? Yang bisa: {stylists}, atau jawab 'siapa saja'.",
    },
    "ask_date": {
        "en": "What day would suit you? You can say things like 'tomorrow' or 'next Friday'.",
        "id": "Hari apa yang Anda inginkan? Misalnya 'besok' atau 'jumat depan'.",
    },
    "ask_time": {
        "en": "What time on {date}? Free start times include {times}.",
        "id": "Jam berapa pada {date}? Jam yang masih kosong antara lain {times}.",
    },
    "day_full": {
        "en": "Sorry, {date} is fully booked for a {service}{with_stylist}. Please pick another day.",
        "id": "Maaf, {date} sudah penuh untuk {service}{with_stylist}. Silakan pilih hari lain.",
    },
    "closed_day": {
        "en": "We're closed on {date}. Opening hours: {hours}. Which other day works?",
        "id": "Kami tutup pada {date}. Jam buka: {hours}. Hari lain yang cocok?",
    },
    "in_past": {
        "en": "That time has already passed. Could you choose a later date or time?",
        "id": "Waktu itu sudah lewat. Bisa pilih tanggal atau jam yang lebih lambat?",
    },
    "too_far": {
        "en": "We take bookings up to {days} days ahead. Could you choose an earlier date?",
        "id": "Kami menerima booking paling lama {days} hari ke depan. Bisa pilih tanggal yang lebih dekat?",
    },
    "outside_hours": {
        "en": "On {date} we're open {open}-{close}, and a {service} takes {duration} min. Please pick a time "
              "that fits, e.g. {times}.",
        "id": "Pada {date} kami buka {open}-{close}, dan {service} butuh {duration} menit. Silakan pilih jam "
              "yang sesuai, misalnya {times}.",
    },
    "off_grid": {
        "en": "Appointments start on the hour or half hour. Would {times} work?",
        "id": "Janji dimulai tepat di jam atau setengah jam. Apakah {times} bisa?",
    },
    "stylist_off": {
        "en": "{stylist} doesn't work on {date}. You could pick another day, or say 'anyone'.",
        "id": "{stylist} tidak bertugas pada {date}. Silakan pilih hari lain, atau jawab 'siapa saja'.",
    },
    "not_qualified": {
        "en": "{stylist} doesn't do {service}. {stylists} do. Who would you like?",
        "id": "{stylist} tidak melayani {service}. Yang bisa: {stylists}. Mau dengan siapa?",
    },
    "unavailable": {
        "en": "{when} isn't available{with_stylist}. The nearest free slots are:\n{options}\nReply with a number or another time.",
        "id": "{when} tidak tersedia{with_stylist}. Slot kosong terdekat:\n{options}\nBalas dengan nomor atau jam lain.",
    },
    "no_alternatives": {
        "en": "{when} isn't available and I couldn't find a free slot in the next week. Would you like to talk "
              "to our team?",
        "id": "{when} tidak tersedia dan tidak ada slot kosong dalam seminggu ke depan. Mau dihubungkan ke tim kami?",
    },
    "confirm_booking": {
        "en": "Please confirm: {service} with {stylist} on {when} ({duration} min, {price}). Shall I book it?",
        "id": "Mohon konfirmasi: {service} dengan {stylist} pada {when} ({duration} menit, {price}). Saya booking sekarang?",
    },
    "booked": {
        "en": "You're booked! {service} with {stylist} on {when}. Booking ref #{ref}. Reply 'reschedule' or "
              "'cancel' anytime.",
        "id": "Berhasil! {service} dengan {stylist} pada {when}. Nomor booking #{ref}. Balas 'ganti jadwal' "
              "atau 'batal' kapan saja.",
    },
    "slot_taken_race": {
        "en": "Sorry, that slot was just taken by someone else. Here are the nearest free slots:\n{options}",
        "id": "Maaf, slot itu baru saja diambil orang lain. Slot kosong terdekat:\n{options}",
    },
    "what_to_change": {
        "en": "No problem. What would you like to change: the service, stylist, date or time?",
        "id": "Baik. Apa yang ingin diubah: layanan, stylist, tanggal, atau jam?",
    },
    "booking_aborted": {
        "en": "Okay, I've stopped that. Anything else I can help with?",
        "id": "Baik, sudah saya hentikan. Ada lagi yang bisa dibantu?",
    },
    "no_appointments": {
        "en": "I can't find any upcoming appointments for you. Would you like to book one?",
        "id": "Saya tidak menemukan janji mendatang atas nama Anda. Mau booking sekarang?",
    },
    "list_appointments": {
        "en": "Your upcoming appointments:\n{items}",
        "id": "Janji Anda yang akan datang:\n{items}",
    },
    "pick_appointment": {
        "en": "Which appointment do you mean?\n{items}\nReply with the number.",
        "id": "Janji yang mana?\n{items}\nBalas dengan nomornya.",
    },
    "ask_new_time": {
        "en": "Let's move your {service} on {when}. What new day and time would you like?",
        "id": "Kita pindahkan {service} Anda pada {when}. Mau diganti ke hari dan jam berapa?",
    },
    "confirm_reschedule": {
        "en": "Move your {service} from {old} to {new} with {stylist}? (yes/no)",
        "id": "Pindahkan {service} dari {old} ke {new} dengan {stylist}? (ya/tidak)",
    },
    "rescheduled": {
        "en": "Done! Your {service} is now on {when} with {stylist}. Ref #{ref}.",
        "id": "Selesai! {service} Anda sekarang pada {when} dengan {stylist}. Nomor #{ref}.",
    },
    "confirm_cancel": {
        "en": "Cancel your {service} with {stylist} on {when}? (yes/no){policy}",
        "id": "Batalkan {service} dengan {stylist} pada {when}? (ya/tidak){policy}",
    },
    "late_cancel_policy": {
        "en": " Note: cancellations within 24 hours may incur a fee (demo policy).",
        "id": " Catatan: pembatalan kurang dari 24 jam bisa dikenai biaya (kebijakan demo).",
    },
    "cancelled": {
        "en": "Your {service} on {when} has been cancelled. Hope to see you soon!",
        "id": "{service} Anda pada {when} sudah dibatalkan. Sampai jumpa lain waktu!",
    },
    "kept": {
        "en": "Okay, I've left your appointment as it is.",
        "id": "Baik, janji Anda tidak diubah.",
    },
    "hours": {
        "en": "Our opening hours: {hours}.",
        "id": "Jam buka kami: {hours}.",
    },
    "prices_one": {
        "en": "{service} costs {price} and takes about {duration} minutes.",
        "id": "{service} harganya {price} dan butuh sekitar {duration} menit.",
    },
    "prices_all": {
        "en": "Our prices:\n{items}",
        "id": "Daftar harga kami:\n{items}",
    },
    "services_one": {
        "en": "Yes, we offer {service} ({duration} min, {price}). Would you like to book it?",
        "id": "Ya, kami melayani {service} ({duration} menit, {price}). Mau booking?",
    },
    "services_all": {
        "en": "We offer: {items}. Would you like to book one?",
        "id": "Layanan kami: {items}. Mau booking salah satunya?",
    },
    "location": {
        "en": "We're at {address}. Street parking is available nearby.",
        "id": "Alamat kami di {address}. Tersedia parkir di sekitar lokasi.",
    },
    "resume_booking": {
        "en": "Back to your booking: ",
        "id": "Kembali ke booking Anda: ",
    },
    "handoff": {
        "en": "I'm connecting you with a member of our team (ticket #{ticket}). They'll reply here shortly. "
              "Type 'bot' to return to me.",
        "id": "Saya hubungkan Anda dengan tim kami (tiket #{ticket}). Mereka akan membalas di sini. "
              "Ketik 'bot' untuk kembali ke saya.",
    },
    "handoff_waiting": {
        "en": "A team member will reply soon. Type 'bot' if you want to continue with me.",
        "id": "Tim kami akan segera membalas. Ketik 'bot' jika ingin lanjut dengan saya.",
    },
    "offer_handoff": {
        "en": "Sorry, I didn't catch that. Would you like me to connect you with our team? (yes/no)",
        "id": "Maaf, saya kurang paham. Mau saya hubungkan dengan tim kami? (ya/tidak)",
    },
    "fallback": {
        "en": "Sorry, I didn't understand. You can say e.g. 'book a haircut tomorrow at 3pm', 'reschedule', "
              "'cancel', 'opening hours' or 'talk to a human'.",
        "id": "Maaf, saya belum paham. Coba misalnya 'booking potong rambut besok jam 3 sore', 'ganti jadwal', "
              "'batal', 'jam buka', atau 'bicara dengan admin'.",
    },
    "thanks": {"en": "You're welcome!", "id": "Sama-sama!"},
    "goodbye": {"en": "Goodbye, have a lovely day!", "id": "Sampai jumpa, semoga harinya menyenangkan!"},
    "reset": {"en": "Okay, let's start over. How can I help?", "id": "Baik, kita mulai dari awal. Ada yang bisa dibantu?"},
    "non_text": {"en": "I can only read text messages for now.", "id": "Saat ini saya hanya bisa membaca pesan teks."},
    "confirm_yes_no": {"en": "Please reply yes or no.", "id": "Mohon balas ya atau tidak."},
}

_DAY_NAMES = {
    "en": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    "id": ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"],
}
_MONTHS = {
    "en": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "id": ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"],
}


def lang_or_default(lang: str | None) -> str:
    return lang if lang in SUPPORTED_LANGS else "en"


def render(key: str, lang: str = "en", **kwargs) -> str:
    entry = T[key]
    text = entry.get(lang_or_default(lang)) or entry["en"]
    kwargs.setdefault("salon", SALON_NAME)
    kwargs.setdefault("address", SALON_ADDRESS)
    return text.format(**kwargs)


def fmt_date(d: date, lang: str = "en") -> str:
    lang = lang_or_default(lang)
    if lang == "id":
        return f"{_DAY_NAMES['id'][d.weekday()]}, {d.day} {_MONTHS['id'][d.month - 1]} {d.year}"
    return f"{_DAY_NAMES['en'][d.weekday()]} {d.day} {_MONTHS['en'][d.month - 1]}"


def fmt_time(t: time, lang: str = "en") -> str:
    if lang_or_default(lang) == "id":
        return f"{t.hour:02d}.{t.minute:02d}"
    h12 = t.hour % 12 or 12
    suffix = "AM" if t.hour < 12 else "PM"
    return f"{h12}:{t.minute:02d} {suffix}"


def fmt_when(dt: datetime, lang: str = "en") -> str:
    if lang_or_default(lang) == "id":
        return f"{fmt_date(dt.date(), 'id')} pukul {fmt_time(dt.time(), 'id')}"
    return f"{fmt_date(dt.date(), 'en')} at {fmt_time(dt.time(), 'en')}"


def fmt_price(amount: int) -> str:
    return f"${amount}"


def fmt_hours(lang: str = "en") -> str:
    lang = lang_or_default(lang)
    names = _DAY_NAMES[lang]
    parts = []
    groups: list[tuple[list[int], tuple[int, int] | None]] = []
    for wd in range(7):
        h = OPENING_HOURS[wd]
        if groups and groups[-1][1] == h:
            groups[-1][0].append(wd)
        else:
            groups.append(([wd], h))
    for days, h in groups:
        label = names[days[0]] if len(days) == 1 else f"{names[days[0]]}-{names[days[-1]]}"
        if h is None:
            parts.append(f"{label} {'tutup' if lang == 'id' else 'closed'}")
        else:
            parts.append(f"{label} {fmt_time(time(h[0]), lang)}-{fmt_time(time(h[1]), lang)}")
    return ", ".join(parts)


def service_examples(lang: str = "en", n: int = 5) -> str:
    keys = ["cut_style", "mens_cut", "colour", "manicure", "facial"][:n]
    return ", ".join(SERVICES[k].name(lang) for k in keys)


_ID_MARKERS = re.compile(
    r"\b(saya|aku|mau|ingin|besok|lusa|jam|pukul|tolong|bisa|kak|dong|ya|nggak|gak|tidak|batal\w*|ganti|"
    r"jadwal|halo|selamat|terima|kasih|makasih|harga|berapa|buka|tutup|alamat|dimana|siapa|saja|aja|"
    r"potong|rambut|hari|minggu|senin|selasa|rabu|kamis|jumat|sabtu|depan|sore|pagi|siang|malam|iya|"
    r"betul|oke|boleh|sama|untuk|dengan|janji|pesan)\b"
)
_EN_MARKERS = re.compile(
    r"\b(i|i'd|i'm|want|would|like|book|appointment|tomorrow|please|can|could|my|the|a|at|with|yes|no|"
    r"cancel|reschedule|hello|hi|thanks|what|when|where|how|much|open|price|next|today)\b"
)


def detect_language(text: str, default: str = "en") -> str:
    t = text.lower()
    id_hits = len(_ID_MARKERS.findall(t))
    en_hits = len(_EN_MARKERS.findall(t))
    if id_hits > en_hits:
        return "id"
    if en_hits > id_hits:
        return "en"
    return lang_or_default(default)
