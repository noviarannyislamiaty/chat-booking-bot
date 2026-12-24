"""Static business configuration for the fictional salon chain.

Everything here is invented for a portfolio demo: the salon, its stylists,
address, services and prices are fictional.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

SALON_NAME = "Velvet Comb Studios (fictional)"
SALON_ADDRESS = "12 Juniper Lane, Harbor District (fictional address)"
SALON_PHONE = "+00 000 0000 (demo number)"
CURRENCY = "USD"

SLOT_MINUTES = 30          # appointment start times are on a 30-minute grid
MAX_DAYS_AHEAD = 60        # bookings further out are refused
SESSION_TTL_MINUTES = 30   # idle sessions are reset after this
MAX_ALTERNATIVES = 3


@dataclass(frozen=True)
class Service:
    key: str
    name_en: str
    name_id: str
    duration: int           # minutes
    price: int              # USD
    synonyms: tuple[str, ...] = field(default_factory=tuple)

    def name(self, lang: str) -> str:
        return self.name_id if lang == "id" else self.name_en


@dataclass(frozen=True)
class Stylist:
    key: str
    name: str
    skills: frozenset[str]
    workdays: frozenset[int]   # 0 = Monday ... 6 = Sunday


SERVICES: dict[str, Service] = {
    s.key: s
    for s in [
        Service("cut_style", "Cut & Style", "Potong & Tata Rambut", 60, 55,
                ("cut and style", "cut & style", "haircut", "hair cut", "trim", "women's haircut",
                 "womens haircut", "potong rambut", "potong", "gunting rambut")),
        Service("mens_cut", "Men's Cut", "Potong Rambut Pria", 30, 30,
                ("men's cut", "mens cut", "men's haircut", "mens haircut", "barber cut",
                 "potong rambut pria", "cukur rambut", "cukur")),
        Service("blow_dry", "Blow-dry", "Blow-dry", 45, 35,
                ("blow dry", "blow-dry", "blowdry", "blowout", "blow out", "catok")),
        Service("colour", "Hair Colour", "Pewarnaan Rambut", 120, 120,
                ("hair colour", "hair color", "colour", "color", "dye", "coloring", "colouring",
                 "cat rambut", "warna rambut", "semir")),
        Service("highlights", "Highlights", "Highlight", 150, 150,
                ("highlights", "highlight", "balayage", "babylights")),
        Service("manicure", "Manicure", "Manikur", 45, 28,
                ("manicure", "mani", "nails", "nail", "manikur", "kuku tangan")),
        Service("pedicure", "Pedicure", "Pedikur", 60, 38,
                ("pedicure", "pedi", "pedikur", "kuku kaki")),
        Service("facial", "Facial", "Facial", 60, 70,
                ("facial", "face treatment", "perawatan wajah", "wajah")),
        Service("beard_trim", "Beard Trim", "Rapikan Jenggot", 30, 20,
                ("beard trim", "beard", "jenggot", "brewok")),
    ]
}

STYLISTS: dict[str, Stylist] = {
    s.key: s
    for s in [
        Stylist("mira", "Mira", frozenset({"cut_style", "blow_dry", "colour", "highlights"}),
                frozenset({0, 1, 2, 3, 4})),
        Stylist("theo", "Theo", frozenset({"mens_cut", "beard_trim", "cut_style", "blow_dry"}),
                frozenset({1, 2, 3, 4, 5})),
        Stylist("sasha", "Sasha", frozenset({"colour", "highlights", "cut_style", "facial"}),
                frozenset({0, 2, 4, 5})),
        Stylist("dion", "Dion", frozenset({"manicure", "pedicure", "facial", "beard_trim", "mens_cut"}),
                frozenset({0, 1, 3, 4, 5})),
    ]
}

# Opening hours per weekday (start_hour, end_hour); None = closed.
OPENING_HOURS: dict[int, tuple[int, int] | None] = {
    0: (9, 19), 1: (9, 19), 2: (9, 19), 3: (9, 19), 4: (9, 19), 5: (9, 17), 6: None,
}

ANY_STYLIST = "any"
