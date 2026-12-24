"""Intent classification: TF-IDF (word + char n-grams) + logistic regression,
with a keyword fallback for low-confidence predictions and an optional LLM
fallback after that."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

import difflib
import inspect

from ..datagen import load_utterances
from .slots import delexicalize

DEFAULT_THRESHOLD = 0.40

# Ordered: earlier rules win. Patterns are deliberately conservative.
KEYWORD_RULES: list[tuple[str, str]] = [
    ("handoff", r"\b(human|real person|agent|staff|manager|customer service|front desk|complain|complaint|"
                r"admin|petugas|komplain|cs)\b"),
    ("reschedule", r"\b(reschedul\w*|move|postpone|shift|change (the )?(time|date)|ganti jadwal|pindah|undur|geser)\b"),
    ("cancel", r"\b(cancel\w*|call off|batal\w*|hapus)\b"),
    ("check_booking", r"\b(my (appointment|booking)s?|when is my|cek booking|jadwal saya)\b"),
    ("faq_hours", r"\b(open|close|closing|opening|hours|jam buka|tutup|buka)\b"),
    ("faq_prices", r"\b(price|prices|pricing|cost|how much|charge|rates?|harga|biaya|tarif|berapa)\b"),
    ("faq_location", r"\b(where|address|located|location|directions|parking|alamat|lokasi|dimana|di mana|parkir)\b"),
    ("faq_services", r"\b(services?|treatments?|menu|layanan|perawatan)\b"),
    ("book", r"\b(book\w*|appointment|reserv\w*|schedule|slot|opening|janji|pesan|daftar)\b"),
    ("thanks", r"\b(thanks?|thank you|thx|cheers|makasih|terima kasih)\b"),
    ("goodbye", r"\b(bye|goodbye|see you|dadah|sampai jumpa)\b"),
    ("greet", r"^\s*(hi|hello|hey|hiya|halo|hai|selamat (pagi|siang|sore|malam)|good (morning|afternoon|evening))\b"),
    ("affirm", r"^\s*(y|yes|yeah|yep|yup|sure|ok|okay|confirm\w*|correct|ya|iya|oke|betul|benar|boleh|sip)\b"),
    ("deny", r"^\s*(n|no|nope|nah|not|tidak|nggak|gak|enggak|bukan|jangan)\b"),
]


# Typo-tolerant guard for the transactional intents: confusing "cancel" with
# "reschedule" would start the wrong (possibly destructive) flow.
CRITICAL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "cancel": ("cancel", "cancelling", "batal", "batalkan", "batalin"),
    "reschedule": ("reschedule", "postpone", "move", "pindah", "ganti", "undur", "geser", "rebook"),
}


_NOT_TYPOS = {"schedule", "scheduled", "schedules", "scheduling", "movie", "money", "battle"}


def critical_hits(text: str) -> set[str]:
    hits = set()
    for token in re.findall(r"[a-z]+", text.lower()):
        for intent, words in CRITICAL_KEYWORDS.items():
            if token in words or (len(token) >= 5 and token not in _NOT_TYPOS
                                  and difflib.get_close_matches(token, words, n=1, cutoff=0.8)):
                hits.add(intent)
    return hits


class IntentFallback(Protocol):
    def classify_intent(self, text: str, labels: Sequence[str]) -> str | None: ...


@dataclass
class IntentResult:
    intent: str
    confidence: float
    source: str  # "model" | "keyword" | "llm" | "none"


def keyword_intent(text: str) -> str | None:
    t = text.lower()
    for intent, pattern in KEYWORD_RULES:
        if re.search(pattern, t):
            return intent
    return None


def build_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=1)),
    ])
    reg = {"alpha": 1 / 8.0} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": 8.0}
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", **reg)
    return Pipeline([("features", features), ("clf", clf)])


class IntentClassifier:
    def __init__(self, threshold: float = DEFAULT_THRESHOLD, fallback: IntentFallback | None = None):
        self.threshold = threshold
        self.fallback = fallback
        self.pipeline = build_pipeline()
        self.labels: list[str] = []

    def fit(self, texts: Sequence[str], intents: Sequence[str]) -> "IntentClassifier":
        self.pipeline.fit([delexicalize(t) for t in texts], list(intents))
        self.labels = list(self.pipeline.classes_)
        return self

    @classmethod
    def from_data(cls, threshold: float = DEFAULT_THRESHOLD, fallback: IntentFallback | None = None) -> "IntentClassifier":
        rows = load_utterances("utterances_train.csv")
        return cls(threshold, fallback).fit([r["text"] for r in rows], [r["intent"] for r in rows])

    def predict_model(self, text: str) -> tuple[str, float]:
        proba = self.pipeline.predict_proba([delexicalize(text)])[0]
        idx = int(proba.argmax())
        return self.labels[idx], float(proba[idx])

    def classify(self, text: str) -> IntentResult:
        label, conf = self.predict_model(text)
        if label in ("book", "reschedule", "cancel"):
            hits = critical_hits(text)
            if len(hits) == 1 and label not in hits:
                return IntentResult(hits.pop(), conf, "keyword-guard")
        if conf >= self.threshold:
            return IntentResult(label, conf, "model")
        kw = keyword_intent(text)
        if kw is not None:
            return IntentResult(kw, conf, "keyword")
        if self.fallback is not None:
            try:
                llm_label = self.fallback.classify_intent(text, self.labels)
            except Exception:  # never let the optional LLM break the bot
                llm_label = None
            if llm_label in self.labels:
                return IntentResult(llm_label, conf, "llm")
        return IntentResult("unknown", conf, "none")
