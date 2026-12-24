import pytest

from booking_bot.datagen import TEMPLATES, generate_utterances, load_utterances, split_templates
from booking_bot.nlu.intent import IntentClassifier, critical_hits, keyword_intent


@pytest.fixture(scope="module")
def clf():
    return IntentClassifier.from_data()


def test_data_is_deterministic():
    a = generate_utterances(seed=1)
    b = generate_utterances(seed=1)
    assert a == b


def test_train_and_test_templates_do_not_overlap():
    for intent, templates in TEMPLATES.items():
        train, test = split_templates(templates)
        assert not set(train) & set(test), intent
        assert test, f"{intent} has no held-out templates"


def test_committed_data_matches_generator():
    train, test = generate_utterances()
    assert [r["text"] for r in load_utterances("utterances_train.csv")] == [r["text"] for r in train]
    assert [r["text"] for r in load_utterances("utterances_test.csv")] == [r["text"] for r in test]


def test_held_out_accuracy_floor(clf):
    rows = load_utterances("utterances_test.csv")
    acc = sum(clf.classify(r["text"]).intent == r["intent"] for r in rows) / len(rows)
    assert acc >= 0.78  # measured 0.83 on unseen templates; guard against regressions


@pytest.mark.parametrize("text,intent", [
    ("I want to book a haircut tomorrow", "book"),
    ("can you cancel my appointment", "cancel"),
    ("I need to reschedule my booking", "reschedule"),
    ("what are your opening hours", "faq_hours"),
    ("how much is a facial", "faq_prices"),
    ("where are you located", "faq_location"),
    ("I want to talk to a human", "handoff"),
    ("yes please", "affirm"),
    ("no thanks", "deny"),
    ("thank you", "thanks"),
    ("saya mau batalkan booking", "cancel"),
    ("jam buka salon kapan", "faq_hours"),
])
def test_common_utterances(clf, text, intent):
    assert clf.classify(text).intent == intent


def test_keyword_fallback_rules():
    assert keyword_intent("where can I park") == "faq_location"
    assert keyword_intent("purple monkey") is None


def test_low_confidence_uses_keyword_then_unknown(clf):
    res = clf.classify("zxqv blorp")
    assert res.intent == "unknown" and res.source == "none"


def test_typo_guard_prevents_cancel_reschedule_confusion(clf):
    assert critical_hits("i need to cnacel my booking") == {"cancel"}
    assert critical_hits("i want to schedule a haircut") == set()
    assert clf.classify("i need to cnacel my booking").intent == "cancel"


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def classify_intent(self, text, labels):
        self.calls.append(text)
        return self.answer


def test_llm_fallback_only_when_model_and_keywords_fail(clf):
    llm = FakeLLM("greet")
    c = IntentClassifier(clf.threshold, llm)
    c.pipeline, c.labels = clf.pipeline, clf.labels
    assert c.classify("I want to book a haircut").source == "model"
    assert llm.calls == []
    res = c.classify("zxqv blorp")
    assert (res.intent, res.source) == ("greet", "llm")
    assert llm.calls == ["zxqv blorp"]


def test_llm_bad_label_or_error_is_ignored(clf):
    class Boom:
        def classify_intent(self, text, labels):
            raise RuntimeError("network down")
    for llm in (FakeLLM("not-a-label"), Boom()):
        c = IntentClassifier(clf.threshold, llm)
        c.pipeline, c.labels = clf.pipeline, clf.labels
        assert c.classify("zxqv blorp").intent == "unknown"
