from types import SimpleNamespace

from booking_bot.llm import DEFAULT_MODEL, ClaudeIntentFallback


class MockMessages:
    def __init__(self, text, stop_reason="end_turn"):
        self.text, self.stop_reason, self.kwargs = text, stop_reason, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=self.text)])


def make(text, stop_reason="end_turn"):
    msgs = MockMessages(text, stop_reason)
    client = SimpleNamespace(beta=SimpleNamespace(messages=msgs))
    return ClaudeIntentFallback(client), msgs


def test_returns_valid_label_and_sends_expected_request():
    llm, msgs = make(" Book.\n")
    assert llm.classify_intent("could u sort me out thursday", ["book", "cancel"]) == "book"
    assert msgs.kwargs["model"] == DEFAULT_MODEL
    assert "book, cancel" in msgs.kwargs["messages"][0]["content"]
    assert msgs.kwargs["max_tokens"] > 0


def test_unknown_label_rejected():
    llm, _ = make("purchase")
    assert llm.classify_intent("x", ["book", "cancel"]) is None


def test_refusal_returns_none():
    llm, _ = make("book", stop_reason="refusal")
    assert llm.classify_intent("x", ["book"]) is None


def test_from_env_without_key_is_disabled(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert ClaudeIntentFallback.from_env() is None
