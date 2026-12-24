"""Optional LLM fallback for intent classification (Anthropic Claude).

Only used when ANTHROPIC_API_KEY is set *and* the `anthropic` package is
installed; otherwise the bot runs fully offline. It is consulted only when the
local model is unsure and no keyword rule matched. Any error or an answer that
is not one of the known labels is ignored (returns None).

The client is injectable so tests use a mock and never touch the network.
"""
from __future__ import annotations

import os
from typing import Any, Sequence

DEFAULT_MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = (
    "You classify a single customer message sent to a hair and beauty salon's booking chatbot. "
    "Reply with exactly one label from the list you are given and nothing else."
)


class ClaudeIntentFallback:
    def __init__(self, client: Any, model: str = DEFAULT_MODEL):
        self.client = client
        self.model = model
        self.calls = 0

    @classmethod
    def from_env(cls) -> "ClaudeIntentFallback | None":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return None
        try:
            import anthropic  # type: ignore
        except ImportError:
            return None
        return cls(anthropic.Anthropic(), model=os.environ.get("BOOKING_BOT_LLM_MODEL", DEFAULT_MODEL))

    def classify_intent(self, text: str, labels: Sequence[str]) -> str | None:
        self.calls += 1
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=256,  # the answer is a single label
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # server-side retry on another model if a request is declined
            output_config={"effort": "low"},
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"Labels: {', '.join(labels)}\n\nMessage: {text}\n\nLabel:",
            }],
        )
        if getattr(response, "stop_reason", None) == "refusal":
            return None
        answer = "".join(getattr(b, "text", "") for b in response.content if getattr(b, "type", "") == "text")
        answer = answer.strip().strip(".").lower()
        return answer if answer in labels else None
