"""FastAPI webhook for a generic messaging platform.

Inbound payload (JSON, documented in README):

    {
      "event_id": "evt_123",                 # unique; used for idempotency
      "timestamp": "2026-12-21T09:00:00Z",   # informational
      "channel": "generic",
      "sender": {"id": "user-42", "name": "Ana", "locale": "en"},
      "message": {"type": "text", "text": "book a haircut tomorrow at 3pm"}
    }

Headers: X-Webhook-Timestamp + X-Webhook-Signature (see security.py).
The response body carries the bot replies so the platform adapter can relay them.
"""
from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError

from .bot import build_bot
from .dialogue import DialogueManager
from .security import SIGNATURE_HEADER, TIMESTAMP_HEADER, SignatureError, verify


class Sender(BaseModel):
    id: str = Field(min_length=1, max_length=128)
    name: str | None = Field(default=None, max_length=100)
    locale: str | None = Field(default=None, max_length=10)


class Message(BaseModel):
    type: Literal["text", "image", "audio", "location", "sticker", "file"] = "text"
    text: str | None = Field(default=None, max_length=2000)


class InboundEvent(BaseModel):
    event_id: str = Field(min_length=1, max_length=128)
    timestamp: str | None = None
    channel: str = "generic"
    sender: Sender
    message: Message


def create_app(bot: DialogueManager | None = None, secret: str | None = None,
               admin_token: str | None = None, signature_tolerance: int = 300, time_fn=None) -> FastAPI:
    bot = bot or build_bot(os.environ.get("BOOKING_BOT_DB", "booking_bot.db"))
    secret = secret if secret is not None else os.environ.get("WEBHOOK_SECRET", "")
    admin_token = admin_token if admin_token is not None else os.environ.get("ADMIN_TOKEN", "")
    app = FastAPI(title="Velvet Comb Studios (fictional) booking bot", version="1.0.0")
    app.state.bot = bot

    def _check_admin(token: str | None) -> None:
        if not admin_token or token != admin_token:
            raise HTTPException(status_code=401, detail="invalid admin token")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/webhook")
    async def webhook(request: Request) -> dict:
        body = await request.body()
        try:
            verify(secret, body, request.headers.get(TIMESTAMP_HEADER), request.headers.get(SIGNATURE_HEADER),
                   now=time_fn() if time_fn else None, tolerance=signature_tolerance)
        except SignatureError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        try:
            event = InboundEvent.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_context=False)) from exc
        now = bot.clock()
        if bot.sessions.seen_event(event.event_id, now):
            return {"status": "duplicate", "event_id": event.event_id, "replies": []}
        if event.message.type != "text" or not (event.message.text or "").strip():
            reply = bot.handle_non_text(event.sender.id, event.sender.locale)
        else:
            reply = bot.handle(event.sender.id, event.message.text, event.sender.name, event.sender.locale)
        return {"status": "ok", "event_id": event.event_id, "recipient": event.sender.id, **reply.to_dict()}

    @app.get("/admin/appointments")
    def appointments(user_id: str | None = None, x_admin_token: str | None = Header(default=None)) -> list[dict]:
        _check_admin(x_admin_token)
        rows = bot.schedule.all_booked()
        return [
            {"id": a.id, "user_id": a.user_id, "service": a.service, "stylist": a.stylist_id,
             "start": a.start.isoformat(), "end": a.end.isoformat()}
            for a in rows if user_id is None or a.user_id == user_id
        ]

    @app.get("/admin/handoffs")
    def handoffs(x_admin_token: str | None = Header(default=None)) -> list[dict]:
        _check_admin(x_admin_token)
        return bot.schedule.open_handoffs()

    @app.post("/admin/handoffs/{user_id}/release")
    def release(user_id: str, x_admin_token: str | None = Header(default=None)) -> dict:
        _check_admin(x_admin_token)
        bot.release_handoff(user_id)
        return {"status": "released", "user_id": user_id}

    return app
