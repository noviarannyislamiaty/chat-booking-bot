"""HMAC-SHA256 webhook signature verification with replay protection.

The sender signs ``f"{timestamp}.".encode() + raw_body`` with the shared secret
and sends two headers:

    X-Webhook-Timestamp: 1766300000            (unix seconds)
    X-Webhook-Signature: sha256=<hex digest>

Requests older/newer than ``tolerance`` seconds are rejected to stop replays.
"""
from __future__ import annotations

import hashlib
import hmac
import time as _time

SIGNATURE_HEADER = "X-Webhook-Signature"
TIMESTAMP_HEADER = "X-Webhook-Timestamp"
DEFAULT_TOLERANCE = 300


class SignatureError(Exception):
    pass


def sign(secret: str, body: bytes, timestamp: int | str) -> str:
    mac = hmac.new(secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256)
    return "sha256=" + mac.hexdigest()


def verify(secret: str, body: bytes, timestamp: str | None, signature: str | None,
           now: float | None = None, tolerance: int = DEFAULT_TOLERANCE) -> None:
    if not secret:
        raise SignatureError("server has no webhook secret configured")
    if not timestamp or not signature:
        raise SignatureError("missing signature headers")
    try:
        ts = int(timestamp)
    except ValueError as exc:
        raise SignatureError("bad timestamp") from exc
    current = _time.time() if now is None else now
    if abs(current - ts) > tolerance:
        raise SignatureError("timestamp outside tolerance")
    expected = sign(secret, body, ts)
    if not hmac.compare_digest(expected, signature.strip()):
        raise SignatureError("signature mismatch")
