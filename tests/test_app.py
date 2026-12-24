import json
import time

import pytest
from fastapi.testclient import TestClient

from booking_bot.app import create_app
from booking_bot.security import SIGNATURE_HEADER, TIMESTAMP_HEADER, SignatureError, sign, verify

SECRET = "test-secret"


@pytest.fixture
def client(empty_bot):
    return TestClient(create_app(empty_bot, secret=SECRET, admin_token="adm"))


def payload(text, event_id="e1", user="u1", mtype="text"):
    return {"event_id": event_id, "channel": "generic",
            "sender": {"id": user, "name": "Ana", "locale": "en"},
            "message": {"type": mtype, "text": text}}


def post(client, body_obj, secret=SECRET, ts=None, sig=None):
    body = json.dumps(body_obj).encode()
    ts = str(int(time.time())) if ts is None else str(ts)
    headers = {"Content-Type": "application/json", TIMESTAMP_HEADER: ts,
               SIGNATURE_HEADER: sig or sign(secret, body, ts)}
    return client.post("/webhook", content=body, headers=headers)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_signed_conversation_books(client, empty_bot):
    r1 = post(client, payload("book a facial with Dion tomorrow at 10am", "e1"))
    assert r1.status_code == 200 and r1.json()["state"] == "CONFIRM"
    r2 = post(client, payload("yes", "e2"))
    data = r2.json()
    assert data["event"]["type"] == "booked"
    assert data["replies"][0]["type"] == "text"
    assert len(empty_bot.schedule.upcoming_for_user("u1", empty_bot.clock())) == 1


def test_bad_signature_rejected(client):
    assert post(client, payload("hi"), sig="sha256=" + "0" * 64).status_code == 401
    assert post(client, payload("hi"), secret="wrong").status_code == 401


def test_missing_headers_rejected(client):
    r = client.post("/webhook", content=json.dumps(payload("hi")).encode())
    assert r.status_code == 401


def test_stale_timestamp_rejected(client):
    assert post(client, payload("hi"), ts=int(time.time()) - 3600).status_code == 401


def test_tampered_body_rejected(client):
    body = json.dumps(payload("hi")).encode()
    ts = str(int(time.time()))
    sig = sign(SECRET, body, ts)
    tampered = body.replace(b"hi", b"cancel")
    r = client.post("/webhook", content=tampered, headers={TIMESTAMP_HEADER: ts, SIGNATURE_HEADER: sig})
    assert r.status_code == 401


def test_invalid_payload_is_422(client):
    assert post(client, {"event_id": "x", "message": {"type": "text", "text": "hi"}}).status_code == 422
    assert post(client, payload("hi", mtype="video")).status_code == 422


def test_duplicate_event_is_idempotent(client, empty_bot):
    post(client, payload("book a facial with Dion tomorrow at 10am", "e1"))
    first = post(client, payload("yes", "e2")).json()
    again = post(client, payload("yes", "e2")).json()
    assert first["event"]["type"] == "booked"
    assert again["status"] == "duplicate" and again["replies"] == []
    assert len(empty_bot.schedule.upcoming_for_user("u1", empty_bot.clock())) == 1


def test_non_text_message(client):
    r = post(client, payload(None, mtype="image")).json()
    assert "only read text" in r["replies"][0]["text"]


def test_server_without_secret_refuses(empty_bot):
    c = TestClient(create_app(empty_bot, secret="", admin_token="adm"))
    assert post(c, payload("hi"), secret="").status_code == 401


def test_admin_endpoints(client):
    assert client.get("/admin/appointments").status_code == 401
    post(client, payload("book a facial with Dion tomorrow at 10am", "e1"))
    post(client, payload("yes", "e2"))
    rows = client.get("/admin/appointments", headers={"X-Admin-Token": "adm"}, params={"user_id": "u1"}).json()
    assert len(rows) == 1 and rows[0]["service"] == "facial"


def test_admin_release_handoff(client):
    r = post(client, payload("let me speak to a real person", "e1")).json()
    assert r["handoff"] is True
    tickets = client.get("/admin/handoffs", headers={"X-Admin-Token": "adm"}).json()
    assert len(tickets) == 1 and tickets[0]["user_id"] == "u1"
    client.post("/admin/handoffs/u1/release", headers={"X-Admin-Token": "adm"})
    assert client.get("/admin/handoffs", headers={"X-Admin-Token": "adm"}).json() == []
    assert post(client, payload("hi", "e2")).json()["state"] == "IDLE"


def test_verify_unit():
    body = b'{"a":1}'
    sig = sign("s", body, 1000)
    verify("s", body, "1000", sig, now=1100)
    with pytest.raises(SignatureError):
        verify("s", body, "1000", sig, now=2000)
    with pytest.raises(SignatureError):
        verify("s", body, "abc", sig, now=1000)
