"""Command line: interactive chat, demo, server, and a payload signer.

    python -m booking_bot chat [--now 2026-12-21T09:00] [--lang id]
    python -m booking_bot demo
    python -m booking_bot serve --port 8000
    python -m booking_bot sign --secret S --text "hi" --user u1
"""
from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from datetime import datetime


def _chat(args) -> None:
    from .bot import build_bot, fixed_clock
    clock = fixed_clock(datetime.fromisoformat(args.now)) if args.now else None
    bot = build_bot(args.db, clock=clock)
    print("Velvet Comb Studios (fictional) booking bot. Ctrl-D to quit.")
    while True:
        try:
            text = input("you> ")
        except EOFError:
            print()
            break
        r = bot.handle(args.user, text, args.name, args.lang)
        print("bot> " + r.text.replace("\n", "\n     "))
        if r.quick_replies:
            print("     " + "  ".join(f"[{q}]" for q in r.quick_replies))
        if args.debug:
            print(f"     ({r.intent} {r.confidence:.2f} via {r.intent_source}; state={r.state})")


def _sign(args) -> None:
    from .security import SIGNATURE_HEADER, TIMESTAMP_HEADER, sign
    payload = {"event_id": f"evt_{uuid.uuid4().hex[:12]}", "channel": "generic",
               "sender": {"id": args.user, "name": args.name, "locale": args.lang},
               "message": {"type": "text", "text": args.text}}
    body = json.dumps(payload)
    ts = str(int(time.time()))
    print(json.dumps({"headers": {TIMESTAMP_HEADER: ts, SIGNATURE_HEADER: sign(args.secret, body.encode(), ts)},
                      "body": body}, indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="booking_bot")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chat")
    c.add_argument("--db", default=":memory:")
    c.add_argument("--now", default=None, help="freeze the clock, e.g. 2026-12-21T09:00")
    c.add_argument("--user", default="cli-user")
    c.add_argument("--name", default="Guest")
    c.add_argument("--lang", default="en")
    c.add_argument("--debug", action="store_true")
    sub.add_parser("demo")
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    g = sub.add_parser("sign")
    g.add_argument("--secret", default=os.environ.get("WEBHOOK_SECRET", ""))
    g.add_argument("--text", required=True)
    g.add_argument("--user", default="user-1")
    g.add_argument("--name", default="Ana")
    g.add_argument("--lang", default="en")
    args = p.parse_args(argv)
    if args.cmd == "chat":
        _chat(args)
    elif args.cmd == "demo":
        from .demo import main as demo_main
        demo_main()
    elif args.cmd == "serve":
        import uvicorn
        from .app import create_app
        uvicorn.run(create_app(), host=args.host, port=args.port)
    elif args.cmd == "sign":
        _sign(args)


if __name__ == "__main__":
    main()
