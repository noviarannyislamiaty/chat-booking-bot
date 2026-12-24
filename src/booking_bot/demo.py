"""End-to-end demo: intent evaluation, scripted transcripts, simulation sweep,
a signed webhook round-trip, and figures. Everything is written to outputs/."""
from __future__ import annotations

import json
import time as _time
from datetime import datetime

from fastapi.testclient import TestClient

from .app import create_app
from .bot import build_bot, fixed_clock
from .config import OUTPUT_DIR
from .render import confusion_png, simulation_png, transcript_png
from .security import SIGNATURE_HEADER, TIMESTAMP_HEADER, sign
from .simulator import (SIM_NOW, evaluate_intents, run_scripted, run_simulation, save_json,
                        transcript_text)

SWEEP = [(0.08, 0.0), (0.25, 0.15), (0.25, 0.30)]


def webhook_demo() -> list[dict]:
    secret = "demo-secret-not-for-production"
    bot = build_bot(":memory:", clock=fixed_clock(SIM_NOW), use_env_llm=False)
    client = TestClient(create_app(bot, secret=secret, admin_token="demo-admin"))
    log = []
    turns = ["hi", "book a facial with Sasha tomorrow at 10am", "yes"]
    for i, text in enumerate(turns):
        payload = {"event_id": f"evt_demo_{i}", "timestamp": SIM_NOW.isoformat() + "Z", "channel": "generic",
                   "sender": {"id": "demo-user-1", "name": "Ana", "locale": "en"},
                   "message": {"type": "text", "text": text}}
        body = json.dumps(payload).encode()
        ts = str(int(_time.time()))
        r = client.post("/webhook", content=body, headers={
            "Content-Type": "application/json", TIMESTAMP_HEADER: ts, SIGNATURE_HEADER: sign(secret, body, ts)})
        log.append({"request": payload, "status": r.status_code, "response": r.json()})
    # replay of the last event and a tampered signature
    r = client.post("/webhook", content=body, headers={
        "Content-Type": "application/json", TIMESTAMP_HEADER: ts, SIGNATURE_HEADER: sign(secret, body, ts)})
    log.append({"request": "replay of evt_demo_2 (same event_id)", "status": r.status_code, "response": r.json()})
    r = client.post("/webhook", content=body, headers={
        "Content-Type": "application/json", TIMESTAMP_HEADER: ts, SIGNATURE_HEADER: "sha256=" + "0" * 64})
    log.append({"request": "bad signature", "status": r.status_code, "response": r.json()})
    bot.schedule.close()
    return log


def main() -> dict:
    t0 = _time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "transcripts").mkdir(exist_ok=True)

    intents = evaluate_intents()
    save_json(intents, "intent_eval.json")
    confusion_png(intents, OUTPUT_DIR / "intent_confusion.png")

    scripted = run_scripted()
    for r in scripted:
        (OUTPUT_DIR / "transcripts" / f"{r['name']}.txt").write_text(transcript_text(r), encoding="utf-8")
    by_name = {r["name"]: r for r in scripted}
    transcript_png(by_name["03_slot_taken_alternatives_en"], OUTPUT_DIR / "transcript_alternatives_en.png",
                   "Velvet Comb Studios (fictional) - booking bot")
    transcript_png(by_name["10_book_id"], OUTPUT_DIR / "transcript_booking_id.png",
                   "Velvet Comb Studios (fictional) - Bahasa Indonesia")

    sweep, failures = [], []
    for typo_rate, off in SWEEP:
        summary, results = run_simulation(300, seed=7, typo_rate=typo_rate, offscript_rate=off)
        sweep.append(summary)
        failures += [{"config": [typo_rate, off], "goal": r.goal, "failure": r.failure, "transcript": r.transcript}
                     for r in results if not r.success]
        if (typo_rate, off) == SWEEP[-1]:
            save_json([{"goal": r.goal, "success": r.success, "turns": r.turns, "transcript": r.transcript}
                       for r in results[:25]], "simulated_dialogues_sample.json")
    save_json(sweep, "simulation_sweep.json")
    save_json(failures, "simulation_failures.json")
    simulation_png(sweep, OUTPUT_DIR / "simulation_results.png")

    webhook = webhook_demo()
    save_json(webhook, "webhook_demo.json")

    metrics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "simulated_clock": SIM_NOW.isoformat(),
        "intent": {k: v for k, v in intents.items() if k not in ("confusion_matrix", "report")},
        "scripted_dialogues": {"total": len(scripted), "passed": sum(r["passed"] for r in scripted),
                               "failed": [r["name"] for r in scripted if not r["passed"]]},
        "simulation_sweep": sweep,
        "webhook_statuses": [w["status"] for w in webhook],
        "runtime_seconds": round(_time.time() - t0, 1),
    }
    save_json(metrics, "metrics.json")
    return metrics


if __name__ == "__main__":
    m = main()
    print(json.dumps({k: m[k] for k in ("intent", "scripted_dialogues", "webhook_statuses", "runtime_seconds")}, indent=2))
    for s in m["simulation_sweep"]:
        print(f"typo={s['typo_rate']} offscript={s['offscript_rate']}: success={s['task_success_rate']} "
              f"turns={s['avg_turns_all']} fallback_turns={s['fallback_turn_rate']}")
