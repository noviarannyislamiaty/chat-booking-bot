# Appointment Booking Chatbot (Messaging Webhook)

A transactional chatbot for **Velvet Comb Studios (fictional)**, an invented hair and beauty salon chain. Customers
message it on a chat channel to **book, reschedule and cancel appointments**, ask about **hours, prices, services and
location**, or ask for a **human**. It runs fully offline: a classic NLU pipeline (no LLM needed), a finite-state
dialogue manager and a SQLite diary that refuses double bookings.

All names, people, prices, the address and all data are fictional and synthetic.

![Booking with alternatives](outputs/transcript_alternatives_en.png)

## The client problem

The salon's front desk loses time to repetitive chat messages ("do you have anything tomorrow at 3?", "can I move my
colour to Friday?"). They wanted a bot on their messaging channel that:

- understands free-text requests, including dates like "tomorrow at 3pm" or "next Friday", in English and Indonesian;
- checks **real availability** (opening hours, each stylist's days and skills, service durations) and never double books;
- always shows a summary and books only on an explicit "yes";
- answers the common questions, and hands the chat to staff when asked or when it is stuck;
- plugs into any messaging platform through a signed webhook.

## Solution

| Piece | What it does |
|---|---|
| **Webhook** (`app.py`) | FastAPI `POST /webhook` for a generic JSON payload; HMAC-SHA256 signature + timestamp check (replay window 300 s); idempotent on `event_id`; admin endpoints for appointments and handoff tickets. |
| **Intent classifier** (`nlu/intent.py`) | TF-IDF (word 1-2-grams + char 2-5-grams) + logistic regression on 797 synthetic utterances, 15 intents. Entities are replaced by placeholders first ("book a xsvcx xdatex"). Below a 0.40 confidence it falls back to keyword rules, then (optional) to Claude. A typo-tolerant guard stops "cnacel" being read as "reschedule". |
| **Slot filling** (`nlu/slots.py`, `nlu/dates.py`) | Service (synonyms, men's context, fuzzy match for typos), stylist or "anyone", option numbers, and rule-based date/time parsing in English and Indonesian. |
| **Dialogue manager** (`dialogue.py`) | States `IDLE, COLLECT, CONFIRM, SELECT_APPT, CANCEL_CONFIRM, OFFER_HANDOFF, HANDOFF`. Asks only for missing slots, validates each one, offers the 3 nearest free slots when a time is taken, supports corrections ("make it 11am instead"), FAQ questions in the middle of a booking, and switching task. A strict yes/no check: "ok wait" never confirms a booking. |
| **Sessions** (`sessions.py`) | Per-user state in an in-memory dict, written through to SQLite, so a restart resumes the conversation; 30-minute idle reset. |
| **Diary** (`schedule.py`) | SQLite schema for stylists, appointments, handoff tickets. Enforces opening hours, closed Sundays, stylist days and skills, duration fitting before closing, a 30-minute grid, 60-day horizon, and overlap checks inside `BEGIN IMMEDIATE` transactions. |
| **Templates** (`templates.py`) | Every bot message in English and Indonesian, with localised date, time and opening-hours formatting; language detected per message, sticky per user. |
| **LLM adapter** (`llm.py`) | Optional. Used only if `ANTHROPIC_API_KEY` is set and the `anthropic` package is installed, and only when the local model is unsure and no keyword matched. Its answer must be one of the known labels; anything else, an error or a refusal is ignored. |
| **Simulator** (`simulator.py`) | Scripted dialogues plus an agenda-based simulated user, judged against the SQLite diary. |

### Architecture

```
messaging platform ──POST /webhook (signed JSON)──► FastAPI app
                                                     │ verify HMAC + timestamp, dedupe event_id
                                                     ▼
                                              DialogueManager.handle(user, text)
             ┌───────────────────────────────────────┼──────────────────────────────┐
             ▼                                       ▼                              ▼
   IntentClassifier                          Slot extraction                 SessionStore
   TF-IDF+LR → keywords → (Claude)           service/stylist/date/time       dict cache + SQLite
             └──────────────────► finite-state dialogue policy ◄──────────────────┘
                                             │ validate / find slot / alternatives / book
                                             ▼
                                  Schedule (SQLite, transactional)
                                             │
                                             ▼
                         JSON reply: texts, quick replies, state, event, handoff flag
```

### Webhook contract (generic, not tied to any vendor)

Request headers: `X-Webhook-Timestamp: <unix seconds>`, `X-Webhook-Signature: sha256=<hex>` where the HMAC-SHA256 key
is the shared secret and the message is `"<timestamp>." + raw body`.

```json
{
  "event_id": "evt_123",
  "timestamp": "2026-12-21T09:00:00Z",
  "channel": "generic",
  "sender": {"id": "user-42", "name": "Ana", "locale": "en"},
  "message": {"type": "text", "text": "book a haircut tomorrow at 3pm"}
}
```

Response (the platform adapter relays `replies` and renders `quick_replies` as buttons):

```json
{
  "status": "ok", "event_id": "evt_123", "recipient": "user-42",
  "replies": [{"type": "text", "text": "Do you have a preferred stylist for the Cut & Style? ..."}],
  "quick_replies": ["Mira", "Theo", "Anyone"],
  "state": "COLLECT", "intent": "book", "confidence": 0.71, "intent_source": "model",
  "expecting": "stylist", "handoff": false, "event": null, "lang": "en"
}
```

`event` is `{"type": "booked" | "rescheduled" | "cancelled", "appointment_id": N}` on the turn a change is committed.
Wrong or missing signature, or a stale timestamp: `401`. Invalid payload: `422`. A repeated `event_id`:
`{"status": "duplicate", "replies": []}` with no second booking. Non-text messages get a polite text-only reply.

Date conventions: a plain weekday ("friday") means its next occurrence, today included; "next Friday" means the
Friday of the following calendar week; numeric dates are day-first ("23/12"); a bare hour 1-7 means afternoon.

## How to run

```bash
python3 -m pip install -r requirements.txt
python3 scripts/generate_data.py          # optional: data/ is committed and seeded (seed 20261219)
python3 -m pytest -q                       # 182 tests
python3 scripts/run_demo.py                # writes everything in outputs/ (about 15 s)

# chat in the terminal (clock frozen so the seeded diary matches the demo)
PYTHONPATH=src python3 -m booking_bot chat --now 2026-12-21T09:00 --debug

# run the webhook server
WEBHOOK_SECRET=change-me ADMIN_TOKEN=change-me PYTHONPATH=src python3 -m booking_bot serve --port 8000
PYTHONPATH=src python3 -m booking_bot sign --secret change-me --text "hi"   # prints signed headers + body
```

The SQLite file (`BOOKING_BOT_DB`, default `booking_bot.db`) is created and seeded at first start; it is not shipped.
Optional: `pip install anthropic` and set `ANTHROPIC_API_KEY` to enable the Claude fallback (model
`claude-opus-5-5`, overridable with `BOOKING_BOT_LLM_MODEL`; it sends the beta server-side `fallbacks` option so a
declined request is retried on another model).

## Measured demo results

All numbers below come from `python3 scripts/run_demo.py` (files in `outputs/`, `metrics.json` has everything).
The simulated clock is Monday 21 Dec 2026, 09:00.

### Intent classification (held-out set)

The test set uses **different sentence templates** from the training set (every fifth template is held out), so it
measures generalisation to unseen phrasings, not memorisation. 797 training and 210 test utterances, 15 intents.

| Metric | Value |
|---|---|
| Model only (TF-IDF + LR) accuracy | **75.2%** (macro F1 0.764) |
| With confidence threshold + keyword fallback | **82.9%** (macro F1 0.858) |
| Accuracy, English / Indonesian (with fallback) | 78.9% / 89.0% |
| Returned "unknown" | 0.95% |

The main confusions (see `outputs/intent_confusion.png`) are `inform` vs `book` ("a manicure", "with Dion") and
`reschedule` vs `book` ("can I rebook my facial"). In the dialogue the first one is harmless, because both start or
continue a booking with the extracted slots.

![Confusion matrix](outputs/intent_confusion.png)

### Scripted dialogues

14 of 14 scripted conversations reach their expected outcome: one-message booking, step-by-step booking, taken slot
with alternatives, closed Sunday, change at confirmation, FAQ in the middle of a booking, reschedule, cancel with two
appointments, handoff and return, Indonesian booking and reschedule, repeated misunderstanding leading to a human,
unqualified stylist, FAQ-only chat. Transcripts: `outputs/transcripts/*.txt`.

### Simulated users (300 dialogues per setting)

Goals are drawn at random (about 60% book, 14% reschedule, 12% cancel, 9% FAQ, 5% handoff; about 20% in Indonesian).
The simulated user phrases things with its own templates, adds typos, sometimes says something off-script, accepts the
first alternative when its time is taken, and rejects a confirmation that does not match its goal. A dialogue counts
as a success only if the SQLite diary ends up in the goal state. The diary is re-seeded every 30 dialogues.

| Setting | Task success | Avg user turns | Bot "didn't understand" turns | Alternative accepted |
|---|---|---|---|---|
| typo 8%, off-script 0% | 300/300 (100%) | 3.77 | 0.27% | 34.3% |
| typo 25%, off-script 15% | 300/300 (100%) | 4.11 | 5.83% | 32.0% |
| typo 25%, off-script 30% | 300/300 (100%) | 4.57 | 11.45% | 32.0% |

Average turns per goal in the first setting: book 4.75, reschedule 3.28, cancel 2.00, FAQ 1.00, handoff 1.00.

![Simulation results](outputs/simulation_results.png)

**Read the 100% with care.** The simulated user is cooperative: it reads the bot's `expecting` field, picks from the
bot's suggestions and retries with a clean rephrase. These runs show that the dialogue logic, slot validation and
diary stay consistent under noise; they are not a forecast of success with real customers.

The simulator did earn its keep. Earlier runs exposed bugs that are now fixed and covered by tests:

- "ok wait" and "tunggu ya" at the confirmation step were read as yes and **committed a booking**; yes/no is now strict and hesitation words block it;
- a weak "handoff" guess for "hmm let me think" sent customers to staff; handoff now needs confidence of at least 0.70 or a keyword;
- "schedule" was fuzzy-matched to "reschedule" and "cnacel" was classified as reschedule;
- "beadr trim" matched the generic "trim" (a haircut), and "men's hiarcut" lost the men's context;
- a time-parsing regex bug made "at 5" and "11:00" unreadable;
- one shared diary for all 300 dialogues filled up with bookings, so later goals failed for lack of capacity; the diary is now re-seeded per block.

### Webhook round trip

`outputs/webhook_demo.json`: three signed messages book a facial (200, 200, 200), a replay of the last `event_id`
returns `duplicate` (200, no second booking), and a forged signature returns 401.

## What is tested / not tested

**Tested (182 pytest tests, about 6 s, no network):**

- date/time parsing (57 cases incl. Indonesian, rollover to next month/year, invalid dates) and slot extraction with typos;
- intent model: deterministic data, no template overlap between train and test, accuracy floor on the held-out set, keyword fallback, typo guard, LLM fallback order and error handling (with a fake);
- the Claude adapter with a **mock client only**: request shape, label validation, refusal handling, disabled without a key;
- every scheduling rule, partial overlaps, back-to-back bookings, ownership checks, reschedule over its own slot, alternatives, seed consistency, and 12 threads racing for one slot (exactly one wins);
- dialogue flows end to end, including corrections, hesitation, FAQ mid-flow, handoff and release, Indonesian, session restore after a cache drop, session expiry, user isolation;
- webhook: valid, forged, missing, stale and tampered signatures, 422 validation, idempotency, non-text messages, admin auth and handoff release (FastAPI `TestClient`);
- the simulator: scripted dialogues pass, determinism, noise raises fallback rate, and its phrasings round-trip through the parser.

**Not tested / limitations:**

- No real messaging platform, real users or real traffic; the payload is a documented generic shape and each vendor needs a small adapter.
- The Claude fallback was never called against the live API (no key used, no network in tests).
- Intent data is synthetic and template-based; real chat logs would be needed before production, and accuracy on real messages will differ from 82.9%.
- The date parser is rule-based: no time zones, no ranges ("between 2 and 4"), no "the week after next", vague times ("afternoon") are not turned into slots.
- One salon location, no payments, deposits, reminders or staff UI. Handoff opens a ticket in SQLite; routing it to an agent inbox is not built.
- SQLite with a process-level lock is fine for one instance; several workers would need a server database with an exclusion constraint.
- Under load and long-running operation (memory of the session cache, DB growth) were not measured.

## Project layout

```
src/booking_bot/   app.py, bot.py, dialogue.py, schedule.py, sessions.py, templates.py, security.py,
                   llm.py, simulator.py, render.py, demo.py, cli.py, datagen.py, config.py, nlu/
data/              utterances_train.csv, utterances_test.csv, seed_appointments.csv (all synthetic, seeded)
tests/             182 pytest tests
scripts/           generate_data.py, run_demo.py
outputs/           metrics.json, intent_eval.json, simulation_sweep.json, webhook_demo.json,
                   transcripts/, *.png
```
