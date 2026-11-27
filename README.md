# Curling Referee API

A side-of-the-sheet referee service for a curling practice match.  It records
stones in the house and pairwise "who is closer to the button" measurements, then
reports **every end score still consistent with the strict closeness order** and
decides when the next end may be opened.

- FastAPI + Swagger UI at `/docs`
- SQLite storage (WAL, serialised writers)
- Docker Compose startup

## Run

```bash
docker compose up --build
```

Then open <http://localhost:8000/docs>.  Data lives in the `curling-data` volume
(`/data/curling.db`).

Local (no Docker):

```bash
pip install -r requirements.txt
CURLING_DB=curling.db uvicorn app.asgi:app --host 0.0.0.0 --port 8000
```

Tests:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Rules encoded

- **First hammer.** Set `first_hammer` when creating a match.  It is the team
  that throws *last* (holds the hammer) in end 1.  It may be changed via
  `PUT /matches/{id}/first-hammer` only before stones are registered.
- **Stones.** Register red/yellow stones in the house per end, at most 8 of each
  colour.
- **Measurements.** Add strict pairwise comparisons `closer_id < farther_id`.
  A comparison that contradicts the current partial order (would create a cycle)
  is rejected with `409`.
- **Possible end scores.** For every strict total order consistent with the
  measurements, the score is the number of leading stones of one colour before
  the first opponent stone (i.e. how many of your stones are closer than *all*
  opponents).  All such scores are listed in `possible_scores`.  An empty house
  yields the single blank result `{"team": null, "points": 0}` (blank = 0 points).
- **Totals.** `total` sums only ends whose score is already uniquely determined
  (`scored: true`).  Ambiguous ends contribute nothing yet.
- **Opening the next end.** `POST /matches/{id}/ends/{n}/open-next` succeeds once
  all possible scores imply the same hammer.  The **scoring team throws first**
  next end, so the opponent holds the hammer; a **blank end carries the hammer
  over**.  Opening twice returns `409`.
- **Corrections.** `PUT /matches/{id}/ends/{n}/comparisons` replaces the whole
  measurement set atomically.  Totals are recomputed automatically.  A
  replacement that cycles is rejected.  If end `n+1` has already been opened,
  the corrected set must still uniquely imply its hammer; otherwise the whole
  correction is refused and stored measurements, scores and totals are unchanged.
- **Thinking-time clock (optional).** Create the match with
  `time_limit_seconds` to give each team that total thinking budget for the
  whole match.  The referee starts the clock of every end
  (`POST .../ends/{n}/clock/start`); the **non-hammer team runs first**, teams
  alternate per throw, 16 throws per end.  Starting end 1 locks the first
  hammer.  Confirm each delivered throw by end and throw number
  (`POST .../ends/{n}/throws/{k}/confirm`); every valid confirmation switches
  the running clock to the other team.  Numbers must be sequential — skips are
  rejected with `409`; re-confirming an already stored throw is idempotent
  (`200`, no extra deduction, no team switch).  The 16th confirmation stops
  the clock and the next end continues with the leftover times.  A timed end
  needs all 16 confirmed throws before `open-next` is allowed.  All timing
  uses absolute server time, so downtime while a clock runs is charged as
  usual.  `GET /matches/{id}/clock` reports the current throwing team, next
  throw number and both remaining times; once a team's remaining time reaches
  zero the response names the timed-out side and further confirmations and
  `open-next` are rejected with `409`.
- **Concurrency.** Every mutation runs inside `BEGIN IMMEDIATE`, so an "open
  next end" racing a "correct measurement" resolves to exactly one of the two
  serial orders; the committed state always matches one of them.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/matches` | Create match with `first_hammer` (optional `time_limit_seconds`) |
| GET | `/matches` | List matches |
| GET | `/matches/{id}` | Match with totals and all ends |
| PUT | `/matches/{id}/first-hammer` | Set first hammer before play |
| GET | `/matches/{id}/ends/{n}` | One end with possible scores |
| POST | `/matches/{id}/ends/{n}/stones` | Register a stone (`color`) |
| DELETE | `/matches/{id}/ends/{n}/stones/{stone}` | Remove a stone and its measurements |
| POST | `/matches/{id}/ends/{n}/comparisons` | Add `closer_id < farther_id` |
| DELETE | `/matches/{id}/ends/{n}/comparisons/{id}` | Remove one measurement |
| PUT | `/matches/{id}/ends/{n}/comparisons` | Replace all measurements (correction) |
| POST | `/matches/{id}/ends/{n}/open-next` | Open end `n+1` |
| POST | `/matches/{id}/ends/{n}/clock/start` | Start the end's thinking-time clock |
| POST | `/matches/{id}/ends/{n}/throws/{k}/confirm` | Confirm throw `k` (idempotent resend) |
| GET | `/matches/{id}/clock` | Current team, throw number, remaining times |

Each end response includes `possible_scores`, `scored`, `score`,
`next_hammers` and `next_end_opened`.

## Layout

```
app/scoring.py   pure score enumeration (validated against brute force)
app/clock.py     pure thinking-time accounting (throw order, remaining time)
app/service.py   rules, corrections, opening, clock lifecycle, match loading
app/db.py        SQLite schema + serialised transactions
app/main.py      FastAPI routes
app/asgi.py      uvicorn entry point
tests/           API, scoring-vs-brute-force, clock and concurrency tests
```
