# Catalist meeting memory

An agent that turns 138 messy meeting transcripts into time-aware memory, answers cross-meeting questions with **word-for-word citations checked by code**, and briefs a team before its final meeting.

[![CI](https://github.com/Abdullah-1121/Catalist/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdullah-1121/Catalist/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)

Write-up (architecture, decisions, failures, cost): [`docs/WRITEUP.md`](docs/WRITEUP.md) · Interactive diagram: download [`docs/architecture.html`](docs/architecture.html) and open it in a browser.

## The problem

The questions ask what a team decided, *what changed later*, and who said it. They span 2–4 meetings of transcribed speech ("uh so No we just We keep the L_C_D_."). Plain top-k RAG fails in two ways:

1. **It doesn't know what is current.** It retrieves the early decision and the reversal with equal weight.
2. **Its quotes are not real.** LLMs tidy up disfluent speech, and answers are scored on ≥6 words copied *exactly* from one speaker turn.

The two constraints the system enforces: **memory is an append-only log where "current" is computed**, and **the LLM never writes a quote. It points at turns, and code copies and verifies the words.**

## Architecture

![Architecture: ingest pipeline (top), agent loop and citations (bottom). Green = code, orange = LLM, purple = Postgres.](docs/architecture.png)

Ingest runs a team's meetings in order (a→d). Different teams are independent and can run in parallel.

| LLM (judgement) | Plain code (exact, cheap, tested) |
|---|---|
| Spot decisions etc. in messy speech; name topics; link a decision to the one it replaces | Parsing, turn ids, ordering, windowing, token estimates |
| Choose the next agent step; write 1–3 sentence answers | Card validation; links must hit a real card of the right type and team |
| Group the brief's points | Team filtering, full-text search, quote copying and verification, `answers.json` merge |

## Key engineering decisions

- **Append-only cards, "current" computed.** A change of mind is a *new* decision card with `supersedes = <old id>`, and is never an edit. *Why:* keeps the history that questions like "changed its mind more than once, in which meetings?" need, and a computed status can't go stale. *Trade-off:* if the extractor misses a reversal, the old decision still looks current. That is the main failure mode (see Limitations).
- **Rejected cards are stored with their reason, never dropped silently.** *Failure story:* 121 of the first 129 rejects were number cards where Gemma put the figure in the summary but left `value` empty. Our own validation was throwing away good data. Code now reads the number from the summary, and 110 cards were recovered. We only saw this because rejects were stored.
- **Measure before trusting rules of thumb.** "4 chars/token" undercounts this data by 28%. Messy speech measured **3.13 chars/token**, so windows use ÷3. Check: an estimated 9,999 tokens of turns came to 9,256 real tokens for the *whole* prompt.
- **Own cache and retry for the free tier.** LangChain's `SQLAlchemyCache` uses the full prompt as its primary key, and Postgres rejected it ("index row requires 22104 bytes, maximum size is 8191"). It was replaced by a cache keyed on sha256. Google's 429s carry no `Retry-After` header, so `llm.py` parses "retry in Ns" from the message text.
- **Idempotent, incremental ingest.** Each meeting stores a content hash. An unchanged file is skipped. A changed file re-extracts that meeting *and every later meeting of its team*, because turn ids are positions and later `supersedes` links were built on the old state.

## Verification

| What | Result | Source |
|---|---|---|
| Unit + DB tests | **64 passed** (`uv run pytest`, Postgres container up) | `tests/` |
| Official questions (25) | **22 answered**: 14 correct, 5 half, 3 wrong (hand-checked against transcripts). Q14/Q18/Q20 unanswered (free-tier 503/429, see note) | `eval/official_checks.md`, `answers.json` |
| Citations in `answers.json` | **46/46** pass the official rule (≥6 words, exact, one turn) | `catalist check` |
| Own eval set (10 TS3012 questions, expected answer + proving turns) | **8/10** (7 correct, 2 half, 1 wrong); 19/19 citations valid | `eval/questions.json`, `eval/results.json` |
| Ingest | 95 meetings / 24 teams → **1,934 cards**, 33 rejects (~2%) | Postgres, `docs/WRITEUP.md` |
| Ingest speed (free tier) | median **163 s / meeting**, nearly all rate-limit waiting | `docs/WRITEUP.md` |

Limits: all numbers come from one model (Gemma 4 26B/31B on Google AI Studio's free tier), one run, Nov 2026. The verdicts are by hand from one person. The three wrong answers and their causes are in the write-up.

Tests cover the parser (fails loudly with file:line), windowing, card rules, topic clean-up, quote matching, extraction checks, the LLM cache, and DB idempotency. CI runs `ruff check`, `ruff format --check` and `pytest` against a Postgres service container on every push.

## Quickstart

Requires Docker, [uv](https://docs.astral.sh/uv/), a Google AI Studio API key (free tier works), and the Catalist dataset. The dataset is not in this repo. Place it at `./Catalist_AI_Intern_Build_Test_Data/` (`transcripts/*.txt` + `questions.json`).

```bash
cp .env.example .env               # set LLM_API_KEY
docker compose up -d --wait        # Postgres 18 + pgvector image, localhost:5432
uv sync

uv run --env-file .env catalist ingest TS3012 ES2002      # any team ids
uv run --env-file .env catalist ask TS3012 "Which features did the team drop, and why?"
uv run --env-file .env catalist answer                     # all of questions.json → answers.json (or: answer Q01 Q07)
uv run --env-file .env catalist brief                      # TS3012 brief, final meeting excluded
uv run --env-file .env catalist check                      # verify every citation in answers.json
uv run --env-file .env catalist eval                       # own eval set → eval/results.json
```

`ask` prints the same shape as an entry in `answers.json`:

```json
{
  "answer": "The team decided to drop the speech recognition to save 4.00 EUR and kept the LCD screen because losing it would have resulted in needing many extra buttons ...",
  "citations": [
    {"meeting_id": "TS3006d", "quote": "We lose our whole concept. Uh so No we just We keep the L_C_D_."}
  ]
}
```

| Env var | Required | Purpose |
|---|---|---|
| `LLM_API_KEY` | yes | key for the LLM endpoint |
| `LLM_BASE_URL` | yes (default in `.env.example`) | any OpenAI-compatible endpoint; default Google AI Studio |
| `LLM_MODEL` | yes (default `gemma-4-26b-a4b-it`) | open-weight model id; `--model` overrides it |
| `DATABASE_URL` | yes (default matches compose) | `postgresql+psycopg://…` |
| `EMBED_*` | no | embeddings were tested but are not used by the code yet |

Re-runs are cheap: unchanged meetings are skipped, and every LLM call is cached in Postgres.

> **Free-tier note:** before the deadline the free Gemma endpoint returned 503/429 on almost every call, so Q14, Q18 and Q20 are marked unanswered. Their teams are ingested, and `catalist answer Q14 Q18 Q20` fills them in when the API responds.

## Repository structure

```
src/catalist/
  __init__.py   CLI: ingest | ask | answer | brief | check | eval
  parser.py     transcript → Meeting + Turns; fails loudly on unknown lines
  windows.py    cut a meeting into windows between turns
  extract.py    ingest loop: registry → LLM → per-card checks → store
  cards.py      Card schema + rules a card must pass on its own
  topics.py     topic-name clean-up
  agent.py      LangGraph agent + the brief
  quotes.py     exact-quote check and closest-run fallback
  llm.py        LLM client, sha256 Postgres cache, free-tier retry
  store.py      SQLAlchemy tables
tests/          pytest; conftest.py creates a separate catalist_test DB
eval/           own questions, results, hand checks of official answers
docs/           WRITEUP.md, architecture.svg / .html
```

## Known limitations and next steps

- **Late reversals inside a long final meeting are missed** (Q02, Q12, own E07): no superseding card gets extracted, so a stale decision looks current. *Next:* a second pass per meeting that only checks the registry's current decisions for reversals.
- **Keyword search only** (Postgres full-text). It misses paraphrases. *Next:* pgvector HNSW embeddings on turns and cards, with keyword search kept alongside.
- **The whole team registry goes in every prompt.** That's fine at 30–60 topics. *Next:* show only the topics relevant to the window once a team has hundreds.
- **No window overlap, by choice.** If several proposals are open at a cut, a later decision can link to the wrong one.
- **Speaker roles are found at query time.** *Next:* a per-meeting role table.
- **The free tier dominates runtime.** The same code on a paid or self-hosted endpoint (vLLM, same weights) is a `LLM_BASE_URL` change. Cost estimate for 1,000 meetings is in the write-up.
