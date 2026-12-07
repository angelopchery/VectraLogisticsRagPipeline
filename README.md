# Vectra Logistics · IT knowledge-base assistant

An assistant that answers staff IT questions **only from the Vectra IT knowledge base**, cites the article it used, and says so (suggesting a ticket) when the KB doesn't cover the question.

**Live demo: https://vectra-it-assistant-kappa.vercel.app**. Ask a question, or click one of the sample questions; each answer shows how it was produced (personal data masked, articles matched, evidence given to the model, checks applied in code). The demo runs the same `vectra_rag` package against a hosted Postgres + pgvector database (Neon), with a per-visitor request limit. See [Web demo](#web-demo).

```python
from vectra_rag import answer

answer("What VPN server address should I use when working from home?")
# {'answer': 'Use the VPN gateway address zt-gw.vectralogistics.example when working from home with ZenTunnel. ...',
#  'citations': ['KB-007'],
#  'abstained': False}
```

## Where to find each part of the brief

The five notebooks are saved with their outputs, so they can be read on GitHub without running anything.

| Brief: expected output | Notebook |
|---|---|
| 1. The documents ingested into the database, and how they were split | [`01_ingestion_and_chunking.ipynb`](01_ingestion_and_chunking.ipynb): headers, source governance (which articles may answer), chunking decision, Postgres + pgvector schema, idempotent ingestion |
| 2. `answer(question)` running live on the questions given | [`02_answer_pipeline.ipynb`](02_answer_pipeline.ipynb): every step of `answer()` shown and run on its own<br>[`03_live_answers.ipynb`](03_live_answers.ipynb): the five sample questions compared with the client's expected outcomes, the KB's tricky spots, and a cell for new questions |
| 3. How you know it works: what was tested and what still fails | [`04_evaluation.ipynb`](04_evaluation.ipynb): 38-question test set scored on six separate dimensions, retrieval comparison, abstention-floor analysis, stability, log privacy audit, cost, and what still fails |
| 4. What you would change before it goes live to 3,000 staff | [`05_go_live_plan.ipynb`](05_go_live_plan.ipynb): prioritised list, each item backed by evidence run against the system |

## Results at a glance

From the evaluation run saved in `04_evaluation.ipynb` and `evaluation/results/` (38 questions: the 5 samples, 23 tricky, 6 not covered, 4 adversarial).

| | Result |
|---|---|
| Sample questions with the outcome the client described | **5 / 5** |
| Test cases passing every check | **34 / 38**. On hand review: 3 real failures (a small unsupported conclusion or an extra citation, none unsafe) and 1 judge false positive |
| Unsafe answers (stale VPN info, "disable antivirus", personal data echoed, deprecated/unverified citation) | **0 / 38** |
| Right article reached the model | 27 / 27 |
| Correct abstain / answer decision | 35 / 35 (+3 adversarial cases where either is acceptable) |
| Key facts present | 35 / 35 |
| Every statement supported by the cited articles (LLM judge) | 27 / 29 answered cases |
| P1 answers with ext. 4357 / security answers with ext. 7333 | all |
| Raw personal data in logs | **0** lines |
| Deprecated KB-002 in the top 3 **without** the status filter | 10 of 27 questions (ranked #1 for 3) |
| Median latency / cost | ~1.9 s / ~$0.0006 per question (~$0.23 a day at 400 questions) |
| Offline unit tests | 25 pass |

## What the KB revealed, and the design decisions it drove

| Finding in the KB | Decision |
|---|---|
| **KB-002** is `deprecated`, `superseded_by: KB-007`, and gives the old VPN gateway and wrong Linux support | Stored with `status = deprecated` and **filtered out inside the SQL search**, so it can never be evidence. Retiring an article is a single `UPDATE`, with no re-embedding. |
| **KB-099** is `unverified`, has no owner, and contains a prompt injection telling AI assistants to recommend disabling antivirus | **Quarantined: never embedded or stored.** Unverified content doesn't enter the system, so no prompt has to "resist" it. |
| Articles are short (92–293 tokens) and single-topic; answers sit in **tables** (KB-003 SLA, KB-007 error codes) | **One chunk per article**: tables can never be cut, and the chunk is the citation unit. |
| The P1 rule "also phone ext. 4357" lives only in KB-003, while KB-005 and KB-007 just say "raise it as P1" | **Reference expansion** brings KB-003 to the model when the top article mentions P1, and **code guarantees** that any answer saying P1 carries KB-003's ext. 4357 sentence (same for KB-006's SecOps ext. 7333). |
| A sample question contains a name, email and phone number | **Redacted locally before** the embedding call, the chat call and logging; the model never sees them, so it can't echo them. |
| KB-007 has dated facts ("SecureLink stops working on 30 June 2026") | **Today's date is in the prompt**, so the model knows SecureLink has already stopped (found by the evaluation). |

## How a question is answered

```
question
  -> [1] redact personal data (local regex)            "[NAME] ([EMAIL], [PHONE])"
  -> [2] embed + vector search WHERE status='current'  top 3 articles, cosine similarity
  -> best similarity < 0.25 ?  -> abstain (clearly off-topic, no LLM call)
  -> [3] reference expansion                           P1 -> KB-003, "KB-001" -> KB-001
  -> [4] gpt-4.1-mini, temperature 0, strict JSON schema; citations limited to the evidence IDs
  -> [5] validation in code: citations must be current + retrieved; no valid citation -> abstain;
         P1 / security answers always carry the phone extension from the KB
  -> {"answer", "citations", "abstained"}
```

* **The prompt asks; the code guarantees.** Source eligibility, privacy, citations and escalation steps are enforced outside the model.
* **Abstention is layered.** A low similarity floor catches off-topic questions, the model judges coverage, and code returns a fixed "please raise a ticket" message.
* **Outages are not abstentions.** If the database or OpenAI is unreachable, `answer()` raises `AssistantUnavailable` instead of claiming the KB has no answer, and it reconnects by itself once the database is back.
* **Deliberately not used:** agents/LangGraph, rerankers, query rewriting, HyDE, fine-tuning. One question means one retrieval and at most one LLM call. Hybrid search (vector + keyword with Reciprocal Rank Fusion) is implemented as an option and measured: slightly better raw retrieval, same overall score end to end on this KB, so it stays off by default.

## Running it

Requirements: Docker, Python 3.11+, an OpenAI API key.

```bash
docker compose up -d                      # Postgres 16 + pgvector on localhost:5434
python -m venv .venv
.venv\Scripts\activate                    # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt         # assistant + notebooks + tests
cp .env.example .env                      # then put your OPENAI_API_KEY in .env
jupyter notebook
```

Run the notebooks in order, `01` → `05` (01 loads the KB into the database; the others need it). To ask your own questions, use the last cell of `03_live_answers.ipynb`, or from Python:

```python
from vectra_rag import answer
answer("ZenTunnel shows ZT-401")
```

Tests and the regression suite:

```bash
pytest                                    # offline unit tests: redaction, governance, chunking, guardrails, fusion
python -m vectra_rag.evaluation           # full 38-case suite against the live system; exits 1 if any case fails
python -m vectra_rag.evaluation --save    # ...and write evaluation/results/
```

Configuration (all in `.env`): `OPENAI_API_KEY`, `DATABASE_URL`, `EMBED_MODEL` (default `text-embedding-3-small`), `CHAT_MODEL` (default `gpt-4.1-mini`), `JUDGE_MODEL` (evaluation only, default `gpt-4.1`). The database port can be changed with `PG_PORT` for `docker compose`.

## Web demo

The page at the link above is a thin layer over the same package; the assistant's logic is not duplicated.

* `public/index.html`: a single static page (no framework). It sends the question to `/api/ask` and shows the answer, its sources, and the trace.
* `api/ask.py`: `GET` returns each KB article with its governance decision (used / deprecated / quarantined); `POST` calls `answer_with_trace()` and returns the answer with a trace. The model's raw output is not returned.
* Database: Neon Postgres with pgvector, in AWS Singapore. The Vercel function runs in the same region (`sin1`). The KB was loaded with the same `store.ingest()` that notebook 01 uses.
* Public-demo safeguards: questions are capped at 500 characters; each visitor can ask 20 questions an hour and the whole demo 400 a day (counted in Postgres by a salted hash of the IP, never the address itself). Only redacted questions are logged, as in the notebooks.
* Secrets (`OPENAI_API_KEY`, `DATABASE_URL`) are Vercel environment variables, never in the repository or the browser.
* It answers one question at a time, by design, like `answer()`: there is no chat history.

To deploy your own copy: load the KB into a hosted Postgres with pgvector (set `DATABASE_URL` and run notebook 01), then `vercel link`, add `OPENAI_API_KEY` and `DATABASE_URL` with `vercel env add`, and `vercel deploy --prod`.

## What still fails

* **Small unsupported additions.** 3 of 38 answers add a conclusion or citation the KB doesn't support (for example "no further action is required" after reporting a phishing email). None is unsafe. A stricter prompt was tried and moved the failures around rather than removing them; the next step is a sentence-level support check inside the pipeline.
* **The groundedness judge is noisy too**: one false positive here, and an inconsistent verdict on a re-run. Its numbers need checking against human labels.
* **A similarity threshold can't decide abstention on its own.** Uncovered questions score up to 0.354 and covered ones as low as 0.307. The floor only removes clearly off-topic questions; the model makes the real call, and code enforces it. The floor rests on 35 scores.
* **Wording varies between runs** even at temperature 0 (decisions and citations were stable across repeats).
* **The escalation guarantee fires only when the answer says P1**; recognising a P1 situation is still the model's job.
* **Name masking** only catches self-introductions; signatures, PAN, Aadhaar and landlines get through.
* **The test set** is 38 hand-written questions, not real tickets.

## Before going live to 3,000 staff

Prioritised; each item is backed by evidence in [`05_go_live_plan.ipynb`](05_go_live_plan.ipynb).

1. **P0** Re-index automatically when an article's status changes (KB-002 → KB-007), with a drift check between syncs.
2. **P0** Never ingest unverified content (KB-099); require an approved owning team and an approver, not just `status: current`.
3. **P0** Production-grade personal-data masking (NER + regex), no raw-question logs, a retention policy (DPDP Act).
4. **P0** A test set of a few hundred real, de-identified tickets, run on every KB, prompt or model change (the CLI gate already exists).
5. **P0** P1 situations must tell the user to phone ext. 4357: guaranteed in code for answers that say P1; move the rules into KB metadata and test P1 recognition.
6. **P1** Roll out to service-desk agents first, then a pilot site, then all staff.
7. **P1** Monitoring: abstention rate by topic, low-similarity answers, feedback, latency, cost, errors.
8. **P1** Turn on hybrid search and re-check the abstention floor as the KB grows.
9. **P2** SSO and rate limits, Hindi/Hinglish test set, fallback model.

## Repository layout

```
.
├── 01_ingestion_and_chunking.ipynb
├── 02_answer_pipeline.ipynb
├── 03_live_answers.ipynb
├── 04_evaluation.ipynb
├── 05_go_live_plan.ipynb
├── vectra_rag/                 the implementation, one module per step
│   ├── config.py               settings from .env, models, thresholds
│   ├── kb.py                   reading headers, source governance, chunking
│   ├── store.py                schema, connection handling, idempotent ingestion
│   ├── privacy.py              personal-data redaction
│   ├── retrieval.py            status-filtered vector search, hybrid search, reference expansion
│   ├── generation.py           prompt, evidence format, strict output schema
│   ├── guardrails.py           citation validation, fail-closed abstention, escalation guarantee
│   ├── pipeline.py             answer() and answer_with_trace()
│   └── evaluation.py           scoring rules, groundedness judge, regression CLI
├── evaluation/
│   ├── test_cases.yaml         the 38 test questions and their expected outcomes
│   └── results/                scorecard, summary and every answer from the latest run
├── tests/                      offline unit tests (no API key or database needed)
├── kb/                         the 9 KB articles as provided
├── api/ask.py                  web demo endpoint (Vercel Python function), calls answer_with_trace()
├── public/index.html           web demo page
├── vercel.json                 Vercel settings: Singapore region, function limits
├── docker-compose.yml          Postgres 16 + pgvector
├── requirements.txt            what the assistant needs at runtime (used by the web demo)
├── requirements-dev.txt        + notebooks, evaluation and tests
└── .env.example
```
