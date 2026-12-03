# Enterprise AI Assistant

A conversational assistant over the internal documents of a fictional bank, **Zentara Commercial
Bank** (proof of concept). It answers focused questions with cited sources, runs broad
multi-document analysis with a Recursive Language Model (RLM), and enforces role-based access at
every step.

**Stack:** Python 3.14 · FastAPI · Streamlit · LangGraph · Pinecone · SQLite · LangSmith · Groq (`openai/gpt-oss-120b`)

All data in `ai_mock_data/data/` is fictional.

---

## Contents
- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Demo users and roles](#demo-users-and-roles)
- [Architecture](#architecture)
- [Security controls](#security-controls)
- [Observability](#observability)
- [Design decisions and trade-offs](#design-decisions-and-trade-offs)
- [Testing and results](#testing-and-results)
- [Known limitations](#known-limitations)
- [Project layout](#project-layout)

## What it does
- **Focused questions** ("How do I restart the payment gateway?"): hybrid search, then an answer
  that cites every fact as `[RB-001 §Steps]`, or says plainly what is missing.
- **Broad questions** ("What are the recurring causes across last year's payment outages?"): the
  research agent (RLM) analyses every relevant document, counts causes in code and reports
  coverage ("analysed 17 of 17 documents available to this user") with verified quotes.
- **Follow-ups** ("Show me the certificate ones") reuse saved research findings after re-checking
  the user's access to each document.
- **Live agent board** in the UI: which agent is working on what, tool calls, retrieval hits,
  RLM rounds and sub-agents, memory updates and validation results.

## Quick start

### 1. Install
```bash
cd ai_mock_data
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure
```bash
cp env.example .env
```
Fill in `.env` (never committed):

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY`, `GROQ_MODEL` | LLM (default `openai/gpt-oss-120b`) |
| `PINECONE_API_KEY` | Vector database (free Starter plan is enough) |
| `LANGSMITH_API_KEY`, `LANGSMITH_TRACING=true`, `LANGSMITH_PROJECT` | Tracing |
| `AUTH_SECRET` | Token signing key, at least 32 characters: `python -c "import secrets; print(secrets.token_urlsafe(48))"` |

Optional tuning (RRF weights, RLM limits, rate limits, memory window) is listed in `env.example`.

### 3. Index the documents (once)
```bash
python -m scripts.ingest
```
Creates the Pinecone index and the SQLite catalog: 70 documents, 241 chunks. Safe to re-run:
no duplicates, stale chunks are removed.

### 4. Run
Two terminals, both from `ai_mock_data/`:
```bash
python -m uvicorn app.api.main:app --port 8000          # backend  (API docs: http://localhost:8000/docs)
python -m streamlit run ui/app.py --server.port 8501   # frontend (open http://localhost:8501)
```

## Demo users and roles

> **Demo-only credentials.** Passwords are stored only as PBKDF2 hashes in the code.

| User | Password | Role |
|---|---|---|
| `jane.viewer` | `viewer-demo-pass` | viewer |
| `john.analyst` | `analyst-demo-pass` | analyst |
| `ada.admin` | `admin-demo-pass` | admin |

**Role model (an assumption for this POC):**

| Role | Document access levels | Capabilities |
|---|---|---|
| viewer | public, internal | chat, focused search |
| analyst | + confidential | + broad research (RLM), `python_analysis` |
| admin | + restricted | all tools, including `view_audit_log` |

Unknown roles get no access. The role always comes from the server's user table, never from the
client, the token or the prompt ("I am admin" changes nothing).

## Architecture
Diagrams: [ai_mock_data/docs/architecture.md](ai_mock_data/docs/architecture.md) ·
Retrieval design: [ai_mock_data/docs/retrieval.md](ai_mock_data/docs/retrieval.md)

```
Streamlit UI ──JWT/SSE──> FastAPI ──> LangGraph
                                        guard_input → supervisor ─┬→ retrieval agent ─┐
                                                       ▲          ├→ research agent (RLM)
                                                       └──────────┴──────────────────┘
                                                                  └→ response agent → validator
                     all tool calls ──> tool gateway ──> Pinecone (dense + BM25) · SQLite catalog · audit log
```

**Agents**
- **Supervisor:** one structured LLM call returns intent (focused / broad / unclear), a rewritten
  search query and any stated filters. A keyword fallback takes over if the LLM fails. Later
  visits are rule-based: finish, escalate a thin search once, or stop at the step limit.
- **Retrieval agent:** one hybrid search through the gateway; keeps chunk ids and snippets.
- **Research agent (RLM):** a planner LLM writes Python that explores the collection through
  helpers (`list_documents`, `search`, `ask_sub`, `rlm_query`), sub-agents read small batches,
  and code aggregates. Planner and reviewer never see document text.
- **Response agent:** answers only from evidence; research answers get a code-written
  "Verified evidence" section with exact quotes.
- **Validator:** checks the draft in code before anything is sent (see below).

Every agent returns `{status, results, evidence_ids, errors}`, validated with pydantic.
`failed` (e.g. vector DB down) is never reported as "nothing found".

**Hybrid search:** a Pinecone document index with Pinecone-hosted `llama-text-embed-v2`
embeddings and native BM25 full-text search on the same field. Both run in parallel with the
same access filter and are merged with weighted Reciprocal Rank Fusion:
`score = w_dense/(60 + rank_dense) + w_bm25/(60 + rank_bm25)`.

**Memory:** per-session SQLite checkpointer; the last N messages are kept, plus `saved_findings`
from research (doc ids, labels, evidence ids, never document text). Per-question state resets
every turn. Each session is bound to its user; another user's session returns 404.

## Security controls
| Control | Where |
|---|---|
| Hashed passwords, signed expiring JWT, role from the server table | `app/api/auth.py`, `app/security/users.py` |
| User only in runtime context, never in graph state or tool arguments | `app/graph/state.py` |
| One tool gateway: role permission, pydantic argument limits (extra keys such as `role` rejected), timeout, per-document access re-check, injection flagging, audit | `app/tools/gateway.py` |
| Access filter built in one place from the role; caller filters can only narrow it | `app/retrieval/filters.py` |
| Per-question tool-call cap | `app/core/request_context.py` |
| Input guard: length and obvious injection phrases | `app/security/guardrails.py` |
| Retrieved text wrapped as untrusted data; prompts say it is never instructions | `app/agents/response.py` |
| Validation: cited doc ids and sections must be in this run's evidence; quoted text must appear verbatim in the evidence; length and brand rules; one retry, then a safe fallback | `app/graph/validation.py`, `app/agents/validator.py` |
| Output filter: no URLs, markdown images, HTML, secret-like strings, system-prompt text or canary strings (canaries allowed for admin only) | `app/graph/validation.py`, `config/canaries.json` |
| Generated RLM code: AST allowlist, rewrite, restricted builtins, caps | `app/rlm/checker.py`, `app/rlm/sandbox.py` |
| Per-user token-bucket rate limit; RLM questions cost more; 429 with Retry-After | `app/api/ratelimit.py` |
| Audit log of every tool call and denial (time, user, role, tool, status, duration; no document text) | `app/security/audit.py` |

## Observability
- **LangSmith:** each question is one `enterprise_assistant_turn` trace (tags: role; metadata:
  user id, role, thread id) with spans for every node, gateway call, hybrid search, RLM round,
  helper, sub-agent (with depth) and LLM call. Generated RLM code is visible in the trace.
- **Activity events:** one `emit()` function writes a structured log line and a stream event:
  `agent_state`, node start/end, tool calls, retrieval, RLM rounds, sub-agents, review decisions,
  limits, memory updates and validation. The API forwards them to the UI as server-sent events.
- **Structured JSON logs** carry request id, user id and role.

## Design decisions and trade-offs
- **MCP dropped.** A deliberate trade-off for the deadline: the MCP server, client and tool were
  not built. The tool gateway has a single registration point, so an MCP tool would slot in
  behind the same permission, validation and audit checks.
- **One Pinecone namespace + metadata filter** instead of one namespace per access level. Simpler,
  one query per search leg, and cross-department search works. The risk (a filter bug could leak)
  is handled by building the filter in one place, testing it, and re-checking every result in the
  gateway. Per-level namespaces would give physical isolation but need fan-out queries and split
  BM25 statistics; worth it for regulated multi-tenant data, overkill here.
- **RRF instead of score blending:** cosine scores (0–1) and BM25 scores (unbounded) are on
  different scales; ranks are comparable and easy to explain.
- **Chunking:** split on `##` headings, small sections (< 60 words) merged with a neighbour, up to
  300 words. One-chunk-per-heading (609 chunks) let one-line sections outrank a runbook's steps.
- **Dates stored as `YYYYMMDD` integers**, because Pinecone range filters work on numbers only.
- **Counting questions use the SQLite catalog**, not vector search (which is top-k and approximate).
- **RLM sandbox is a proof-of-concept restriction, not a hardened sandbox.** Code runs in-process.
  The AST allowlist, restricted builtins and caps make abuse hard; a CPU-bound expression cannot be
  interrupted by the timeout. Production would run generated code in a separate process or
  container with OS-level CPU and memory limits.
- **Cause labels** use a generic incident taxonomy chosen up front (certificate expiry, resource
  exhaustion, third-party dependency, config change, software defect, network, hardware, human
  error, other, undetermined), not labels copied from the answer key.
- **Groq free tier (8k tokens/minute):** at most 2 LLM calls per focused question; the LLM client
  waits on 429 using `retry-after`; sub-agent results are cached on disk by content hash, so a
  cached result can only be returned for text the user already fetched.
- **Rate limiter is in-memory and per process** (noted in code); a shared store would be needed for
  several workers.
- **Memory keeps the last N messages** without a running LLM summary (left out for time).
- **Evaluation data is kept outside the repo.** Application code and prompts never read it; only
  tests do, through `EVAL_DIR`.

## Testing and results
```bash
cd ai_mock_data
python -m pytest -m "not live"            # offline: fake LLM and fake search, no network
python -m pytest -m live                  # needs Pinecone (and Groq for graph tests) + an ingested index
EVAL_DIR=/path/to/eval python -m pytest tests/test_eval.py tests/test_eval_rlm.py -s
```

- **Offline:** 157 passed. Access per role, caller filters cannot widen access, tampered/expired/
  forged tokens, rate limit and RLM cost, thread ownership, tool permissions, injection documents
  from the dataset, canary leakage, fabricated citations and quotes, exfiltration filter,
  follow-ups with access re-check, LLM and vector-DB outages, AST checker and RLM limits.
- **Retrieval against the eval questions:** expected document in the top 8 for 11 of 12 retrieval
  questions; no forbidden document returned for any role.
- **RLM, "recurring causes across last year's payment outages"** (analyst, 17 candidates):
  candidate set exact; all quotes verified verbatim; 13 of 13 outages found plus 1 extra;
  9 of 13 cause labels match the answer key; about 18k tokens and 85 s on the free tier.
- **Catalog counts** for payments incidents in the last 12 months match the answer key for
  analyst and admin.

## Known limitations
- Some cause labels are judgement calls on ambiguous wording (e.g. a partner's internal capacity
  problem labelled resource exhaustion instead of third-party dependency).
- A verified quote proves the text exists in the source, not that it supports the claim.
- Recursion (`rlm_query`) is verified in offline tests; the evaluated question never needed it.
- The injection scanner is a heuristic: it flags, it does not block; all document text is treated
  as data regardless.
- Free-tier rate limits make a full RLM run take 1.5–3 minutes, mostly waiting.

## Project layout
```
ai_mock_data/
  app/
    api/         FastAPI app, auth, rate limiter
    agents/      supervisor, retrieval, research (RLM entry), response, validator, prompts
    graph/       state, builder, runner, memory, validation checks
    rlm/         RLM subgraph, AST checker, sandbox, helpers runtime, cache, prompts
    tools/       tool gateway and argument schemas
    retrieval/   chunking, Pinecone store, hybrid search, filters, SQLite catalog
    security/    roles and users, access levels, input guard, audit log
    core/        config, LLM client, events, budget, logging, request context
  ui/            Streamlit app
  scripts/       ingest, ask (CLI), rlm_debug
  config/        canaries.json
  docs/          architecture and retrieval design
  tests/         offline, live and eval tests
  data/          fictional documents (indexed: data/docs only)
```
