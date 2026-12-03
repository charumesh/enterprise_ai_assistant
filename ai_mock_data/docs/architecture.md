# Architecture

## System

```mermaid
flowchart LR
    UI[Streamlit UI] -- "HTTPS + JWT<br/>SSE stream" --> API[FastAPI<br/>auth · rate limit · history]
    API --> RUN[runner<br/>thread ownership<br/>request context]
    RUN --> G
    RUN <--> CK[(SQLite<br/>checkpoints)]

    subgraph G[LangGraph]
        GI[guard_input] --> SUP{supervisor}
        SUP -- focused --> RET[retrieval agent]
        RET --> SUP
        SUP -- "broad (analyst/admin)" --> RES[research agent<br/>RLM subgraph]
        RES --> SUP
        SUP -- done --> RESP[response agent]
        RESP --> VAL{validator}
        VAL -- "1 retry" --> RESP
    end

    RET -- call --> GW[Tool gateway<br/>role · args · timeout<br/>access re-check · audit]
    RES -- "helpers" --> GW
    GW --> PC[(Pinecone<br/>dense + BM25)]
    GW --> CAT[(SQLite catalog)]
    GW --> AUD[(audit log)]

    SUP -. "LLM: route" .-> LLM[Groq]
    RESP -. "LLM: answer" .-> LLM
    RES -. "planner · sub-agents" .-> LLM
```

- The **tool gateway** is the only route from agents (and from RLM-generated code) to data.
- The **user** (id + role) travels in LangGraph's runtime context, set by the backend after login.
  It is never graph state, never a tool argument and never something the LLM can set.
- A focused question costs **2 LLM calls** (route + answer); canned replies (restricted, clarify,
  blocked, service down) cost at most 1.

## Request flow (focused question)

```mermaid
sequenceDiagram
    participant U as User
    participant A as API
    participant S as Supervisor
    participant R as Retrieval
    participant GW as Gateway
    participant P as Response
    participant V as Validator
    U->>A: POST /chat (JWT)
    A->>A: verify token, rate limit, thread owner
    A->>S: run graph (user in runtime context)
    S->>S: LLM call 1: intent + rewritten query
    S->>R: focused
    R->>GW: hybrid_search(query)
    GW-->>R: chunks the role may see (flagged if suspicious)
    R-->>S: AgentOutput(success, evidence ids)
    S->>P: enough evidence
    P->>P: LLM call 2: answer from evidence only
    P->>V: draft
    V->>V: citations, quotes, output filter
    V-->>A: validated answer
    A-->>U: activity events, then answer chunks, then final
```

## Research agent (RLM)

```mermaid
flowchart LR
    PL[plan<br/>LLM writes Python] --> CH{check<br/>AST allowlist}
    CH -- ok --> RN[run<br/>restricted exec]
    CH -- "rejected (1 repair/round)" --> PL
    RN --> RV{review}
    RV -- "continue: new code<br/>for unresolved docs" --> CH
    RV -- "done / limit / 3 rounds" --> AG[aggregate<br/>labels + counts in code]
```

| Who | Sees | Never sees |
|---|---|---|
| Planner / reviewer LLM | the question, catalog counts, per-round counts and doc ids | document text |
| Python namespace | candidates, chunk text, findings (kept between rounds) | user id, role |
| Sub-agent LLM | chunks of up to 4 documents, the question, one instruction | other documents |

Generated code is parsed, checked against an allowlist (no imports, dunders, `while`,
`def`/`class`/`lambda`, `eval`/`exec`/`open`/`getattr`, identity keywords), rewritten
(helper calls awaited, loops capped, variables kept between rounds) and run with no builtins
beyond a short safe list. `rlm_query(sub_question, doc_ids)` starts a child RLM at depth + 1
(max 2) with the same or fewer documents and one shared budget.
