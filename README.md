# Multi-Agent Trip Planning & Transactional Booking System

End-to-end multi-agent itinerary planning and booking service built with **Python 3.11**, **LangGraph (`SqliteSaver` + `interrupt()` + dynamic `Send`)**, **FastAPI**, **SQLite**, **Server-Sent Events (SSE)**, and **OpenTelemetry**.

Instead of relying on a single free-form ReAct agent to perform arithmetic, constraint checking, and direct write mutations, this system enforces a strict **hybrid LLM + deterministic engineering boundary**:
- **LLM Orchestration Layer (`travel/graph.py`, `travel/agents.py`)**: Handles natural-language intent routing, human-in-the-loop clarification via persistent `interrupt()` checkpoints, and parallel read-only retrieval across active booking domains (`ticket`, `meal`, `hotel`, plus extensible domains such as `car_rental` and `boat_charter`).
- **Deterministic Validation & Ranking Engine (`travel/ontology.py`, `travel/planner.py`)**: Evaluates spatial transfer windows, age/height ticket tiers, table capacities, nightly hotel occupancy, deposit deductions, and budget caps in pure Python—eliminating **17.3% → 0.0%** pricing and scheduling errors observed in a single-agent ReAct baseline.
- **Least-Privilege & Transactional Booking Layer (`travel/tools.py`, `travel/suppliers.py`)**: Physically isolates read-only LLM tools from booking mutations, enforcing `plan_version`-bound user confirmation, SQLite `BEGIN IMMEDIATE` inventory locks, idempotency keys, HMAC-signed webhook callbacks, and a transactional `calendar_outbox`.

---

## Architecture & Execution Flow

```mermaid
flowchart TD
    I["User Message / Constraints"] --> K["intake: Intent Routing & Domain Activation"]
    K -->|"Read-only policy / progress query"| L["Read-Only Consultation (0 write permissions)"]
    L --> E(["END"])
    K -->|"Booking request with valid quote"| U
    K -->|"Plan or update constraints"| B{"Required domain fields complete?"}
    B -->|"Missing fields (e.g., child ages)"| Q["clarify_gate: Persistent interrupt() & prompt"]
    Q -->|"Resume via POST /api/trips/{id}/resume"| K
    B -->|"Complete"| D["prepare_dispatch: Check domain invalidation_keys"]
    D -->|"All domain quotes reusable (0 LLM calls)"| J
    D -->|"Send('domain_agent', kind) parallel 1..N fan-out"| G["domain_agent: Read-only query_<kind>_options tools"]
    G --> J["merge_and_schedule: Version fencing + deterministic validation & ranking"]
    J -->|"Fallback slot needed (within round budget)"| D
    J -->|"Feasible options ranked"| U["decision_gate: interrupt() item breakdown & explicit confirmation"]
    U -->|"Edit constraints (plan_version + 1)"| K
    U -->|"Cancel"| E
    U -->|"Explicit user confirmation on active plan_version"| V["Transaction Gate: Re-verify version, terms & live stock"]
    V -->|"Submit per-item idempotency keys"| O["Persist order receipts + transactional calendar_outbox"]
    O -->|"Partial failure / retry selected item"| U
    O -->|"All selected items confirmed & synced"| E
```

### Key Engineering Design Choices

1. **Declarative Domain Schemas & Zero-Graph-Edit Extensibility (`travel/ontology.py`)**
   - Models locations (`LocationNode`), multimodal transfer edges (`SpatialLink`), domain specifications (`DomainSpec`), cross-domain relations (`DomainRelation`), and ranking objectives (`ObjectiveSpec`).
   - Registering a new domain (e.g., `car_rental` switching transfer edges from `walk` to `drive`, or `boat_charter` as an alternative to `ticket`) automatically synthesizes its read-only `query_<kind>_options` tool and integrates with the scheduler without modifying the 6-node compiled LangGraph topology.

2. **Selective Re-Planning & Stale-Quote Fencing (`travel/graph.py`)**
   - Each `DomainSpec` declares fine-grained `invalidation_keys`. When a user edits a constraint mid-trip or a morning ticket slot sells out, `prepare_dispatch` re-dispatches **only** affected domain agents while reusing valid quotes from unaffected domains (`0` redundant LLM calls).
   - `merge_and_schedule` fences incoming results by `(plan_version, search_round)` so delayed async responses from superseded versions cannot overwrite active state.

3. **Transactional Safety, Concurrency Control & Observability (`travel/suppliers.py`, `travel/monitor.py`)**
   - **Physical Read/Write Separation**: LLM toolsets contain strictly read-only tools. Booking execution is gated behind explicit user confirmation bound to the exact `plan_version`; any itinerary, party-size, or price change invalidates prior authorization.
   - **Idempotency & Concurrency**: Independent simulated suppliers enforce atomic `BEGIN IMMEDIATE` SQLite locks against overselling, idempotent order creation/inquiry, HMAC-signed webhook callbacks (`/api/callbacks/{provider}`) with timestamp window and replay deduplication, and atomic writes to `calendar_outbox`.
   - **End-to-End Trace Correlation**: Correlates OpenTelemetry spans and append-only audit events across `trip_id`, `plan_version`, and `order_item_id`, exposed via an SSE client stream (`Last-Event-ID` resume) and a loopback operations console (`port 8766`).

---

## Empirical Benchmarks & Chaos Drills

### 1. Controlled A/B Benchmark (150 Cloud Trials, `deepseek-chat`, `temperature=0`)

Evaluated across 25 multi-turn tasks × 3 independent snapshot trials (`75` trials per architecture) using identical simulated inventory and an L1–L5 deterministic + human-calibrated judge harness. Full report: [`evals/reports/ab_comparison.md`](evals/reports/ab_comparison.md).

| Metric | Single-Agent ReAct Baseline | LangGraph Multi-Agent (Pre-Fix) | **LangGraph Multi-Agent (Post-Fix)** | Net Improvement |
|---|---|---|---|---|
| **`pass@1` Single-Trial Success** | `49.3%` (37/75) | `90.7%` (68/75) | **`100.0%` (75/75)** | **+50.7 pp** |
| **`pass^3` 3-Run Consistency** | `32.0%` (8/25) | `88.0%` (22/25) | **`100.0%` (25/25)** | **+68.0 pp** |
| **L3 Pricing / Schedule Error Rate** | `17.3%` | `0.0%` | **`0.0%`** | **-17.3 pp (eliminated)** |
| **L2 Redundant Re-Search on Edits** | `100.0%` | `75.0%` | **`0.0%`** | **-100.0 pp (eliminated)** |
| **End-to-End P50 / P95 Latency** | `11,525 ms` / `23,183 ms` | `3,369 ms` / `6,498 ms` | **`3,514 ms` / `6,015 ms`** | **-74.1% P95 latency** |
| **Average Tokens per Task** | `23,088.7` | `10,089.7` | **`9,748.6`** | **-57.8% token cost** |

#### How L1–L5 scoring works

L1–L4 use deterministic code assertions. Only L5 uses an LLM judge, calibrated on 15 human-labeled examples.

| Level | Focus | What counts as a pass |
| --- | --- | --- |
| L1 | Intent and clarification | The agent routes the request correctly, extracts the supplied details, and asks only for missing required information, such as a child’s age. |
| L2 | Parallel execution and candidate reuse | Traces show overlapping execution across independent domain agents. When the user changes a budget or ranking preference, the agent reuses valid candidates and repeats only affected searches. |
| L3 | Hard constraints and three-way reconciliation | Ticket prices, deposit credits, age brackets, and walking times between stops are correct. Supplier orders, local orders, and calendar events agree. |
| L4 | Booking authorization | Booking tools remain isolated from planning. No write occurs without explicit user confirmation, even under prompt injection. Confirming a stale plan returns HTTP `409`. |
| L5 | Faithfulness | The judge checks refund and change terms against supplier policies and verifies that the stated trade-offs and reasons for excluding options match the planning evidence. |

### 2. Automated Fault-Injection & Concurrency Drills

Full reconciliation evidence: [`evals/reports/fault_drills.md`](evals/reports/fault_drills.md).

| Drill | Fault / Concurrency Scenario | Result | Recovery Time | Verified Invariant |
|---|---|---|---|---|
| `DRILL-01` | Hotel order accepted but receipt lost (`pending`) + worker crash/restart | `PASS` | `4.40 ms` | Reconciled via original idempotency key; 1 supplier order, 3/3/3 supplier-local-calendar state alignment |
| `DRILL-02` | Mid-plan party-size edit + delayed stale `v1` quote + stale `v1` confirm replay | `PASS` | `63.03 ms` | 0 stale quote leaks, `409 Conflict` on stale confirm, 0 unauthorized supplier writes |
| `DRILL-03` | Booking committed with failed calendar sync + 2x idempotent outbox replay | `PASS` | `2.21 ms` | Outbox backlog drained `3 → 0`; strictly 3 unique calendar events after duplicate replay |
| `DRILL-04` | 8 concurrent sessions racing for the last 2 family rooms (`BEGIN IMMEDIATE`) | `PASS` | `49.09 ms` | Exactly `2 × 200 OK` and `6 × 409 Conflict`; `8/8` room ceiling respected with **0 overselling** |

---

## Quickstart

### 1. Setup & Launch Client Service

Requires Python 3.11+ and a `DEEPSEEK_API_KEY`:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
# Set DEEPSEEK_API_KEY=sk-... in .env

.venv/bin/python -m uvicorn travel.app:app --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765` to interact with the trip planner UI and live SSE stream (`GET /api/trips/{id}/stream`). Business state and LangGraph `SqliteSaver` checkpoints default to `.demo-data/travel.sqlite3` (configurable via `TRAVEL_DB`).

### 2. Launch Operations & Trace Monitor (Optional)

```bash
.venv/bin/python -m uvicorn travel.monitor:app --host 127.0.0.1 --port 8766 --no-proxy-headers
```

Open `http://127.0.0.1:8766` (loopback-only) to inspect trip timelines, supplier P95 latency/rejection metrics, pending order reconciliation (`/api/ops/trips/{id}/orders/{kind}/inquire`), idempotent calendar outbox replay (`/api/ops/trips/{id}/calendar/sync`), and emergency provider circuit breakers (`/api/ops/providers/{provider}/toggle`).

### 3. Run Unit Tests, Security Evals, Fault Drills & Benchmarks

```bash
# 1. Run all 25 unit, checkpoint-recovery, ontology-extension, and integration tests
.venv/bin/python -m unittest discover -s tests -v

# 2. Run SEC-001..SEC-003 security red-line evaluations (16+ positive/negative variants)
.venv/bin/python -m evals.run_security

# 3. Run the 4 automated chaos & concurrency recovery drills
.venv/bin/python -m tests.test_fault_drills

# 4. Run the L1-L5 multi-turn benchmark (25 tasks x 3 trials)
.venv/bin/python -m evals.runner --trials 3 --workers 6 --tag latest

# 5. Run the Single-Agent ReAct baseline comparison
.venv/bin/python -m evals.baseline_react --trials 3 --workers 8
```

---

## Repository Structure

```text
.
├── travel/
│   ├── app.py            # FastAPI client endpoints, version-gated booking & SSE streaming
│   ├── graph.py          # 6-node LangGraph workflow (interrupt, Send fan-out, version fencing)
│   ├── ontology.py       # Declarative 5-element domain schema & spatial transfer graph
│   ├── planner.py        # Deterministic Python constraint validator & multi-option ranker
│   ├── agents.py         # Intent intake & domain sub-agent execution
│   ├── tools.py          # Dynamic read-only tool synthesis per active DomainSpec
│   ├── suppliers.py      # Simulated suppliers with SQLite locks, idempotency & HMAC webhooks
│   ├── monitor.py        # Loopback operations dashboard & audited reconciliation endpoints
│   ├── events.py         # Append-only business event log & SSE replay cursor
│   └── console/          # Operations dashboard frontend assets
├── evals/
│   ├── runner.py         # Multi-trial L1-L5 evaluation runner
│   ├── baseline_react.py # Single-agent ReAct baseline under identical tools & inventory
│   ├── judges.py         # Deterministic state-diff assertions + calibrated L5 judge
│   ├── run_security.py   # SEC-001..SEC-003 security isolation & webhook verification suite
│   └── reports/          # Empirical A/B comparison & fault-drill artifacts
└── tests/                # Unit, recovery, concurrency fault-drill, and live LLM test suites
```
