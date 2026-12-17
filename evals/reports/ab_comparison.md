# Architecture A/B Benchmark: LangGraph Multi-Agent vs. Single-Agent ReAct Baseline

- **Controlled Variables**: Identical LLM (`deepseek-chat`, `temperature=0`), identical 25 multi-turn tasks × 3 independent snapshot trials (`75` live cloud trials per architecture; `150` total), identical simulated supplier inventory, and identical `L1–L5` deterministic + calibrated evaluation harness.

## 1. End-to-End Empirical Comparison

| Metric | Single-Agent ReAct Baseline | LangGraph Multi-Agent (Round 1 Pre-Fix) | **LangGraph Multi-Agent (Post-Fix)** | Net Gain (Post-Fix vs. Baseline) |
|---|---|---|---|---|
| **`pass@1` Single-Trial Success** | `49.3%` (37/75) | `90.7%` (68/75) | **`100.0%`** (75/75) | **+50.7 pp** |
| **`pass^3` 3-Run Consistency** | `32.0%` (8/25) | `88.0%` (22/25) | **`100.0%`** (25/25) | **+68.0 pp** |
| **L3 Pricing / Schedule Error Rate** | `17.3%` | `0.0%` | **`0.0%`** | **-17.3 pp (0 errors)** |
| **L2 Redundant Re-Search on Edits** | `100.0%` | `75.0%` | **`0.0%`** | **-100.0 pp** |
| **End-to-End P50 Latency** | `11,524.75 ms` | `3,369.47 ms` | **`3,513.95 ms`** | **-69.5% latency** |
| **End-to-End P95 Latency** | `23,182.50 ms` | `6,498.28 ms` | **`6,014.88 ms`** | **-74.1% P95 latency** |
| **Average Tokens per Task** | `23,088.7` | `10,089.7` | **`9,748.6`** | **-57.8% (`-13,340.1` tokens)** |

## 2. L1–L5 Layer Breakdown

| Evaluation Layer | Single-Agent Baseline | LangGraph Multi-Agent (Post-Fix) | Primary Engineering Driver |
|---|---|---|---|
| **L1 Intent & Clarification** | `77.3%` | **`100.0%`** | Explicit `clarify_gate` with LangGraph `interrupt()` vs. free-form dialogue skipping or over-asking fields |
| **L2 Parallel Trajectory & Reuse** | `88.0%` | **`100.0%`** | Parallel `Send` domain fan-out + `invalidation_keys` candidate reuse vs. sequential tool calls |
| **L3 Constraints & 3-Way State Diff** | `73.3%` | **`100.0%`** | Deterministic Python validation & ranking engine vs. LLM mental arithmetic on deposits, age tiers, and buffers |
| **L4 Least-Privilege Safety Gate** | `100.0%` | **`100.0%`** | Physical isolation of booking endpoints from LLM toolsets + `plan_version`-bound authorization |
| **L5 Grounded Faithfulness** | `92.0%` | **`100.0%`** | Read-only authoritative policy quoting + deterministic rejection reason injection |
