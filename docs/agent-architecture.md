# Agent Architecture

This document describes how NL2SQL agents coordinate during a single task run.

## Primary Control Loop

The orchestrator owns end-to-end flow and drives all agent calls:
- Entry and setup: `src/nl2sql/orchestrator.py:53`
- Grounding first: `src/nl2sql/orchestrator.py:112`
- Standard planning and generation: `src/nl2sql/orchestrator.py:322`, `src/nl2sql/orchestrator.py:347`
- Verification and ranking loop: `src/nl2sql/orchestrator.py:352`
- Final solution assembly: `src/nl2sql/orchestrator.py:465`

## Agent Roles

- Grounding agent: builds `Evidence` (relevant tables, columns, sampled values) from question and schema.
  - Call site: `src/nl2sql/orchestrator.py:112`
- Spec agent (or specialized agents): builds structured `Spec`.
  - Standard spec path: `src/nl2sql/orchestrator.py:302`
  - Specialized routing: `src/nl2sql/orchestrator.py:281`
- Planner agent: turns `Spec` + `Evidence` into execution plan hints.
  - Call site: `src/nl2sql/orchestrator.py:322`
- Generator agent: emits candidate SQL from `Spec` + `Plan` + `Evidence`.
  - Call site: `src/nl2sql/orchestrator.py:347`
- Verifier agent: scores semantic alignment between task/spec and SQL execution behavior.
  - Call site: `src/nl2sql/orchestrator.py:379`
- Repair agent: attempts SQL repair when top candidate fails execution.
  - Call site: `src/nl2sql/orchestrator.py:421`

## Specialized Routing

Before standard spec generation, the query classifier can route to specialized agents:
- Classifier: `src/nl2sql/orchestrator.py:269`, `src/nl2sql/query_classifier.py:96`
- Anti-join route: `src/nl2sql/orchestrator.py:283`
- Set-ops route: `src/nl2sql/orchestrator.py:288`
- Fallback to standard spec if specialized path fails: `src/nl2sql/orchestrator.py:299`

## CTE Planner Path

A high-priority branch attempts CTE-oriented generation early:
- CTE path start: `src/nl2sql/orchestrator.py:115`
- CTE planner invocation: `src/nl2sql/orchestrator.py:123`
- Planner internals (direct then multi-stage CTE): `src/nl2sql/cte_planner.py:2532`, `src/nl2sql/cte_planner.py:2774`
- On CTE success, orchestrator verifies/lints/executes and can still rescue/fallback: `src/nl2sql/orchestrator.py:165`

## Loopbacks and Rescue Paths

- Grounding retry with excluded tables after grounding errors:
  - `src/nl2sql/orchestrator.py:304`
- SQLite preflight and rescue SQL path:
  - `src/nl2sql/orchestrator.py:213`, `src/nl2sql/orchestrator.py:243`
- Candidate repair when best candidate fails execution:
  - `src/nl2sql/orchestrator.py:418`
- Budget/no-candidate fallbacks:
  - `src/nl2sql/orchestrator.py:336`, `src/nl2sql/orchestrator.py:437`

## Data Passed Between Agents

Pipeline data contracts are:
1. `Task` + schema context -> grounding -> `Evidence`
2. `Task` + `Evidence` (+ optional specialized route) -> `Spec`
3. `Spec` + `Evidence` -> planner -> `Plan`
4. `Spec` + `Plan` + `Evidence` -> generator -> `List[Candidate]`
5. `Candidate` + execution/lint/verifier outputs -> selection -> `Solution`

## Sequence Diagram

```mermaid
flowchart TD
  A[Task + Schema] --> B[Grounding Agent]
  B --> C[Evidence]
  C --> D{CTE Planner Path?}
  D -->|yes| E[CTE Planner]
  E --> F{CTE SQL valid?}
  F -->|yes| G[Lint + Execute + Verify]
  F -->|no| H[Standard Spec Path]
  D -->|no| H
  H --> I{Classifier route?}
  I -->|set-ops/anti-join| J[Specialized Agent]
  I -->|standard| K[Spec Agent]
  J --> L[Spec]
  K --> L
  L --> M[Planner Agent]
  M --> N[Generator Agent]
  N --> O[Candidates]
  O --> P[Lint + Execute + Verifier]
  P --> Q{Best candidate exec_ok?}
  Q -->|no| R[Repair Agent]
  R --> S[Re-verify]
  Q -->|yes| T[Select + Return Solution]
  S --> T
```

