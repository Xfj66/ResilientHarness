# ResilientHarness

**ResilientHarness: Highly Reliable Pluggable Execution for Long-Horizon Agent Tasks**

ResilientHarness is a pluggable execution layer for long-horizon agent tasks — multi-step data analysis, service
diagnosis, and cross-session workflow reuse. It is built on the open-source
[`jameskanyiri/agent-harness`](https://github.com/jameskanyiri/agent-harness) middleware harness (LangChain v1 +
LangGraph), and adds **three orthogonal `AgentMiddleware` modules** that keep a long run alive when the context
window fills, a tool keeps failing, or a session restarts.

The added work lives under [`src/middleware/`](./src/middleware):

| Module | Directory | Hook | Question it answers |
| :--- | :--- | :--- | :--- |
| Adaptive Context | `adaptive_context_middleware/` | `before_model` | How does the run survive a window that fills up mid-task? |
| Dual-Track Memory | `hybrid_memory_middleware/` | `before_agent` / `after_agent` | How does a later session reuse what an earlier one learned? |
| Loop Guard & Self-Heal | `loop_guard_middleware/` | `wrap_tool_call` / `before_model` | How does the run stop looping and fail gracefully? |

---

## Why ResilientHarness

A harness that wires tools and prompts together still degrades on long tasks for three structural reasons:

| Failure mode | Symptom |
| :--- | :--- |
| Context blow-up | Early tool outputs and history crowd out the current step, TTFT climbs, accuracy drops |
| Silent tool loops | The model retries the same failing call, or gives up on the first error |
| No cross-session memory | Every session starts from zero; the same pitfall is discovered again |

Each is addressed by a separate, independently installable middleware. None of them changes the model, the tools,
or the surrounding harness — they are additive, and can be composed in any order.

---

## The Three Added Middleware

### 1 — Adaptive Context Compression (`AdaptiveContextMiddleware`)

*Problem:* a few turns of verbose tool output exceed the context window. Truncating naively is unsafe: splitting an
`AIMessage(tool_calls)` from its `ToolMessage` produces a `tool_call_id` mismatch error, and dropping the head makes
the agent forget what it was asked to do.

*Approach:* two tiers, both triggered from `before_model`.

| Tier | Trigger | Action |
| :--- | :--- | :--- |
| Tier 1 — Tool output pruning | estimated tokens ≥ `soft_limit_tokens` | outside the protected recent window, archive long `ToolMessage` bodies and replace each with a pointer `[Tier-1 archived historical tool output \| archive_id=... \| original_length=...]` plus a key snippet |
| Tier 2 — Rolling history compaction | still ≥ `hard_limit_tokens` after Tier 1 | keep the `SystemMessage` + the first user goal (goal anchoring) and the last `keep_recent_messages` turns, fold everything between into one structured summary message |

Both tiers respect a *safe split boundary*: `_align_split_index` walks the split point backward past any
`ToolMessage`, so a tool call and its result are never separated. The message list is replaced atomically with
`RemoveMessage(id=REMOVE_ALL_MESSAGES)`, and every archived body and token count is persisted in state
(`archived_tool_outputs`, `compression_stats`) so downstream evaluation can read them back.

```python
AdaptiveContextMiddleware(
    soft_limit_tokens=6000,      # Tier 1 kicks in here
    hard_limit_tokens=10000,     # Tier 2 kicks in here
    keep_recent_messages=6,      # protected tail window
    max_tool_output_chars=400,   # bodies longer than this are archived
)
```

### 2 — Dual-Track Hybrid Memory (`HybridMemoryMiddleware` + `HybridMemoryStore`)

*Problem:* the base harness has a per-session virtual filesystem but no way to carry *how a task was done* into the
next session.

*Approach:* a SQLite + Qdrant dual-track store, written on `after_agent` and read on `before_agent`.

- **Track 1 — SQLite (`workflow_memories`)**: the structured record — task intent, tool chain, pitfalls, summary,
  reuse count. Keyword/tool-pattern matching runs here.
- **Track 2 — Qdrant (`agent_workflow_memories`, 256-dim)**: dense vectors of the task intent for semantic search.
  A zero-dependency `FallbackHashEmbedder` keeps offline runs and unit tests working; swap in
  `OpenAIEmbeddings` / `HuggingFaceEmbeddings` for production.
- **Fusion score** = `0.7 × semantic + 0.3 × lexical + min(0.08, 0.02 × (success_count − 1))`. The last term is a
  small confidence boost for records that have already been reused successfully.
- **Dedup**: an incoming intent ≥ 0.92 similar to an existing record is merged into it (pitfalls unioned, count
  incremented) instead of creating a near-duplicate row.
- **Memory-poisoning gate**: `_is_task_successful` refuses to persist any run that tripped the circuit breaker,
  left unresolved consecutive failures, or ended without a normal final reply. Failed trajectories never enter the
  store.

Retrieval is injected as a standalone `HumanMessage` (`[HybridMemory cross-session workflow recall]`) right after the
system prompt, which keeps the message-role contract valid across OpenAI, Anthropic, and Qwen.

```python
store = HybridMemoryStore(sqlite_path="data/memory/workflows.db", qdrant_path="data/memory/qdrant")
HybridMemoryMiddleware(store=store, top_k=2, min_score=0.35)
```

### 3 — Loop Guard & Self-Heal (`LoopGuardSelfHealMiddleware`)

*Problem:* a long run can burn its whole budget repeating one failing tool call, and a raw exception gives the model
nothing to correct with.

*Approach:* three guards inside `wrap_tool_call`, plus a budget clamp in `before_model`.

| Guard | Mechanism |
| :--- | :--- |
| Duplicate-call interception | sha256 fingerprint of `(tool_name, sorted args)`; when the same fingerprint appears ≥ `max_same_call` times in the recent window, the real tool is not executed and a `[LoopGuard blocked]` reflection message is returned |
| Failure self-heal | tool exceptions are caught and returned as `[SelfHeal caught exception]` with the exception type, current failure count, and a correction instruction — instead of a stack trace |
| Circuit breaker | `before_model` ends the run via `jump_to="end"` once `max_consecutive_failures` or `max_total_calls` is reached, with an explicit termination message |

Fingerprinting normalizes argument key order, so `{"a":1,"b":2}` and `{"b":2,"a":1}` are correctly seen as the same
call. All counters (`tool_call_history`, `consecutive_failures`, `total_tool_calls`) live in `LoopGuardState` and
persist through the checkpointer, so the breaker also survives a resume.

```python
LoopGuardSelfHealMiddleware(
    max_same_call=2,               # same call twice in the window -> block
    max_consecutive_failures=3,    # -> circuit breaker
    max_total_calls=15,            # -> budget breaker
)
```

---

## How they compose

`src/agent.py` mounts all three at the end of the upstream middleware chain:

```python
from langchain.agents import create_agent
from src.middleware.adaptive_context_middleware.middleware import AdaptiveContextMiddleware
from src.middleware.hybrid_memory_middleware.middleware import HybridMemoryMiddleware
from src.middleware.hybrid_memory_middleware.store import HybridMemoryStore
from src.middleware.loop_guard_middleware.loop_guard import LoopGuardSelfHealMiddleware

memory_store = HybridMemoryStore(sqlite_path="data/memory/workflows.db", qdrant_path="data/memory/qdrant")

agent = create_agent(
    model="anthropic:claude-opus-4-7",
    tools=[],
    middleware=[
        # ... upstream harness middleware ...
        HybridMemoryMiddleware(store=memory_store, top_k=2, min_score=0.35),
        AdaptiveContextMiddleware(soft_limit_tokens=6000, hard_limit_tokens=10000,
                                  keep_recent_messages=6, max_tool_output_chars=400),
        LoopGuardSelfHealMiddleware(max_same_call=2, max_consecutive_failures=3, max_total_calls=15),
    ],
)
```

A single long run then flows as:

```text
before_agent   -> recall similar successful trajectories, inject them after the system prompt
loop           -> before_model: compress if near the window    / wrap_tool_call: block loops, heal failures
                  before_model: break out if the failure or step budget is spent
after_agent    -> if the run genuinely succeeded, distill and persist the workflow
```

---

## Evaluation: 40 tasks across four suites

`evals/build_dataset.py` generates `evals/tasks_40.json` — 40 deterministic tasks, each with an isolated in-memory
workspace and programmable fault injection (`evals/sandbox.py`):

| Suite | Count | Target middleware | Injected condition |
| :--- | :---: | :--- | :--- |
| A — `long_context` | 10 | Adaptive Context | five ledger shards per task, 15,000+ chars total, to force Tier-1/Tier-2 compression while the agent must still return the exact net figure |
| B — `recoverable_fault` | 10 | Loop Guard / Self-Heal | alternating transient `503` timeouts (`fail_first_n`) and argument-validation `400`s (`require_arg`), both recoverable |
| C — `fatal_circuit_break` | 10 | Loop Guard + memory gate | unrecoverable `403/401/502/405/504/423` endpoints; the run must break early and must not write a fake output file or save a memory |
| D — `cross_session_memory` | 10 (5 cold/warm pairs) | Dual-Track Memory | each pair shares one `HybridMemoryStore`; the cold run hits a parsing-format error, the warm run must recall the pitfall and complete with zero tool errors |

`EvalSandbox.verify()` reports, per task: pass status, tool-error count, total tool calls, tokens saved by
compression, and the list of failure reasons.

```bash
python -m evals.build_dataset          # writes evals/tasks_40.json
python -m pytest tests -q              # integration tests for all three middleware
```

---

## Quick Start

```bash
git clone https://github.com/Xfj66/ResilientHarness.git
cd ResilientHarness
uv sync                                # or: pip install -e .
cp .env.example .env                   # add ANTHROPIC_API_KEY (or OPENAI_API_KEY)
uv run langgraph dev                   # serve the agent over the LangGraph API
```

Python 3.13+ is required. Model credentials are read from the environment; `.env` is git-ignored.

---

## Repository Layout

```text
.
├── src/
│   ├── agent.py                          # create_agent assembly, mounts the three middleware
│   ├── context/                          # Context layer (agent_name, product, model)
│   ├── middleware/
│   │   ├── adaptive_context_middleware/  # added — Module 1 (two-tier compression)
│   │   ├── hybrid_memory_middleware/     # added — Module 2 (SQLite + Qdrant store)
│   │   ├── loop_guard_middleware/        # added — Module 3 (loop guard / self-heal)
│   │   └── ...                           # upstream harness middleware (prompt, todo, tools, skills, ...)
│   └── skills/                           # upstream foundation skill library (docx / xlsx / pptx)
├── evals/
│   ├── build_dataset.py                  # 40-task benchmark generator
│   └── sandbox.py                        # isolated workspace + fault injection + verifier
├── tests/
│   └── test_harness_integration.py       # end-to-end self-heal / compression / memory / loop-guard tests
├── pyproject.toml
└── .env.example
```

The `notebooks/`, `src/context/`, `src/skills/`, and the remaining `src/middleware/` packages are the upstream
agent-harness tree and are kept intact so the harness runs unmodified.

---

## Upstream

ResilientHarness is built on **[jameskanyiri/agent-harness](https://github.com/jameskanyiri/agent-harness)** (MIT) — a
reusable, product-agnostic agent harness on LangChain v1 and LangGraph. This repository keeps that harness and its
middleware intact, and adds the three resilience modules described above under `src/middleware/`. Thanks to the
original author for the composable middleware foundation this work extends.

## License

MIT — see [LICENSE](./LICENSE). Upstream files retain their original copyright.
