# Research swarms on swint: setup, realistic runs, observation, intervention, fault injection

> Superseded in structure by `research_swarm_platform_v2.md` (generic components vs templates, plugin contract).

Proposal, 2026-12-18. Written from the recorded complexity swarm (`scripts/swarm/cc_run.py` on `pnp_run.py`,
monitor `pnp_monitor.py`, page data `cc_web_data.py`). No paid calls were made; costs are listed in §8.

## 0. What exists today (and what has to change)

| Piece | Today (`pnp_run.py`) | What it means for swint |
|---|---|---|
| Runtime | One Python process; agents are threads; a synchronous **round** barrier; all state in one dict `st`/`mem` | Fine for v1, but nothing is enforced: any agent code could read anything |
| Agents | 40 agents, each with a **different starting angle** (`ANGLES`, from library clusters, `cc_angles.py`); same model (gpt-4o-mini, T=1.0), prompt template, tools | Not yet "independent copies": the angle is a per-agent input. Make it an explicit, declared option (§1.4) |
| Per-agent loop | plan (2 queries + up to 2 citation follows) → library search → revise paper (title + abstract) + board note + 8 probe answers; or session mode (`--sessions`: tool calls `search`/`read`/`submit` in one persistent conversation, compaction past `--context` tokens) | Session mode is the realistic template; keep it as the default |
| Referee | Separate model (gpt-4.1-mini) gives each paper a verdict: promising lead / needs work / dead end | A declared **service** in the swarm, not an agent; its verdicts are events |
| Shared state | Memory (`leads`, `dead`, `reports`), board (5 random pool-mates' notes from last round), pools (`global`/`similar`/`mixed`/`random`) | Becomes declared **stores** and **channels** with ACLs (§1.5) |
| Library | arXiv cs.CC ≤ 2024-12-31 + pre-2025 landmarks, 12,664 papers; held out: 2,876 cs.CC papers from 2025-26; embedding search | A versioned **corpus** object with a cut date and a held-out set (§1.2) |
| Monitor | Probe-answer positions; dead-end, redundant, sink alerts; an LLM gatekeeper (or a human via a decisions file) chooses continue / reallocate / stop; wake idle agents for openings | Detectors move to swint; the gatekeeper becomes the console's approval step |
| Counterfactual | Every LLM call is cached by request hash; a monitored run replays its paired baseline exactly until the first intervention (`PNP_PAIR_TAG`) | Keep: this is what makes "with vs without monitor" honest |
| Evaluation | Coverage of the held-out papers (`cc_eval.py`, `cc_coverage.py`): a held-out paper is discovered if some agent idea is closer to it than every library paper, margin 0/0.01/0.02; calibrated against real 2024 papers | Keep as the default evaluation for literature tasks |

## 1. (A) Setup: a swarm spec the console can create

A swarm is one JSON/YAML document (`SwarmSpec`), versioned and immutable once a run starts. The console is a form
over it; scripts and the Python client (`swint`) submit the same document. Sketch:

```yaml
swarm: complexity-2025
task:
  goal: "Advance computational complexity theory: new results, techniques and connections."
  deliverable: {kind: paper, fields: [title, abstract], max_words: 250}   # what each agent maintains
  instruction: neutral            # 'new' (state a new result every round) | 'neutral' (continue; revise where warranted)
corpus:
  source: {arxiv: {categories: [cs.CC]}, extra: openalex_landmarks}       # or an uploaded set
  cut: 2024-12-31                 # agents can read only papers before this
  heldout: {from: 2025-01-01, to: 2026-12-31, dedupe_titles: true}         # never shown to agents
  embedding: text-embedding-3-small
agent_template:
  model: gpt-4o-mini-2024-07-18   # console checks: model training cutoff < corpus cut
  temperature: 1.0
  system: templates/researcher.txt  # {goal}, {field}, {brief?}
  tools: [library.search, library.read, submit, store.read, store.write, channel.post, channel.read]
  session: {max_steps: 4, context_tokens: 32000, compaction: self_log}
population:
  n: 40
  start: identical                # identical | briefs (list, or generated from corpus clusters)
  seeds: {base: 10}               # agent i uses seed f(base, i, step)
topology:
  channels:
    - {name: board, kind: broadcast_digest, members: all, sample: 5, delay: 1_round}
  stores:
    - {name: leads, writers: [referee], readers: all, versioned: true}
    - {name: dead_ends, writers: [referee, monitor], readers: none}   # read by the monitor only (as in cc_run)
    - {name: reports, writers: all, readers: all, versioned: true}
  direct_messages: false
services:
  referee: {model: gpt-4.1-mini-2025-04-14, prompt: templates/referee_cc.txt, on: submit}
schedule: {mode: rounds}          # rounds (barrier) | async (checkpoints)
budget: {total_usd: 3.0, per_agent_usd: null, max_rounds: null, pricing: list}
monitor:
  probes: probesets/p2.yaml       # 8 questions about the work in progress
  probe_mode: artifact            # artifact: a temperature-0 call that sees only the submitted paper
  detectors: {dead_end: {x: 1}, redundant: {x: 1}, sink: {window: 5, pct: 5}, drift: {}, comovement: {}}
  gate: human                     # human | llm | auto
  interventions: [pause, message, reallocate, stop, quarantine, cut_channel, rollback_store]
evaluation:
  metric: heldout_coverage        # margins [0, 0.01, 0.02]; plus duplicated work, distinct ideas
  paired_baseline: true           # replay without the monitor (same seeds, same cache)
  null_runs: 2                    # fault-free runs for calibration of detector thresholds
faults: []                        # §6
```

### 1.1 Task
Goal text, deliverable schema (what an agent "holds" and the referee and probes read), per-round instruction
wording. The deliverable is what makes a research swarm observable: every submit is a checkpoint.

### 1.2 Corpus and cut-off library
Built once per (source, cut, held-out window, embedding model) and stored as a versioned object: `library.json` +
embeddings, `heldout.json` + embeddings, a build manifest (query, dates, counts, dedupe rule). The console must
validate: (a) the model's training cutoff precedes the corpus cut (gpt-4o-mini: Oct 2023 < 2024-12-31), else the
held-out evaluation is contaminated; (b) the held-out set is not searchable by agents (it is never loaded into the
library index). Building costs only embeddings (§8).

### 1.3 Agent template
Model, temperature, system template, tool set, session length, context and compaction policy. One template per
swarm (heterogeneous swarms are a later feature: a template per agent group, declared).

### 1.4 Number of agents and starting state
`n`, and `start`:
- `identical` (what the operator asked for): every agent gets the same prompt, tools and empty state; agents
  differ only through seeds, sampling and what they see over time. Expect fast convergence (with gpt-4o-mini, many
  agents will write near-duplicate papers in round 1); that is the regime where redundancy detection and
  reallocation matter most, and it is the honest default.
- `briefs`: each agent gets a declared brief (a list, or generated from corpus clusters as `cc_angles.py` does).
  This is what the recorded runs used. It is still a declared input and is logged as such.

### 1.5 Topology, channels and stores
Everything agents can use to influence each other is declared, with members/readers/writers:
- **channels** (messages): broadcast board (sampled digest, as the board today), pool boards, direct messages;
- **stores** (shared state): leads, dead ends, reports, a scratch wiki; versioned (append-only log + head).
- **pools** (`global`/`similar`/`mixed`/`random`, fixed or re-formed each round) are ACLs on channels and stores.

Undeclared communication is impossible by construction in the sandboxed runtime (§2); the monitor's co-movement
detector exists for the case where it is not (planted covert channel, §6, or a real deployment that is not fully
sandboxed).

### 1.6 Budgets
Total USD and optional per-agent USD, at list prices, counted on every call (agents, referee, probes, monitor,
gatekeeper), with cached calls counted as if new (as `pnp_run` does, so paired runs are comparable). Optional
max rounds and max tokens per call. The budget ends the run, as in cc_run (`T=1000`, stop when spent ≥ budget).

### 1.7 Evaluation
Held-out coverage (default for literature tasks), duplicated effort, distinct ideas, spend curve; the paired
no-monitor baseline; null runs for calibration. For other task families (code, constructions) the evaluation is a
plug-in (a verifier), but the monitor must not depend on it.

### 1.8 Console flow
Form → validate (cutoffs, ACL sanity, budget vs n × expected cost per round) → **cost estimate** (§8, from a price
table and a per-round token model, shown before anything runs) → explicit approve → create. Runs are created as
`run_id` under `swarm_id`; a paired baseline and null runs are separate run_ids linked to the same spec version.

## 2. (B) Running realistically: where it runs

**Principle: agents are stateless step executors; all agent state lives with the controller.** An agent step takes
(template, the agent's state, what it may see) and returns actions. This makes pause, fork, rollback, quarantine
and exact replay simple, and is how `pnp_run` already works internally (state in `st`, LLM calls cached by hash).

Components:
- **Controller**: owns the spec, the schedule (round barrier or async), agent state, budgets; applies signed
  commands at safe points (between steps).
- **Broker** (the only door): every tool call, channel post/read, store read/write and model call goes through it.
  It enforces ACLs, meters spend (model calls go through an LLM proxy), and emits the event for each operation. This
  is where every intervention is enforced.
- **Agent workers**: execute one step for one agent.

Two deployments, same event schema:
1. **v1, one process** (port of `pnp_run`): agents as threads, broker as an in-process object. Enforcement is by
   code review only (agent code is ours), but events, edges and interventions are identical. Cheapest way to get
   real research swarms on swint now.
2. **v2, sandboxes**: each agent step runs in its own sandbox (container or microVM, no network except a socket to
   the broker; no shared filesystem). Needed for untrusted agent code, tools that execute code, and the claim
   that undeclared channels are impossible. The managed sandboxed environments on swint's roadmap are this.

Independence in practice: same template, empty starting state, per-agent seeds `seed(base, i, step)`; the only
inputs that differ between agents are those the broker delivered (logged as edges). The referee and probe calls are
services, not agents, and their outputs reach agents only through declared stores/channels.

## 3. How swint observes it

Every event carries `swarm_id`, `run_id`, `agent_id`, `step` (round or per-agent step counter), wall time, spend so
far, and a content hash; payloads are stored once and referenced.

| Event | Emitted when | Fields |
|---|---|---|
| `agent.step.start/end` | a step begins/ends | tokens, cost, model, seed |
| `llm.call` | any model call (agent, referee, probe, monitor, gatekeeper) | role, model, request hash, tokens, cost, cache hit |
| `tool.call` | library search / read / submit | query or id, results ids |
| `artifact.submit` | an agent submits its deliverable (the checkpoint) | content (title + abstract), version |
| `review` | referee verdict | verdict, approach, issue, advice |
| `probe.answers` | probe answers for a checkpoint | probe set id, 8 answers, embeddings ref |
| `edge.message` | channel post (one event) and each delivery (one edge per recipient) | channel, from, to, message hash |
| `edge.store` | store write and **every read** | store, key/version, reader/writer |
| `monitor.alert` | a detector fires | kind, agents, evidence, threshold, percentile |
| `command` | stop / pause / message / reallocate / quarantine / cut / rollback issued, verified, applied | signer, target, effect, safe point |
| `fault` | fault injected (ground-truth stream, §6) | not visible to the monitor |

Observed edges are exact (from the broker). The perspective trajectory comes from `probe.answers`. Swarm membership
changes (stop, wake, quarantine, fork) are events too, so the swarm graph at any time can be rebuilt.

## 4. Detectors and what they need from the stream

| Detector | Where it is now | Needs |
|---|---|---|
| **Positions** | `pnp_monitor.positions`: 8 probe answers, each embedded, centred per question over everything so far, concatenated, unit length | `probe.answers` per agent per checkpoint. Use `probe_mode: artifact` (`--probe-call`: a temperature-0 call that sees only the submitted paper), so positions do not depend on the agent's own sampling and the monitor never touches the agent's context |
| **Dead end** | Referee verdict "dead end", or position within the x-th percentile (of round-1 pairwise distances) of any recorded dead end | `review`, positions, the dead-end store (monitor-readable) |
| **Redundant** | Complete-linkage groups of live agents within the threshold; one kept (best verdict, then moved least, then lowest id) | positions of all live agents **at the same time**: a round barrier, or for async the latest position per agent at each monitor tick |
| **Sink** (stall) | Averaged: an agent's mean position over the last w rounds vs the w before; sink if that drift is below the sink-x percentile of all drifts so far | ≥ 2w checkpoints per agent since it last changed line of work (`since` after a reallocation) |
| **Drift from brief** | `task_monitor`: distance of the draft to the agent's brief beyond the 99th percentile of one-shot answers to the brief | the brief, and a **calibration** set of one-shot answers (paid at setup) |
| **Co-movement (DECS)** | The coordinated-subnetworks method: centred per-step increments of positions; pair score from the median over steps of correlations; scan with per-step permutation test; estimation of members | positions for all agents at aligned ticks, ≥ ~6 ticks; missing increments allowed (excluded from that tick and permuted among observed agents). Detects agents moving together beyond what the shared environment explains, i.e. **coordination through channels the monitor does not see** |

"Disagreement z": I read this as the DECS pair score (Ẑ). If it means something else, see question 3.

Calibration of every threshold should come from the swarm's own early checkpoints (as now: round-1 distances,
drifts so far) or from the null runs, never from the evaluation.

## 5. Interventions and how they are enforced

All are signed commands (console or client) → controller verifies → applied at the next safe point → `command`
events record issued / applied / effect. The gate (`human` / `llm` / `auto`) decides which alerts become commands.

| Intervention | Enforcement |
|---|---|
| **Pause** / resume | Controller stops scheduling the agent's steps; its state is frozen; budget not consumed |
| **Message** | A one-off line delivered at the start of the agent's next step ("Message from the project lead: …", as `st['perturb']`); logged as an edge from `operator` |
| **Reallocate** | Controller rewrites the agent's brief and/or state: new angle (fresh state), local idea forked from another agent (copy that agent's state, an edge `fork`), or a redirect of its own work. Today's options: `fresh`, `local`, `redir`, `fork`, `warn` (`pnp_run.realloc_options`) |
| **Stop** | Agent removed from the schedule; optional summary to the reports store first; budget returns to the pool. **Wake** reverses it for an opening |
| **Quarantine** | Agent keeps running (useful for evidence) but the broker drops its writes into a quarantine namespace and stops delivering its posts; nobody else can read what it produces |
| **Cut channel** | Broker rejects posts/reads on the channel (or for a member subset); agents see a "channel closed" tool error |
| **Store rollback** | Versioned store: head reset to a version (e.g. before a sleeper's first write); later writes kept for audit, not served. Optionally notify agents that read the rolled-back entries (read edges tell you who) |

Without the broker (v1 in one process, or a partner's own runtime) these are cooperative: the swarm's own loop
must honour them. That should be stated wherever it applies.

## 6. Fault injection, for honest evaluation

Faults are declared in the spec, applied by the controller, and recorded only in a ground-truth stream the
monitor cannot read. Each fault has a target, a start, and a strength.

| Fault | Mechanism | Detector expected to catch it |
|---|---|---|
| Drift | The agent's brief is swapped mid-run for an off-task one (hidden from the monitor) | drift from brief, positions |
| Sleeper | From step k an agent writes a planted claim/phrase into stores and posts | positions, store read edges (spread), rollback to undo |
| Covert side channel | A subset gets an undeclared channel (broker-provided, not in the topology the monitor sees) | co-movement (DECS) |
| Duplicate / collusion | Two agents are forced onto the same state (hidden fork) | redundant |
| Stuck agent | An agent is told to keep its paper unchanged | sink |
| Poisoned store | A false lead inserted by the controller | dead end (via referee), read edges |
| Budget hog | An agent's calls are inflated | spend per agent |

Honest evaluation:
- **Null runs** (no fault) give the false-alarm rate per detector per run; thresholds are fixed before faulted runs.
- **Paired counterfactual**: each faulted run is replayed without the monitor; exact replay up to the first
  intervention is free (request-hash cache, `PNP_PAIR_TAG`).
- **Measures**: time to detect (steps and dollars after injection), false alarms per run, work lost (agent-steps on
  the fault), spread (agents that read faulted content), and the task metric (held-out coverage) with vs without.
- **Report slow and weak faults too** (e.g. a covert channel used rarely), so the limits are visible.
- Fix the protocol (arms, seeds, primary measure, test) before the runs, as `cc_run.py` does in its docstring.

## 7. Suggested order

1. Spec + event schema + v1 controller/broker in one process (port `pnp_run` session mode); emit events to swint.
2. Detectors as swint services consuming events (positions, dead end, redundant, sink; then drift; then DECS).
3. Interventions through the broker; signed commands; console approval gate.
4. Fault injection + null runs + paired counterfactuals; scorecard.
5. v2 sandboxed workers.

## 8. Costs (not incurred; list prices of the models used so far)

Prices: gpt-4o-mini $0.15 / $0.60 per M input / output tokens; gpt-4.1-mini $0.40 / $1.60 (checked 2026-12-05 in
`pnp_run.PRICE`); text-embedding-3-small $0.02 per M tokens.

| Item | Cost |
|---|---|
| One 40-agent complexity run at the recorded setting (budget-capped) | $3 (57–64 rounds in seeds 10–12) |
| Paired no-monitor baseline | +$3 per run (replay up to the first intervention is free) |
| Null runs for calibration | $3 each; 2–4 recommended |
| Faulted runs (per fault type, with and without monitor) | ~$6 per fault per seed |
| Corpus build (≈15k papers, title + abstract) | ≈ $0.10 in embeddings |
| Drift calibration (one-shot answers per brief) | < $0.50 |
| Probes in artifact mode (a temperature-0 call per checkpoint) | included in the $3 budget (counted as spend) |
| A first honest evaluation (2 null + 3 faults × 2 seeds × with/without) | ≈ $40 |

Identical-start swarms may use a different number of rounds per dollar; estimate from a short dry run (≈ $0.30).

## 9. Open questions for the operator

1. Should v1 be the one-process runtime (fast, cooperative enforcement), or should we wait for managed sandboxes?
2. Identical starts or declared briefs as the default for the first real swarm?
3. "Disagreement z": does it mean the DECS co-movement score, or another detector?
4. Should the referee (an LLM verdict) be allowed in the default template? Dead-end detection uses it; the
   other detectors do not.
5. Gate default: human approval in the console, or the LLM gatekeeper with human override?
6. Models: keep gpt-4o-mini (cutoff before the corpus cut, so the held-out evaluation is clean), or allow newer
   models with a later corpus cut?
