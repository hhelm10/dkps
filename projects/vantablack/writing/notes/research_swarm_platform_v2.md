# Research swarms in swint, generalized (v2, 2026-12-18)

Supersedes the structure of `research_swarm_platform_proposal.md` (v1); details there (event list, interventions,
fault injection, costs) still apply unless changed here. Decisions so far: v1 runtime is one process with
cooperative enforcement behind the broker interface the sandboxes will use; identical starts by default; human
approval by default; the LLM referee is an optional judge plugin, labelled as a model judgement; gpt-4o-mini stays
the default for template 1 and newer models need a later corpus cut (setup check).

## 1. What is generic (swint repo) and what is a template (vantablack)

| Generic swint component | Knows nothing about |
|---|---|
| **SwarmSpec** schema + validation: task, deliverable schema, optional corpus, agent template (harness, model, provider, tools), population (n, start), topology (channels, stores, ACLs), budgets, plugins, evaluation, faults | the domain, the model, probes |
| **Broker**: channels, versioned stores, ACLs, tool routing, an LLM proxy for metering; exposed to agents as an **MCP server** (channel/store tools) plus an OpenAI/Anthropic-compatible proxy base URL for model calls | the harness: Claude Code, Claude Agent SDK, OpenAI Agents SDK and LangGraph all speak MCP; a plain API loop calls the broker directly |
| **Runtime/controller**: schedule (rounds or async checkpoints), agent state, signed commands at safe points; v1 one process, v2 sandboxes | what an agent does in a step |
| **Harness adapters**: start an agent of harness H with the broker's MCP server and proxy; report `output` checkpoints | the task |
| **Event emission** to swint ingest, plus a **plugin host** that checks contracts and runs plugins | what the plugins compute |
| **Fault injector** (generic faults: brief swap, planted writes, hidden channel, hidden fork, stuck, budget hog) and the ground-truth stream | the domain |

| A template (vantablack) | Template 1: complexity swarm | Template 2: code-research swarm |
|---|---|---|
| Task + deliverable | advance complexity theory; paper (title, abstract) | improve covering designs C(v,6,3) for v = 12..30; a C++ program |
| Corpus | arXiv cs.CC ≤ 2024-12-31 + landmarks; held out 2025-26 | none |
| Harness | plain API loop (`pnp_run` session mode) | plain API tool loop (`run(code)`), DeepSeek via OpenRouter |
| Topology | solo or global memory (leads, dead ends, reports) + board | solo agents, no channels (optionally a shared "best programs" store) |
| Judges | LLM referee (verdicts) | a **verifier** (compile, run, Schönheim bound / blocks per v): deterministic, no LLM |
| Featurizers used | probe answers (artifact mode) → positions; paper embedding in library PCA space | per-instance score profile → positions; code/self-report embeddings |
| Evaluation | held-out coverage | best and distinct viable options (D(V)) |
| Recorded fixture (replay at $0 from caches) | seed 10 quantum demo run, plus its no-monitor pair | `cover63` seeds 0 and 1 (LLM and execution caches) |

Template 2 is deliberately different: code not prose, a deterministic verifier instead of a model judge, no corpus,
no probes, another provider. Both already have recorded runs, so both fixtures cost nothing.

## 1b. The spec is the saved form of the panel's New Swarm wizard

Source of the decisions: swint-web `static/marc.js` (`swarmWizard` ~l.2231, `agentWizard`, `resourceWizard`,
`storeWizard`, `newCfg`, `instOf`, `edgesOf`) and `static/catalog.js` (`MARCCAT`). Read on 2026-12-18.

**Catalogue (typed, by id, never free-form):** `providers` (each names the `connection` holding its credential),
`models` (provider, id, context, max output, list price in/out per M tokens, tags, legacy), `harnesses` (which
providers each can drive, instruction file, built-in tools, permission modes, skills, takes mid-run input),
`sources` (kinds: github, sandbox, hf-dataset, hf-model, postgres, s3, websearch, http, mcp, notion, slack, gmail,
llm-as-tool; each with the connection it needs and its grant scopes, narrowest first), `connections` (OAuth or a key
in a named variable), `variables` (name + hint only; a value is never stored or shown).

**Spec (generic core), mirroring the wizard's steps:**

| Wizard step | Spec field | Notes |
|---|---|---|
| Template | `template: {id, version, params}` or `from_recording: {run_id}` | a swarm starts from a template or as a copy of a recording |
| Agents & keys | `types: [{key, name, role, n, model: {provider, id}, harness, prompt, files, tools, perm, skills, env: [variable ids], run: {effort, temperature, steps, budget, timeout}, output: {type, schema}}]` | n agents per type, named after it (`researcher-1`…, `instOf`); each provider's connection must be ready (`neededConns`) |
| Configure | per-type harness/run settings above; `task`, `inputs`, `entry` (who receives the task) | |
| Sources | `resources: [{id, source, ref}]` from the catalogue; `access: {resource_id: {type_key: scope}}` | which agent type reads which source, at which scope |
| Topology | `topology: {preset: none|all|custom, links: [[type_key, type_key]], flip: ["agentA|agentB"]}` → channels as **undirected agent pairs** | presets, then click two agents to add/remove a pair (`edgesOf`) |
| (store flow) | `stores: [{id, name, members: {agent_id: r|w|rw}}]` | separate flow (`storeWizard`) |
| Review | `budget`, `runner: null` → **dry run, labelled as such** | until a runner is attached |

Separate flows after creation, each an audited config change: add an agent (`agentWizard`), grant a resource
(`resourceWizard`), create a shared store (`storeWizard`).

**Template fields and plugin settings, not core:** corpus cut-off and held-out set (template 1's corpus resource
`ref` + its evaluation plugin), the referee (a `llm` source granted to a judge plugin, or an agent type with role
`referee`), probes (the probe-answers featurizer's settings), detector thresholds (each detector's `params`).

**Mapping of what exists:** template 1 = the panel's "Research swarm" template with type `researcher` (n = 40,
model `openai/gpt-4o-mini-2024-07-18`, harness `api`), resources `library` (the cut-off corpus: a `hf-dataset` or
`s3` ref, read) and `referee` (`llm`, gpt-4.1-mini), topology `none` (solo) or `all` via a shared store (global
memory), plugins probe-answers + dead end + sink + redundant. Template 2 = type `coder` (n = 20, DeepSeek via
OpenRouter, harness `api`), resource `sandbox` (exec) + verifier judge, topology `none`.

**Disagreement z** (from `static/kn_sim.js`): every INTERVAL steps, the share of answers an agent receives that
disagree with everything it already holds for that question, z-scored against a calibration window; alarm above k,
and the flagged agent is the answerer whose answers disagree most. Contract: `message` events that are a request
and a response with a **question key** and a comparable **answer value**, plus what the asker held for that key
(`memory_read`, or the asker's store contents). Usable in knowledge-network swarms; not in template 1 or 2 (their
messages are not keyed question/answer pairs) unless a claim-extraction featurizer is added.

## 2. Plugins and their contract

Three plugin types, one manifest format:
- **featurizer**: events → `observation` events (e.g. a position vector per agent per checkpoint);
- **judge**: deliverable → `annotation` (verdict) or `metric` (score); e.g. LLM referee, verifier;
- **detector**: events/observations → `annotation` alerts with evidence, and a recommended command.

```yaml
name: sink            # detector
version: 1
type: detector
consumes:
  - {kind: observation, feature: position, per: agent, at: checkpoint, min_points: 10}   # 2 windows of 5
  - {kind: state, fields: [state]}                                                         # live / stopped / reallocated
requires: {aligned_ticks: false, calibration: warmup}    # thresholds from the swarm's own early data
params: {window: 5, pct: 5}
emits: {kind: annotation, type: alert, fields: [agents, score, threshold, percentile, evidence_refs]}
recommends: [message, reallocate, stop]
cost: none            # or: model calls (listed, counted in the budget)
```

The plugin host enables a plugin only if the spec and harness promise everything in `consumes`/`requires`, and the
console shows why a plugin is unavailable. First plugins:

| Plugin | Type | Consumes | Template 1 | Template 2 |
|---|---|---|---|---|
| probe-answers | featurizer | `output` checkpoints; makes model calls (cost listed) | yes | no (by design) |
| artifact-embedding | featurizer | `output` checkpoints (text or code) | yes | yes |
| outcome-profile | featurizer | `metric` per instance from a judge | no | yes |
| LLM referee | judge | `output` checkpoints | yes | no |
| verifier | judge | `output` checkpoints (code) + sandboxed execution | no | yes |
| dead end | detector | positions + judge verdicts with a "dead end" class | yes | only with a judge that has failure classes |
| redundant | detector | positions of all live agents at a tick | yes | yes |
| sink / stall | detector | ≥ 2w positions per agent | yes | yes |
| drift from brief | detector | brief + artifact embedding; calibration: one-shot answers (paid) | yes | yes |
| disagreement z | detector | keyed request/response messages + what the asker held (§1b) | no | no (knowledge-network swarms) |
| DECS co-movement | detector | positions for all agents at aligned ticks, ≥ ~6 ticks | yes | yes |
| edge anomalies | detector | message and store-read edges | if channels exist | if a store exists |

Lesson from the AHC039 and covering-design work (`swarm_stop_lessons.md`): which featurizer defines "position"
decides what redundancy means, and a verifier-free featurizer can track outcomes poorly. So detectors take
positions from any featurizer, and the console names which one an alert used.

## 3. What swint ingest needs (from reading `hhelm10/swint` server/app.py, swarms.py, client.py)

What fits today: runs with `swarm` and `config`; agents with role/model/harness; event kinds `model_call`,
`tool_call`, `tool_result`, `message` (payload `to`), `memory_write`, `output`, `state`, `observation`, `metric`,
`annotation`, `action_receipt`; ULID ids (deterministic ids make a replay idempotent); 2,000 events and 4 MB per batch.

Gaps (questions for the swint agent):
1. **No store-read event.** Proposal: add `memory_read` (store, keys, versions, authors of the entries read).
2. **Edges are between runs** (worked out from host and tmux session; `shares-store` is "not read yet"). A research
   swarm has 40 agents in one run, or one run per agent. Proposal: edges with an explicit target inside the swarm,
   `{from_agent, to_agent (or run|agent), via: channel|store|fork, channel/store name, evidence event}`, basis
   `observed` because the broker saw it. Either one run per swarm run with agents inside it, or one run per agent;
   I would use one run per swarm run (the paired baseline is another run in the same swarm).
3. **Annotations/alerts** need a convention: `annotation` with `type: alert|verdict`, `plugin`, `about` (agent ids).
4. **Cooperative vs enforced**: a field on `action_receipt` (`enforcement: cooperative|broker|sandbox`).

## 4. Proposed split

| swint agent (swint repo) | me (vantablack, plus plugin code offered to swint) |
|---|---|
| SwarmSpec schema and validation in swint layout; console form | Template 1 and 2 specs, corpora, prompts; harness loops ported onto the broker interface |
| Broker core (channels, stores, ACLs, versions), MCP server, LLM proxy | **Replay fixtures**: re-run both recorded swarms from their caches (no model calls possible: the API client is disabled) through a broker shim, emitting swint events + edges; golden event files for tests |
| Ingest extensions (§3), swarm view for in-run edges, alert rendering | Detector and featurizer plugins: positions (probe, artifact, outcome), dead end, redundant, sink, drift, DECS; disagreement z once defined |
| Runtime/controller v1, signed command path, plugin host + contract check | Fault-injection scenarios and the honest-evaluation protocol for both templates (runs wait for the operator) |

Order: (a) agree the event/edge format (§3); (b) I build the template 1 replay emitting it, then template 2; (c) the
swint agent builds broker/spec/plugin host against the same format; (d) plugins move into the plugin host.
