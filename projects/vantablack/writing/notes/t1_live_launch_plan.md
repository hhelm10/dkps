# Template 1: first live launch from the swint console (plan, 2026-12-19)

No spend and no model calls until the operator approves the cost below. Everything here was prepared and tested at zero spend
(dry runs and a local stand-in for swint's model gateway).

**Tests** (`scripts/swarm/fake_runner_test.py`, all 13 scenarios pass). Live paths tested against a fake gateway:
- one position frame;
- positions with a 3-number position on the approved axes;
- alert severity;
- embedding and chat calls on the gateway paths, with the token and `X-Swint-Agent`;
- `memory_read` only;
- `query_emb.npz` saved;
- spend lines equal to what the fake gateway measured;
- 402 `swint_cap`: no retries, the run stopped for spend, then `done` and exit 0;
- a stop mid-call: the abandoned call is reported as an estimate;
- the gate: lapsed alerts, and a late decision answered with a failed receipt;
- refusals: a live start without the gateway, with or without keys.

## 1. The launch

**Research problem.** Options, all from the library we already have (arXiv, embedded with text-embedding-3-small):

| | Problem (what the researchers are told to advance) | Library | Notes |
|---|---|---|---|
| **A (pick)** | quantum computational complexity theory (subfield `quantum_k16`) | 1,832 papers | Same as the smoke test, so the only new things are the console, the person at the gate and the gateway. The position frame and its axis names are already approved for this library. |
| B | the complexity of quantum advantage and the classical simulation of quantum circuits (`qadv_k8`) | 446 papers | Narrower, so more sinks and duplicates; a better test of the detectors, but it needs a new position frame with approved axis names. |
| C | computational complexity theory as a whole | full library | Built for 40 starting lines; too big for a first run. |

**Size.** 8 researchers × 20 rounds, the same as the smoke test. Model: DeepSeek V4.1 Flash on OpenRouter, pinned to the
host wafer/us, with no fallbacks and reasoning off. It is used by the researchers, the referee and the probe answers.
Embeddings: OpenAI text-embedding-3-small. All calls go through swint's gateway (section 4).

**Cost.** The smoke test (8 × 20, 138 agent-rounds) cost $0.1226. Of that, $0.0053 was the model reviewer, which this
run does not use. That is about $0.00085 per agent-round.

| | Amount |
|---|---|
| Expected (160 agent-rounds, no planted faults stopping agents) | about $0.14 |
| Spend cap at launch | **$0.25** |
| Worst case | $0.25: the gateway refuses any call that could pass the cap, and the runner stops the run |

Our own ledger reserves the worst case of each call against the same cap, as a cross-check.

**Duration.** Model time is about 15 s per round, or 5 min in all. Each round that has alerts then waits for the
person (section 2):

| How the person responds | Expected duration |
|---|---|
| Answers each round's alerts in about 30 s | about 15 min |
| Never answers (every alert lapses after 2 min) | at most about 41 min |

Launch with a 60-minute limit.

**What this run should show that the smoke test did not:**
- a launch from the console, end to end: runner, adapter, gateway, swint;
- what a person's decisions look like next to the model reviewer's (smoke test: 17 reassign, 7 allow, 3 stop);
- how long a person takes to decide, and whether the waiting rounds feel workable;
- whether the operator's reassign text reaches the agent as a message;
- swint's own spend measurement against our spend lines;
- live events the console has not seen yet: severity on alerts, positions with the approved frame, lapsed alerts.

**Next size up:** 16 researchers × 20 rounds on problem B. That is about $0.28 expected with a $0.50 cap, and about twice
the decisions. It needs the adapter's limit of 8 researchers raised, a new frame for B, and a new dry run.

## 2. The person at the gate

From the smoke test's events (8 × 20, alerts as the detectors raised them):
- **Number of alerts:** 27 in all, by kind:
  - dead end: 23;
  - sink: 3;
  - redundant: 2 (one of them together with dead end).
- **Without the planted faults:** 10 of the 27 were on the two planted agents, so expect about 17–27 decisions.
- **When they arrive:** 1–3 alerts after each round. 18 of the 19 rounds that can be held had at least one. All alerts
  of a round arrive together and wait together; the last round has none, since there is no next turn to hold.
- **How fast:** if the person answers at once, a batch arrives about every 15 s.

Options:

| Option | Problem |
|---|---|
| A longer limit alone | Does not help an operator who steps away. |
| Decide only on sink and dead-end alerts | Removes only 1 of 27 decisions. |
| The model reviewer, with the operator able to overrule | Protocol 1 has no way to take back a decision once applied. Overruling would need a new command, so it does not exist today. |

**Recommendation: a person decides, with `gate.wait_minutes: 2`.**
- An alert left for 2 minutes lapses and the agent goes on, as with allow.
- The lapse is recorded as a decision event with reviewer `lapsed`.
- A decision that comes later gets a failed receipt saying the alert had lapsed.

The operator can then answer what they want to, and the run always finishes within its limit. This is now in the
template, its adapter and the tests.

Note for swint: swint's spec says a lapsed alert means "the operation is refused". For this template the held operation is
the agent's next turn, and refusing it would park agents with no way back. So here "refused" is read as "no intervention".

## 3. The dry run that unlocks live

**The settled template file.** `templates/research_cc/runner.template.json`, version 2, sha256 `cfa45c9c2168efd4226f81024de7aa7a523bb17730cb0f7f940226801b5b5c81`. Changes from version 1:
- `gate.wait_minutes: 2`;
- version 2.

The runner checks a template's sha256 when it loads `runner.json`, so the runner in tmux "runner" must be restarted
before the console offers this file.

**How the dry run finishes without dozens of decisions.**
- Launch it from the console in dry-run mode at 8 researchers × 3 rounds; rounds may be changed at launch, and the check
  is on the template file, not on its size.
- Alerts can come only after rounds 1 and 2.
- The operator may answer one or two of them, to see the flow in the console. The rest lapse after 2 minutes.
- So it finishes in about 5 minutes even if no one answers.
- It must end as "finished": a stopped dry run does not count.
- The check itself is unchanged.

## 4. The swint gateway

**What changed.** The adapter changed in four ways:
- **Clients:** chat goes to `$SWINT_GATEWAY_URL/openrouter/v1` and embeddings to `$SWINT_GATEWAY_URL/openai/v1`, with
  `SWINT_GATEWAY_TOKEN` as the key. Both are given explicitly; nothing is read from any `.env`, and no `OPENAI_*`
  default is used.
- **Live start:** a live start without both gateway variables is refused, and every `*_API_KEY` is removed, so no call
  can go around the gateway.
- **Calls:** each call carries `X-Swint-Agent` and an explicit `max_tokens`. There is no streaming.
- **The cap:** HTTP 402 `swint_cap` is not retried, and the run finishes as stopped for spend.

Spend lines and our `model_call` events stay, as the comparison.

**Fields we need the gateway to pass.**
- **Chat, request:**
  - `model`, `messages` (text only), `temperature`, `seed`, `max_tokens`, `response_format: {"type":"json_object"}`;
  - **`provider: {"only": ["wafer/us"], "allow_fallbacks": false}`**, the host pin. This is not a list of fallback
    models.
  - `reasoning: {"enabled": false}`;
  - **`usage: {"include": true}`**.
- **Chat, response:**
  - `choices[0].message.content`;
  - `usage.prompt_tokens` and `usage.completion_tokens`;
  - **`usage.cost`**;
  - top-level `provider` and `model`.
- **Embeddings, request:** `model`, `input` (a list of strings), and `encoding_format`. The OpenAI client adds
  `encoding_format` to every request by default (seen at the fake gateway).
- **Header:** `X-Swint-Agent` on every call: a researcher id, `referee`, `prober` or `monitor`.
- **Embeddings, response:** `data[].embedding`, `usage.prompt_tokens`, `model`.

If the pin is refused, the run cannot be compared with the smoke test, and the host and price may change between calls.
If `usage.cost` is dropped, our cross-check falls back to tokens × catalogue prices, marked as an estimate.

## 5. What the operator needs to do

1. **Keys:** two new keys, used only for this, in a new env file at mode 600 (below). Not the project's `.env` and not the
   template's env file. Do not copy keys from any other `.env`.

   | Variable | Key | Limit on the key |
   |---|---|---|
   | `OPENROUTER_API_KEY` | a new OpenRouter key | credit limit $1 |
   | `OPENAI_API_KEY` | a key in its own OpenAI project | project budget $1 (embeddings are about $0.003 a run) |

2. **`runner.json`.** Add a gateway section:
   ```json
   "gateway": {
     "env_file": "/home/paperspace/.config/swint/gateway.env",
     "keys": {"openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY"},
     "models": {"openrouter:deepseek/deepseek-v4.1-flash": {"input": 0.10, "output": 0.60},
                "openai:text-embedding-3-small": {"input": 0.02, "output": 0}}
   }
   ```
   - The DeepSeek prices are ceilings, sent to OpenRouter as `max_price`. The wafer/us list price is $0.05 / $0.48 per
     million tokens, so these leave headroom.

   In the template entry:
   - `"gateway": true`, if that is where swint reads it;
   - `"max_minutes": 60`;
   - after the dry run has finished, `"live": true`.

   Keep:
   - `max_usd` 0.5;
   - no `env_file` on the template;
   - `max_usd_per_day` 0.5, which covers a $0.25 run.
3. **Restart** the runner in tmux "runner" after the template file and `runner.json` change.
4. **Dry run** from the console: 8 × 3, dry-run mode, until it shows "finished".
5. **Live launch** from the console: 8 researchers × 20 rounds, $0.25 cap, 60 minutes. A person should be at the console
   for its first few rounds.
