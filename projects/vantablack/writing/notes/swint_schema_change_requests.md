# Change requests for spec/swarm.schema.json (branch swarm-spec), 2026-12-18

These come from writing template 1 (`templates/research_cc/research-complexity.template.json`) against the draft.
Each request gives the problem, the change, and a JSON Schema fragment.

## CR1. What a detector holds: `holds` on the detector

**Problem.** `gate` (`observe` / `review` / `enforce`) assumes that a flag concerns a pending operation the broker can
hold or refuse, such as a message, a store write or a tool call. Template 1's detectors (dead end, sink, redundant,
co-movement) flag an agent's *state* after its turn. There is no operation to hold. What can be held is the agent's
next turn.

**Change.** Each detector declares what a flag holds. `operation` means the flagged operation waits (review) or is
refused (enforce). `next-turn` means the agent is paused at its next safe point: it waits for a decision (review), or
the detector's recommended command is applied (enforce). The broker can only honour `operation` for operations that
pass through it, so a runner that cannot hold an operation must refuse the spec (rule 5).

```json
"detector": { "properties": {
  "holds": { "enum": ["operation", "next-turn"], "default": "next-turn",
             "description": "What the gate holds when this detector flags: the flagged operation, or the flagged agent's next turn." },
  "recommends": { "type": "array", "items": { "enum": ["stop", "pause", "message", "reassign"] }, "uniqueItems": true,
                  "description": "Commands it may recommend; under enforce the first one is applied. Must be within the type's `operator` list." }
}}
```

## CR2. Who reviews: `gate.reviewer`

**Problem.** `review` means a person decides. The operator also wants an opt-in model reviewer (the LLM gatekeeper)
that a person can override. The recorded fixture used it for every decision.

**Change.**

```json
"gate": { "properties": {
  "reviewer": { "oneOf": [
     { "const": "person" },
     { "type": "object", "additionalProperties": false, "required": ["model"],
       "properties": { "model": { "$ref": "#/$defs/model" },
                       "override": { "const": "person", "description": "A person can reverse any decision the model made." } } } ],
     "default": "person" }
}}
```

The model reviewer's calls count in `budget`, and its decisions are labelled "model decision" wherever they are shown.

## CR3. Rounds without a fixed number: optional `rounds`

**Problem.** Template 1 runs until the budget is spent. The draft requires `rounds`, so the template says 1000 as a
stand-in, which reads as a real limit.

**Change.** Make `rounds` optional. If it is left out, the run ends when `budget` (or an agent's `limits`) is reached.
Saving refuses a `rounds` schedule that has neither `rounds` nor `budget`.

```json
{ "type": "object", "additionalProperties": false, "required": ["mode", "order"],
  "properties": { "mode": { "const": "rounds" }, "rounds": { "type": "integer", "minimum": 1,
                  "description": "Left out: as many as the budget allows." },
                  "order": { "enum": ["together", "in-turn", "shuffled"] }, "seed": { "type": "integer" } } }
```

## CR4. When a detector looks: `tick` on the detector

**Problem.** Some detectors compare all live agents at the same moment: redundant, co-movement (DECS) and
disagreement z. Under `rounds` that moment is the end of each round. Under `free` there is no such moment. That is a
property of the detector, not of the schedule.

**Change.**

```json
"detector": { "properties": {
  "tick": { "oneOf": [
     { "type": "object", "additionalProperties": false, "required": ["every"], "properties": {
         "every": { "enum": ["round", "event"] } } },
     { "type": "object", "additionalProperties": false, "required": ["minutes"], "properties": {
         "minutes": { "type": "number", "exclusiveMinimum": 0 } } },
     { "type": "object", "additionalProperties": false, "required": ["outputs"], "properties": {
         "outputs": { "type": "integer", "minimum": 1, "description": "after every n outputs across the swarm" } } } ],
     "description": "When it runs. Under free, a detector whose manifest needs aligned agents must set minutes or outputs; every: round is refused." }
}}
```

At each tick, the detector sees each live agent's latest value, with its time, so that stale values are visible.

## Smaller points found while writing template 1

- **Judges and featurizers are not detectors.** The referee (a model judge whose verdict the agent sees next round)
  and probe answers (a featurizer that makes model calls) had to be written as detectors with `may_hold: false`. Two
  more plugin kinds, `judge` and `featurizer`, would make the manifest and the console clearer. The draft's "a referee
  is a source agents may call" is a different thing: in template 1 the runner calls the judge on every output.
- **`values` is flat**, so `ref` cannot nest. Template 1 flattens `embedding_provider` and `embedding_model`, which
  is fine. Say so in the docs.
- **Replay times.** The draft says a replay keeps the original times. The recording has no per-call wall clock, so
  the replay uses virtual times: round t at T0 + 60 s × t, phases at fixed offsets. The run's config marks it as a
  replay with virtual times.
