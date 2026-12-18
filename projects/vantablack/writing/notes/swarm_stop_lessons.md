# Research swarm: stop-and-reinvest — what we learned (2026-12-15)

Separate contribution from the subnetworks paper. Setup: N agents, each with budget b (total B = bN). Strategy under
test: stop redundant and stalled agents and give their remaining budget to their nearest neighbour ("twin"). Model:
DeepSeek v4.1 flash via OpenRouter, list price, no KV-cache discounts. No LLM judge anywhere.

## Bottom line

1. **On AHC039 (ALE-Bench heuristic contest) stopping never helped.** No stop rule beat "no stopping" on the private
   score of the dev-best agent, over 3 seeds. Twin transfer did beat a random recipient on 3/3 seeds, so the
   *nearest-neighbour* part of the idea carries signal; the *stopping* part costs more than it returns.
2. **Judging by the best agent is the wrong endpoint** for "diverse and viable options". Replaced by the distinct-options
   curve D(V). On AHC039 every arm has the same ceiling of about 2 distinct options above private ≈ 3550 — the task has
   one good solution family, so there is nothing for a diversity-preserving rule to preserve.
3. **Covering designs C(v,6,3) are a much better testbed**: several distinct viable families within one problem, and
   4–9 distinct options among agents with mean ≥ 0.80 per swarm.
4. **But redundancy has to be measured without a verifier** (real problems often have no scorable solution set), and
   none of the verifier-free representations we tried tracks outcome-based redundancy well enough to drive a stop rule.
   This is the same failure as the literature-discovery swarm: prose embeddings measure vocabulary/topic, not method.
   Stop-and-reinvest on covering designs was therefore not run.

## 1. AHC039 stop rules (scripts/ale/)

Primary endpoint: private score of the dev-best agent; paired over seeds 0–2, bootstrap 90% CI, sign-flip p.

| Arm | Redundancy signal | Seed 0 | Seed 1 | Seed 2 | vs none |
|---|---|---|---|---|---|
| none | — | 3763 | 3618 | 3674 | — |
| desc | self-report embedding | 3712 | 3616 | 3683 | worse/flat |
| resp | per-case dev z-scored RMS distance (≤ 0.133), latest program | 3680 | 3618 | 3674 | −27 |
| xtwin | resp + budget to nearest twin | 3687 | 3625 | 3696 | −15 |
| xrand | resp + budget to random agent | 3632 | 3612 | 3684 | — |
| xstall | best-program vectors + stall ($0.02 without improvement) + twin | 3680 | 3627 | 3697 | −17 |

- xtwin − xrand = +27, CI [+13, +41], 3/3 seeds: *where* freed budget goes matters.
- Per-stop counterfactual (resume the stopped agent): resp stops cost −8 vs −70 for matched random stops, so the rule
  picks less valuable agents than chance — just not valueless ones.
- Failure mode 1: "latest program" vectors matched broken programs (all-zero vectors at distance 0): 22 of 53 stops.
  Fixed by best-program vectors + stall; did not change the outcome.
- Failure mode 2: winners plateau and then break out late (seed 0, agent 7). Every rule stopped them.

## 2. Endpoint: distinct viable options (scripts/ale/ale_div_curve.py)

D(V): take agents in score order, keep each if it is ≥ d from every kept agent (d = quantile of between-agent
distances), count kept agents scoring ≥ V. Portfolio score = per-case best over agents ≥ V. On AHC039 (hidden-case
vectors): ~2 distinct options above private ≈ 3550 in every arm; restarts add options only at the low end; transfer
removes some there. Lesson: the endpoint needs a task where the top band is not one family.

## 3. Choosing a new setting

- Conjecture refutation (Graffiti-style graph bounds, scripts/conj/): verifiable and set-valued, but the user judged it
  less interesting than proposing viable solutions.
- Why literature discovery failed: (i) unverifiable abstracts + a mutual 5-NN embedding metric credited wrong solutions
  ~90% of the time; (ii) LLM referee; (iii) 40 different angles, so inter-problem variance swamped intra-problem
  variance; (iv) text-based behaviour representation; (v) sparse hits.
- Requirement from the user: **approaches within one problem**, otherwise agents on the same problem are flagged as
  redundant purely by topic.
- Screen (scripts/disc/disc_screen.py): sparse rulers fail (Wichmann dominates); Schur numbers inconclusive (plain local
  search never beats the recursive construction); **covering designs pass** (annealing best on all sizes, separation
  3.2, and theory has exact algebraic designs at v = 22 and 26).

## 4. Covering designs C(v,6,3), v = 12..30 (scripts/disc/)

Agents write C++ that prints a design per v; score = Schönheim bound / blocks (0 if invalid); profile = per-v scores.
20 agents × $0.15, seeds 0 and 1, $3.03 and $3.02.

| Seed | Best | Median agent | Distinct ≥ 0.75 (d=5% / 20%) | ≥ 0.80 | ≥ 0.85 |
|---|---|---|---|---|---|
| 0 | 0.877 | 0.814 | 14/19, 8/19 | 8/13, 4/13 | 2/2, 1/2 |
| 1 | 0.877 | 0.800 | 16/18, 8/18 | 9/10, 4/10 | 3/3, 1/3 |

Families on both seeds: exact algebraic designs (Witt S(3,6,22) from the Golay code; inversive plane of order 5,
S(3,6,26)) + search; pure search (greedy / tabu / annealing / ruin-and-recreate); cyclic Z_v orbit search (seed 1
agent 9, 0.854). Caveats: the algebraic designs are classical and recalled, not invented; some programs are
time-dependent (rerun noise 90th pct 0.62 vs 5% between-agent quantile 0.69), so d should be ≥ the 10% quantile.

## 5. Verifier-free redundancy (scripts/disc/disc_rep.py)

The user rejected outcome-based redundancy: real problems may have no verifiable/scorable solution set. Offline test
on the two baseline runs: agent states at spend checkpoints $0.04/0.08/0.12/0.15 (160 states), three representations,
graded against outcome-profile distances (available here only for grading) and against two explicit method facts
(latest program uses the Witt design; uses the inversive plane). Cost $0.90 (959 probe calls) + embeddings.

| Representation | ρ vs outcome distance | AUC closest-10% pairs | AUC same-Witt | AUC same-inversive | Stall AUC |
|---|---|---|---|---|---|
| Self-report (4 fields, embedded) | 0.09 | 0.59 | 0.52 | 0.58 | 0.63 |
| Latest code (embedded) | 0.13 | 0.66 | 0.45 | 0.46 | 0.54 |
| 6 probes, agent answers about itself (embedded) | 0.15 | 0.65 | 0.61 | 0.70 | 0.59 |
| Best probe: "what structure do you exploit?" | 0.16 | — | 0.63 | 0.70 | — |

- Centring embeddings (removing the shared topic) made every representation worse.
- Forward-looking probes ("what would you do instead", "what haven't you tried") carry no signal.
- Diagnosis: a sentence embedding is dominated by shared vocabulary (greedy, blocks, triples, cyclic); one decisive
  fact ("hard-codes the Witt design") is a small part of a paragraph, and agents mention designs they do not use.
- Untested next idea (declined for now): discrete yes/no probes (population-generated question bank, agents answer
  about their own program, Hamming distance), with a hand-written question set as an upper bound.

## Spend (this line of work, 2026-12-15)

Response-stop arms ≈ $3.3; transfer arms ≈ $4.2; refined stall arm ≈ $1.45; covering baselines $6.05; probes $0.90.

## Code and data (uncommitted)

- scripts/ale/: ale_swarm_stop.py (`--transfer`, `--vec`, `--stall`), ale_stop_pool.py, ale_stop_cf.py, ale_div_curve.py
- scripts/conj/: conj_inv.py, conj_pool.py, conj_baseline.py
- scripts/disc/: disc_problems.py, disc_screen.py, disc_swarm.py, disc_analyze.py, disc_rep.py
- data/derived/swarm/disc/: baseline runs, probe_answers.json, rep_compare.json
