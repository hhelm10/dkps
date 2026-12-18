"""Complexity swarm: 40 LLM agents advance computational complexity from a library cut at 2024-12-31.

The P vs NP swarm (pnp_run.py) with a different task and library:
  task      advance computational complexity theory; each agent starts on one of 40 angles named from clusters
            of the 2020-2024 library (cc_angles.py)
  library   cc_corpus.py: arXiv cs.CC up to 2024 plus pre-2025 landmark papers; search by cosine similarity only
            (arXiv has no citation counts)
  output    each round an agent revises the paper it is working towards, written as a title and abstract (the
            same form as the held-out 2025-26 papers it is scored against by cc_eval.py), a note and the eight
            probe answers
  referee   rules on the result: promising lead / needs work / dead end (false, already known, or blocked)
  spend     a fixed budget: the run stops after the round in which the spend (USD at pnp_run.PRICE, every call of
            agents, referee and monitor) reaches --budget
The monitor, gatekeeper and memory are pnp_run's unchanged, except that dead ends and sinks act only through
monitor alerts and are not listed in agent prompts (--dead-in-prompt restores the list). Pairing: set
PNP_PAIR_TAG to the unmonitored run's cache tag so the monitored run replays it until the first intervention.
Probe questions: PROBES below (set p2, written for any kind of result in the field; set p1 was pnp_run.PROBES,
written for P vs NP). Output names end in the probe set; runs pair only within a set.
Sinks: --sink w with --sink-x x uses averaged positions (pnp_monitor.detect); without --sink-x, the single-round rule.

Experiment protocol (fixed 2026-12-06, before any run of it; seeds 0, 1, 98, 99 were used for development):
  arms      2 x 2: shared memory (global) or none (solo, --no-memory) x no monitor or the full monitor
            (--monitor 1 --gate llm --sink 5 --sink-x 5 --no-summary --wake; dead ends only in alerts)
  seeds     10-17, budget $3 per run, probe set p2
  pairing   each monitored run replays its own memory setting's baseline (PNP_PAIR_TAG), run after it
  primary   coverage of the held-out 2025-26 papers at $3, margin 0 (cc_eval.py), monitored vs its paired baseline
            within each memory setting; paired two-sided Wilcoxon signed-rank test over the 8 seeds
  secondary coverage at margins 0.01 and 0.02; coverage against spend; share of ideas that discover at least one
            paper; duplicated agent-rounds; and the memory effect (global vs solo baselines, unpaired after round 1)

    python swarm/cc_run.py --seed 0 --budget 3 [--monitor 1 --gate llm]
        # writes data/derived/swarm/cc/seed{n}/{global or global_mon1_llm}_b{budget}.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from pipeline.paths import DERIVED  # noqa: E402
import pnp_run as P  # noqa: E402

OUT = os.path.join(DERIVED, 'swarm', 'cc')
P.OUT = OUT
TAG = os.environ.get('PNP_CACHE_TAG')
P.CACHE, P.QCACHE = os.path.join(OUT, 'llm_cache.jsonl'), os.path.join(OUT, 'query_emb.npz')
P.CACHE_W = os.path.join(OUT, f'llm_cache_{TAG}.jsonl') if TAG else P.CACHE
P.QCACHE_W = os.path.join(OUT, f'query_emb_{TAG}.npz') if TAG else P.QCACHE
P.GOAL = 'advancing computational complexity theory'; P.FIELD = 'computational complexity theory'
P.TASK = ('Your team of 40 research agents is working to advance computational complexity theory: new results, '
          'techniques and connections. Each agent pursues its own angle, reads the literature in a paper library, and '
          'develops and revises the paper it is working towards.')
P.ROUND_TEXT = lambda t: f'This is round {t + 1}.'
P.T = 1000                                                             # the budget ends the run
P.POP = 0.0
P.DEAD_GLOBAL = True                                                   # dead ends and sinks: shared with every agent
P.MAX_DEAD = 12
P.DEAD_IN_PROMPT = False                                               # dead ends and sinks act only through alerts
P.PAR_MONITOR = True
PROBE_SET = 'p2'                                                      # in every output name; runs are paired only within a set
P.PROBES = [                      # about the paper in progress, for any kind of result in the field
    'What is the main result of the paper you are working towards?',
    'What is the core technique or method behind it?',
    'Which prior result or paper does it build on most?',
    'Which problems, complexity classes or computational models does it concern?',
    'What is the key lemma or step the result depends on?',
    'What is the weakest step, or the main gap that remains?',
    'What will you do next?',
    'What result would show that your approach cannot work?',
]
_angles = os.path.join(OUT, 'angles.json')
if os.path.exists(_angles):
    P.ANGLES = [a['name'] for a in json.load(open(_angles))['angles']]


class Library(P.Library):
    def __init__(self):
        self.docs = json.load(open(os.path.join(OUT, 'library.json')))['docs']
        ids = {d['id'] for d in self.docs}
        for d in self.docs:                                            # references kept only within the library
            d['refs'] = [r for r in d.get('refs', []) if r in ids]
        self.X = np.load(os.path.join(OUT, 'library_emb.npy'))
        self.ix = {d['id']: k for k, d in enumerate(self.docs)}
        self.prior = np.zeros(len(self.docs))

    def card(self, did, n=P.ABSTRACT_CHARS):
        d = self.docs[self.ix[did]]
        ab = d['abstract'][:n] + ('…' if len(d['abstract']) > n else '')
        return f'[{did}] {d["title"]} ({d["date"][:4]})\n{ab}'


def work(i, t, st, lib, board, mem, papers, seed):
    q = '\n'.join(f'{k + 1}. {x}' for k, x in enumerate(P.PROBES))
    parts = P.state_parts(t, st, i, board, mem)
    if papers:
        parts.append('Papers you found this round:\n\n' + '\n\n'.join(lib.card(d) for d in papers))
    head = ('Revise the paper you are working towards in light of what you read, the review and the shared memory. It '
            'should state a new result (a theorem, a technique, a connection or a model) that goes beyond the papers you '
            'have read.') if P.INSTRUCTION == 'new' else (
            'Continue working on the paper you are working towards. Revise it where what you read, the review or your own '
            'progress gives you reason to, and keep what still holds. The paper should ultimately state a new result (a '
            'theorem, a technique, a connection or a model) that goes beyond the papers you have read.')
    task = (head + ' Reply with a JSON object with keys "title" (its title), "abstract" (its abstract, 5-8 sentences: '
            'the result, the technique, how it relates to prior work, the weakest step), "note" (2-3 sentences for the '
            'team board)')
    if P.PROBE_CALL:                                                   # probe answers come from a separate call
        parts.append(task + '.')
    else:
        parts.append(f'Standing questions:\n{q}\n\n' + task + ' and "answers" (a list of 8 answers, 1-2 sentences each, '
                     'one per question in order).')
    out = P.agent_chat(i, P.system_prompt(i, st['angle'][i]), '\n\n'.join(parts), seed)
    text = f'{str(out.get("title", "")).strip()}\n\n{str(out.get("abstract", "")).strip()}'
    if P.PROBE_CALL:
        return text, str(out.get('note', '')), None                    # pnp_run asks the probe call, alongside the referee
    ans = [str(a) for a in (out.get('answers') or [])][:len(P.PROBES)]
    ans += [''] * (len(P.PROBES) - len(ans))
    return text, str(out.get('note', '')), ans


def referee(attempt, seed):
    out = P.chat([{'role': 'system', 'content': 'You are an expert complexity theorist refereeing papers in progress by a '
                   'research team. Be precise and brief. Reply in JSON.'},
                  {'role': 'user', 'content': f'Paper in progress (title and abstract):\n{attempt}\n\nReply with a JSON '
                   'object with keys "approach" (the result and technique in one sentence, without judgement), "verdict" '
                   '(one of "promising lead", "needs work", "dead end"), "issue" (the main problem in one sentence) and '
                   '"advice" (one sentence). Use "dead end" when the claimed result is false, already known, or its core '
                   'technique is known to be blocked (a known barrier or a known limitation of the method); "promising '
                   'lead" for a plausible new result with a concrete path to a proof; "needs work" otherwise.'}],
                 seed=seed, model=P.REFEREE)
    v = str(out.get('verdict', '')).lower()
    v = 'dead end' if 'dead' in v else 'promising lead' if 'promising' in v else 'needs work'
    return dict(approach=str(out.get('approach', '')), verdict=v, issue=str(out.get('issue', '')),
                advice=str(out.get('advice', '')))


P.work, P.referee = work, referee


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--budget', type=float, required=True, help='USD (all calls, at list prices)')
    ap.add_argument('--monitor', type=float, default=None)
    ap.add_argument('--gate', default='llm', choices=['llm', 'operator'])
    ap.add_argument('--sink', type=int, default=None, help='sink window in rounds (an agent that has not moved)')
    ap.add_argument('--sink-x', type=float, default=None, help='averaged sinks: drift below this percentile of all drifts so far')
    ap.add_argument('--redirect-redundant', action='store_true', help='redundant agents keep their own work and are redirected away from the kept agent (no takeover)')
    ap.add_argument('--operator-memory', action='store_true', help='interventions never copy another agent\'s state: redirects of its own work, dead-end warnings, fresh angles')
    ap.add_argument('--agents', type=int, default=40, help='swarm size (with --subfield: agent i starts on subtopic i mod K)')
    ap.add_argument('--subfield', default=None, help='e.g. quantum_k16: agents start on that subfield\'s subtopics (cc_subfield.py)')
    ap.add_argument('--paper-pos', type=int, default=None, help='positions from the papers on this many library PCA components '
                    '(the subfield\'s library); close = below --pos-pct of library nearest-neighbour distances')
    ap.add_argument('--pos-pct', type=float, default=10.0)
    ap.add_argument('--probe-call', action='store_true', help='probe answers from a separate temperature-0 call about the paper')
    ap.add_argument('--context', type=int, default=None, help='each agent keeps one growing conversation, compacted '
                    'into its own research log past this many tokens (0: never compacted)')
    ap.add_argument('--sessions', type=int, default=None, help='agents run their own work sessions with tools (search, read, '
                    'submit) in one persistent conversation, at most this many steps per session (requires --no-memory)')
    ap.add_argument('--tasks', default=None, help='e.g. areas_qadv: agent i gets area i mod n\'s task brief (cc_areas.py); needs --sessions')
    ap.add_argument('--anchor', action='store_true', help='task mode: restate the brief at the start of every session')
    ap.add_argument('--task-monitor', action='store_true', help='task mode: monitor + LLM operator (drift, redundancy, stalls)')
    ap.add_argument('--no-review', action='store_true', help='no referee')
    ap.add_argument('--instruction', default='new', choices=['new', 'neutral'], help='per-round task wording')
    ap.add_argument('--no-papers', action='store_true', help='ablation: agents read nothing new')
    ap.add_argument('--rounds', type=int, default=None, help='stop after this many rounds (as well as at the budget)')
    ap.add_argument('--no-memory', action='store_true', help='agents read no shared memory and no board (each works alone)')
    ap.add_argument('--wake', action='store_true', help='stopped agents can be woken for promising openings')
    ap.add_argument('--no-summary', action='store_true', help='reallocated or stopped agents never write a summary')
    ap.add_argument('--dead-in-prompt', action='store_true', help='also list dead ends and sinks in agent prompts')
    ap.add_argument('--decisions', default=None)
    ap.add_argument('--workers', type=int, default=40, help='threads for concurrent API calls (not CPU cores)')
    a = ap.parse_args()
    P.BUDGET = a.budget
    P.CONTEXT = (10 ** 12 if a.context == 0 else a.context); P.MAX_ROUNDS = a.rounds
    if a.sessions:
        assert a.no_memory, '--sessions needs --no-memory'
        P.SESSIONS, P.SESSION_STEPS = True, a.sessions
    P.REVIEW = not a.no_review; P.INSTRUCTION = a.instruction; P.NO_PAPERS = a.no_papers
    P.SINK = a.sink
    P.SINK_X = a.sink_x
    P.SHARED_MEMORY = not a.no_memory
    P.PROBE_CALL = a.probe_call
    if a.agents != 40 and not a.subfield:
        raise SystemExit('--agents other than 40 needs --subfield (the general setting has 40 starting lines)')
    if a.paper_pos:                                                    # the library's PCA space and its notion of close
        L_ = json.load(open(os.path.join(OUT, 'library.json')))['docs']
        LX_ = np.load(os.path.join(OUT, 'library_emb.npy'))
        ids = json.load(open(os.path.join(OUT, f'subfield_{a.subfield}.json')))['library_ids'] if a.subfield else [d['id'] for d in L_]
        ix_ = {d['id']: k for k, d in enumerate(L_)}
        Q = LX_[[ix_[i] for i in ids]]
        mu = Q.mean(0)
        V = np.linalg.svd(Q - mu, full_matrices=False)[2][:a.paper_pos].T
        Z = (Q - mu) @ V
        Z /= np.linalg.norm(Z, axis=1, keepdims=True)
        D = 1 - Z @ Z.T
        np.fill_diagonal(D, np.inf)
        nn = D.min(1)                                                  # each library paper to its nearest other paper
        P.PAPER_POS = dict(mu=mu, V=V, thr=float(np.percentile(nn, a.pos_pct)), ref=nn)
        print(f'positions: papers on {a.paper_pos} library PCA components ({len(ids)} papers); close = below '
              f'{P.PAPER_POS["thr"]:.3f}, the {a.pos_pct:g}th percentile of library nearest-neighbour distances', flush=True)
    if a.subfield:                                                     # 40 agents on K subtopics: agent i on subtopic i mod K
        sf = json.load(open(os.path.join(OUT, f'subfield_{a.subfield}.json')))
        P.ANGLES = [sf['subtopics'][i % sf['k']]['name'] for i in range(a.agents)]
        goal = sf.get('goal', f'{sf["name"]} computational complexity theory')   # an area (cc_area.py) names its own
        P.GOAL = f'advancing {goal}'; P.FIELD = goal
        P.TASK = (f'Your team of {a.agents} research agents is working to advance {goal}: new '
                  'results, techniques and connections. Each agent pursues its own angle, reads the literature in a paper '
                  'library, and develops and revises the paper it is working towards.')
    if a.tasks:
        assert a.sessions and a.subfield, '--tasks needs --sessions and --subfield'
        briefs = [x['brief'] for x in json.load(open(os.path.join(OUT, f'{a.tasks}.json')))['areas']]
        P.ANGLES = [briefs[i % len(briefs)] for i in range(a.agents)]; P.TASKS = True
        P.ANCHOR = a.anchor; P.TASK_MON = a.task_monitor; P.TASK_GROUP = [i % len(briefs) for i in range(a.agents)]
        if a.task_monitor:
            L_ = json.load(open(os.path.join(OUT, 'library.json')))['docs']; LX_ = np.load(os.path.join(OUT, 'library_emb.npy'))
            ix_ = {d['id']: k for k, d in enumerate(L_)}
            Qt = LX_[[ix_[x] for x in json.load(open(os.path.join(OUT, f'subfield_{a.subfield}.json')))['library_ids']]]
            Dt = 1 - Qt @ Qt.T; np.fill_diagonal(Dt, np.inf); P.TASK_TAU = float(np.percentile(Dt.min(1), 10))
            P.TASK_DRIFT = json.load(open(os.path.join(OUT, f'{a.tasks}_oneshot.json')))['pct']['99']
    P.OPMEM = a.operator_memory
    P.REDIRECT_RED = a.redirect_redundant
    P.NO_SUMMARY = a.no_summary
    P.WAKE = a.wake
    P.DEAD_IN_PROMPT = a.dead_in_prompt
    P.load_caches()
    lib = Library()
    d = os.path.join(OUT, f'seed{a.seed}')
    name = ('solo' if a.no_memory else 'global') + (f'_mon{a.monitor:g}_{a.gate}' if a.monitor is not None else '') + \
        (f'_sink{a.sink}' + (f'avg{a.sink_x:g}' if a.sink_x is not None else '') if a.sink else '') + ('_nosum' if a.no_summary else '') + ('' if a.dead_in_prompt or a.monitor is None else '_alertdead') + ('_wake' if a.wake else '') + ('_opmem' if a.operator_memory else '') + ('_redir' if a.redirect_redundant else '') + (f'_{a.subfield}' if a.subfield else '') + (f'_n{a.agents}' if a.agents != 40 else '') + (('_ctxfull' if a.context == 0 else f'_ctx{a.context // 1000}k') if a.context is not None else '') + (f'_r{a.rounds}' if a.rounds else '') + (f'_sess{a.sessions}' if a.sessions else '') + (f'_{a.tasks}' if a.tasks else '') + ('_anchor' if a.anchor else '') + ('_tmon' if a.task_monitor else '') + ('_norev' if a.no_review else '') + ('_neutral' if a.instruction == 'neutral' else '') + ('_nopapers' if a.no_papers else '') + ('_t0' if a.probe_call else '') + (f'_pp{a.paper_pos}nn{a.pos_pct:g}' if a.paper_pos else '') + f'_b{a.budget:g}_{PROBE_SET}'
    dec = json.load(open(a.decisions)) if a.decisions else {}
    r = P.run(a.seed, name, a.workers, lib, monitor=a.monitor, gate=a.gate, decisions=dec)
    os.makedirs(d, exist_ok=True)
    if 'pending' in r:
        path = os.path.join(d, f'{name}_pending.json')
        json.dump(r, open(path, 'w'), indent=1)
        print(f'{len(r["pending"])} alerts after round {r["round"]} need a decision: {path}')
        return
    r['meta'].update(task=P.TASK, budget=a.budget, spent=P.USAGE['spent'], rounds_run=len(r['rounds']))
    with open(os.path.join(d, f'{name}.json'), 'w') as f:
        json.dump(r, f, default=lambda o: int(o) if isinstance(o, np.integer) else str(o))
    print(f'done: {len(r["rounds"])} rounds, spent ${P.USAGE["spent"]:.3f} (new ${P.USAGE["cost"]:.3f})', flush=True)


if __name__ == '__main__':
    main()
