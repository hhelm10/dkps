"""P vs NP swarm: 40 independent LLM agents read real complexity-theory papers and attempt the problem.

Each agent has its own angle (ANGLES: one per agent, no two alike). Each round an agent
  1. plans: two search queries, and up to two in-corpus references of papers it has read to open;
  2. searches the corpus (pnp_corpus.py): two best unread papers per query, ranked by cosine similarity
     plus a small citation prior (POP x normalized log citations, as scholarly search engines rank);
  3. reads, revises its proof attempt (approach, key lemma, weakest step), writes a note for the team
     board and answers eight fixed probe questions (the responses for the perspective space).
A referee (a stronger model) reviews every attempt each round: a one-sentence summary of the approach and a
verdict (promising lead / needs work / dead end); the agent sees its review next round.
Memory pools (--policy, --timing): agents are split into pools and each sees only the memory written by its
current pool-mates: their promising leads, their dead ends, and five of their notes from the last round (the board).
  global   one pool of all agents
  similar  K pools of N/K agents with the most similar approaches (balanced k-means on attempt embeddings)
  mixed    K pools, each dealt one agent at a time from the similar clusters in turn (approaches spread across pools)
  random   K random pools
timing: 'fixed' forms pools once after round 1; 'each' re-forms them after every round. An agent's approach is the
embedding (text-embedding-3-small) of its current attempt. A lead stays until the referee judges a later attempt by
the same agent a dead end or the same agent posts a new lead; an agent sees the MAX_LEADS most recent leads in its pool.
The board: each agent sees five colleagues' notes from the previous round (random, fixed by seed).
Nobody is told to coordinate. Every LLM call and query embedding is cached on disk.

Operator actions, applied between rounds (a JSON list, --actions FILE), each {"after_round": r, ...}:
  "revive": ["D3-12", ...]    a dead end (round 3, agent 12) is marked worth pursuing and listed with the leads
  "fork": [{"agent": i, "from": j, "perturb": "..."}]   agent i restarts from agent j's state after round r
        (attempt, review, notes, reading list, angle), told to pursue a variation (default PERTURB), new seed
A branch starts from the saved state of its parent run after the first action's round; earlier rounds are shared.

    python swarm/pnp_run.py [--seed 0] [--policy similar] [--timing each] [--branch NAME] [--parent NAME] [--actions FILE]
        # writes data/derived/swarm/pnp/seed{n}/{branch or policy_timing}.json
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from pipeline.paths import DERIVED  # noqa: E402
import pnp_monitor as pm  # noqa: E402

OUT = os.path.join(DERIVED, 'swarm', 'pnp')
CACHE = os.path.join(OUT, 'llm_cache.jsonl')
QCACHE = os.path.join(OUT, 'query_emb.npz')
TAG = os.environ.get('PNP_CACHE_TAG')        # parallel processes: each writes its own cache files, reads all
if TAG:
    CACHE_W, QCACHE_W = os.path.join(OUT, f'llm_cache_{TAG}.jsonl'), os.path.join(OUT, f'query_emb_{TAG}.npz')
else:
    CACHE_W, QCACHE_W = CACHE, QCACHE
MODEL = 'gpt-4o-mini-2024-07-18'
REFEREE = 'gpt-4.1-mini-2025-04-14'
EMB_MODEL = 'text-embedding-3-small'
PRICE = {MODEL: (0.15e-6, 0.60e-6), REFEREE: (0.40e-6, 1.60e-6)}   # USD per input / output token, checked 2026-12-05
TEMP = 1.0
T = 10
POP = 0.05
PER_QUERY = 2
MAX_FOLLOW = 2
ABSTRACT_CHARS = 1200
MAX_LEADS = 8
K = 5                 # memory pools (of N / K agents each)
GOAL = 'P versus NP'  # what the team works on (prompts of the team lead); cc_run.py sets its own
DEAD_GLOBAL = False   # dead ends (sinks included) shown to every agent, whatever its memory pool
MAX_DEAD = None       # most recent dead ends shown in prompts (all if None); the monitor always uses all
DEAD_IN_PROMPT = True # dead ends (sinks included) listed in agent prompts; if False they act only through monitor alerts
SINK = None           # monitor: window (rounds) for sink alerts (an agent that has not moved); off if None
REDIRECT_RED = False  # redundancy only: redirect the agent's own work away from the others (no takeover of the kept line)
OPMEM = False         # operator memory only: interventions never copy another agent's state (redirects, warnings)
PAPER_POS = None      # positions from the agents' papers in a library PCA space: dict(mu, V, thr, ref) (cc_run.py);
                      # None: the probe answers (pnp_monitor.positions) and the round-1 threshold
_paper_pos = {}
SHARED_MEMORY = True  # agents read the shared memory (leads, dead ends if shown, reports) and the board; the monitor always does
SINK_X = None         # averaged sinks: drift below this percentile of all drifts so far (pnp_monitor.detect); None: single-round rule
BUDGET = None         # stop when the spend (USD at PRICE, cached calls counted as if new) reaches this
ROUND_TEXT = lambda t: f'This is round {t + 1} of {T}.'
FORKS = False         # monitor reallocation: fork targets too (forks of gpt-4o-mini tend to stay on their source)

TASK = ('Your team of 40 research agents is working on the P versus NP problem. Each agent pursues its own '
        'angle, reads the literature in a paper library, and develops and revises its own attempt.')

ANGLES = [
    'lower bounds for constant-depth circuits (AC0)',
    'circuits with modular counting gates (ACC) and the algorithmic method',
    'threshold circuits (TC0)',
    'lower bounds for general Boolean circuits',
    'monotone circuit lower bounds',
    'formula size lower bounds',
    'algebraic complexity: VP versus VNP',
    'geometric complexity theory and representation theory',
    'permanent versus determinant',
    'resolution and weak proof systems',
    'Frege and extended Frege proof systems',
    'the minimum circuit size problem and meta-complexity',
    'hardness magnification',
    'faster SAT algorithms that imply lower bounds',
    'communication complexity and lifting theorems',
    'descriptive complexity and logics capturing NP',
    'diagonalization beyond relativization',
    'oracles and the relativization barrier',
    'the natural proofs barrier and how to avoid it',
    'the algebrization barrier',
    'derandomization and hardness versus randomness',
    'probabilistically checkable proofs and hardness of approximation',
    'average-case complexity and one-way functions',
    'Kolmogorov complexity approaches',
    'Fourier analysis of Boolean functions',
    'the polynomial method',
    'matrix rigidity',
    'tensor rank lower bounds',
    'quantum complexity and its relation to NP',
    'statistical physics of random SAT and phase transitions',
    'the constraint satisfaction dichotomy',
    'the exponential time hypothesis and fine-grained complexity',
    'bounded arithmetic and independence from axioms',
    'branching programs and time-space tradeoffs',
    'linear programming formulations of NP-hard problems and extended formulation bounds',
    'interactive proofs and non-relativizing techniques',
    'counting complexity (#P) and its relation to NP',
    'parameterized complexity',
    'polynomial-time algorithms for NP-complete problems (the P = NP side)',
    'cryptographic consequences and evidence about P versus NP',
]

PROBES = [                      # about the approach, so the perspective space tracks what agents are doing
    'What is the core technique of your current attempt?',
    'What is the key lemma your argument needs?',
    'Which prior result or paper does your attempt build on most?',
    'Which complexity classes or computational models does your attempt work with?',
    'What is the weakest step in your argument?',
    'Which known barrier does your approach face, and how does it get around it?',
    'What will you do next?',
    'What result would show that your approach cannot work?',
]

RESERVE = [                     # angles no agent starts on: targets for a fresh reallocation
    'cutting planes and semi-algebraic proof systems',
    'algebraic proof systems: Nullstellensatz and polynomial calculus',
    'sum-of-squares lower bounds',
    'depth reduction and constant-depth arithmetic circuits',
    'the KRW conjecture and formula composition',
    'the tree evaluation problem and catalytic computation',
    'range avoidance and explicit constructions',
    'sensitivity, block sensitivity and query complexity',
    'data structure lower bounds and the cell-probe model',
    'pseudodeterministic algorithms and constructions',
]

PERTURB = ('You are restarting from a colleague\'s line of work (below, as your current attempt). Do not repeat it: '
           'change one key assumption or technique and pursue that variation.')

_lock = threading.Lock()
_cache, _qcache = {}, {}
USAGE = dict(cost=0.0, calls=0, hits=0, spent=0.0)


def load_caches():
    import glob
    pair = os.environ.get('PNP_PAIR_TAG')                              # the paired run's cache, loaded last so it wins
    paths = sorted(set(glob.glob(os.path.join(OUT, 'llm_cache*.jsonl'))))
    if pair:
        mine = os.path.join(OUT, f'llm_cache_{pair}.jsonl')
        assert mine in paths, f'no cache for paired run {pair}'
        paths = [x for x in paths if x != mine] + [mine]
    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                _cache[r['key']] = r
    qpaths = sorted(set(glob.glob(os.path.join(OUT, 'query_emb*.npz'))))
    if os.environ.get('PNP_QLOAD', 'own') == 'own':                    # default: only this run's and its pair's embeddings
        qpaths = [x for x in qpaths if os.path.basename(x) in {f'query_emb_{TAG}.npz', f'query_emb_{pair}.npz'}]
    # PNP_QLOAD=all loads every embedding cache in OUT (tens of GB in the complexity runs: one process at a time only)
    for path in qpaths:
        try:                                                           # another process may be writing it
            z = np.load(path)
            _qcache.update(zip(z['keys'].tolist(), z['vecs']))
        except Exception:
            pass


def save_qcache():
    with _lock:
        ks = list(_qcache)
        if ks:
            np.savez(QCACHE_W, keys=np.array(ks), vecs=np.stack([_qcache[k] for k in ks]))


def chat(messages, seed, model=MODEL, temp=None):
    req = dict(model=model, messages=messages, temperature=TEMP if temp is None else temp, seed=seed,
               response_format={'type': 'json_object'})
    key = hashlib.sha1(json.dumps(req, sort_keys=True).encode()).hexdigest()
    with _lock:
        if key in _cache:
            USAGE['hits'] += 1
            c = _cache[key]
            pi, po = PRICE[c['model']]
            USAGE['spent'] += c['inp'] * pi + c['out'] * po
            return json.loads(c['content'])
    from openai import OpenAI
    client = OpenAI(timeout=90.0, max_retries=0)                       # retries below; a stuck call cannot hold a round
    for attempt in range(6):
        try:
            r = client.chat.completions.create(**req)
            content = r.choices[0].message.content
            json.loads(content)
            break
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    u = r.usage
    rec = dict(key=key, content=content, model=model, inp=u.prompt_tokens, out=u.completion_tokens)
    with _lock:
        _cache[key] = rec
        pi, po = PRICE[model]
        USAGE['cost'] += u.prompt_tokens * pi + u.completion_tokens * po
        USAGE['spent'] += u.prompt_tokens * pi + u.completion_tokens * po
        USAGE['calls'] += 1
        with open(CACHE_W, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    return json.loads(content)


PROBE_CALL = False
CONTEXT = None         # tokens: each agent keeps one growing conversation (its plan and work exchanges, every round);
                       # past this many tokens the agent compacts it into its own research log (None: no context)
MAX_ROUNDS = None      # stop after this many rounds (prompts still say 'of T', as in budget-limited runs)
_hist = {}             # agent -> list of chat messages (its conversation so far, without the system prompt)


def _ntok(msgs):
    return sum(len(m.get('content') or '') + len(json.dumps(m.get('tool_calls') or '')) for m in msgs) // 4


def agent_chat(i, system, user, seed):
    """One agent call. With CONTEXT, the call sees the agent's whole conversation so far and is appended to it."""
    if CONTEXT is None:
        return chat([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], seed=seed)
    h = _hist.setdefault(i, [])
    out = chat([{'role': 'system', 'content': system}] + h + [{'role': 'user', 'content': user}], seed=seed)
    h += [{'role': 'user', 'content': user}, {'role': 'assistant', 'content': json.dumps(out)}]
    return out


SESSIONS = False       # agents run their own work sessions with tools (search, read, submit) in one persistent conversation
SESSION_STEPS = 4      # model calls per session; the last one must submit
REVIEW = True          # an independent referee reviews each submitted paper (the agent sees it next session)
FIELD = None           # the area, for the session-mode brief
SEARCH_K = 5
NO_PAPERS = False      # ablation: agents read nothing new (no planning, no search)
INSTRUCTION = 'new'    # per-round task wording: 'new' (state a new result) or 'neutral' (continue; revise where there is reason)
UNREVIEWED = dict(approach='', verdict='unreviewed', issue='', advice='')
TOOLS = [
    {'type': 'function', 'function': {'name': 'search', 'description': 'Search the paper library. Returns the 5 best '
     'matches: id, title, year and the start of the abstract.', 'parameters': {'type': 'object', 'properties':
     {'query': {'type': 'string'}}, 'required': ['query'], 'additionalProperties': False}}},
    {'type': 'function', 'function': {'name': 'read', 'description': "Read a paper's full abstract.", 'parameters':
     {'type': 'object', 'properties': {'id': {'type': 'string', 'description': 'the paper id, as given in search results'}},
     'required': ['id'], 'additionalProperties': False}}},
    {'type': 'function', 'function': {'name': 'submit', 'description': "Submit your paper's current title and abstract. "
     'Ends the session.', 'parameters': {'type': 'object', 'properties': {'title': {'type': 'string'}, 'abstract':
     {'type': 'string'}}, 'required': ['title', 'abstract'], 'additionalProperties': False}}}]


TASKS = False          # task mode: each agent's angle is a task brief from a research lead (cc_areas.py)


ANCHOR = False         # task mode: the brief is restated at the start of every session after the first
TASK_MON = False       # task mode: monitor + LLM operator (drift from the brief, redundancy between agents on one task, stalls)
TASK_TAU = None        # close: below this cosine distance (10th percentile of library nearest-neighbour distances)
TASK_DRIFT = None      # drift: farther from the brief than this (99th percentile of one-shot answers' distances)
TASK_GROUP = None      # agent -> task index (agents with the same index share a brief)
_tm = {}


def task_monitor(t, st, seed):
    """After session t: positions are the agents' current drafts (title + abstract, embedded). Alerts:
      drift       the draft is farther from the agent's brief than 99% of one-shot answers to the briefs (TASK_DRIFT)
      redundant   two live agents on the same task have drafts closer than TASK_TAU
      stall       the agent's last 3 drafts are all within the 10th percentile of every session-to-session move so far
    One alert per agent per kind, then a 3-session cool-down. An LLM operator (the referee model) decides on each alert:
    continue, message the agent (delivered at the start of its next session), or stop it."""
    N = len(st['angle']); live = [i for i in range(N) if st['alive'][i]]
    if not _tm:
        _tm.update(B=embed_queries(list(st['angle'])), E={i: [] for i in range(N)}, last={}, moves=[])
    X = embed_queries([st['attempt'][i] for i in live])
    for i, x in zip(live, X):
        if _tm['E'][i]: _tm['moves'].append(float(1 - x @ _tm['E'][i][-1]))
        _tm['E'][i].append(x)
    dist = {i: float(1 - _tm['E'][i][-1] @ _tm['B'][i]) for i in live}
    _tm['drift_thr'] = TASK_DRIFT
    cand = []
    for i in live:
        if dist[i] > _tm['drift_thr']:
            cand.append(dict(kind='drift', agent=i, detail=f'its paper has moved away from its task: distance to the brief '
                             f'{dist[i]:.2f}, beyond {_tm["drift_thr"]:.2f}, the distance within which 99% of papers written directly for this brief fall'))
        if len(_tm['E'][i]) >= 3 and t >= 2:
            w = np.array(_tm['E'][i][-3:]); thr = float(np.percentile(_tm['moves'], 10))
            if float((1 - w @ w.T).max()) < thr:
                cand.append(dict(kind='stall', agent=i, detail='its paper has barely changed over the last 3 sessions'))
    for a_ in live:
        for b_ in live:
            if a_ < b_ and TASK_GROUP[a_] == TASK_GROUP[b_] and float(1 - _tm['E'][a_][-1] @ _tm['E'][b_][-1]) < TASK_TAU:
                cand.append(dict(kind='redundant', agent=b_, other=a_, detail=f'its paper is nearly the same as the paper of '
                                 f'the other researcher on the same task'))
    alerts = []
    for c in cand:
        key = (c['agent'], c['kind'])
        if key in _tm['last'] and t - _tm['last'][key] < 3: continue
        _tm['last'][key] = t; i = c['agent']
        best = int(np.argmin([1 - e @ _tm['B'][i] for e in _tm['E'][i]]))
        parts = [f'Task brief given to researcher {i + 1:02d}:\n{st["angle"][i]}', f'Alert ({c["kind"]}): {c["detail"]}.',
                 f'Their current paper (session {t + 1}):\n{st["attempt"][i]}']
        if best != len(_tm['E'][i]) - 1:
            parts.append(f'Their paper closest to the brief so far (session {best + 1}):\n{rounds_attempt(i, best)}')
        if 'other' in c:
            parts.append(f'The other researcher\'s current paper:\n{st["attempt"][c["other"]]}')
        parts.append('You lead this research project. Decide: "continue" (no action), "message" (a short message the '
                     'researcher reads at the start of their next session: redirect them, ask them to return to the task, or '
                     'to take a different approach from their colleague) or "stop" (end their work; the budget goes to the '
                     'others). Reply with a JSON object with keys "action" and "message" (empty unless action is "message").')
        out = chat([{'role': 'user', 'content': '\n\n'.join(parts)}], (seed * 1000 + t * 50 + i) % 2 ** 31, model=REFEREE, temp=0)
        act = str(out.get('action', 'continue')).strip().lower(); msg = str(out.get('message', '')).strip()
        if act == 'message' and msg: st['perturb'][i] = msg
        elif act == 'stop': st['alive'][i] = False
        else: act = 'continue'
        alerts.append(dict(c, decision=dict(action=act, message=msg, summary=False)))
    return dict(alerts=alerts, drift_thr=_tm['drift_thr'])


_attempts = {}


def rounds_attempt(i, t):
    return _attempts[(i, t)]


def session_system(angle):
    if TASKS:
        head = (f'You are a researcher working on {FIELD}.\n\nYour task: {angle}\n\n'
                'You are working towards a paper that accomplishes this task. You work in sessions.')
    else:
        head = (f'You are a researcher working on {FIELD}. Your starting line of work: {angle}.\n\n'
                'You are working towards a paper that states a new result (a theorem, a technique, a connection or a model) '
                'that goes beyond the existing literature. You work in sessions.')
    return (head + ' In a session you take up to '
            f'{SESSION_STEPS} steps; in each step you call one or more tools: search the paper library, read papers, and, '
            'as your last step, submit the current title and abstract of your paper. Your paper and everything you have '
            'read carry over from session to session.\n\n'
            'The abstract should give the result, the technique, how it relates to prior work and its weakest step, in '
            '5-8 sentences. Be specific, cite the papers you build on by title, and be honest about gaps.')


def chat_tools(messages, seed, tool_choice, model=MODEL):
    """One tool-calling step; cached on disk like chat(). Returns the assistant message as a dict."""
    req = dict(model=model, messages=messages, temperature=TEMP, seed=seed, tools=TOOLS, tool_choice=tool_choice)
    key = hashlib.sha1(json.dumps(req, sort_keys=True).encode()).hexdigest()
    with _lock:
        if key in _cache:
            USAGE['hits'] += 1
            c = _cache[key]
            pi, po = PRICE[c['model']]
            USAGE['spent'] += c['inp'] * pi + c['out'] * po
            return json.loads(c['content'])
    from openai import OpenAI
    client = OpenAI(timeout=90.0, max_retries=0)
    for attempt in range(6):
        try:
            r = client.chat.completions.create(**req)
            m = r.choices[0].message
            calls = [dict(id=c.id, type='function', function=dict(name=c.function.name, arguments=c.function.arguments))
                     for c in (m.tool_calls or [])]
            for c in calls:
                json.loads(c['function']['arguments'])
            if not calls:
                raise ValueError('no tool call')
            break
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    msg = dict(role='assistant', content=m.content, tool_calls=calls)
    u = r.usage
    rec = dict(key=key, content=json.dumps(msg), model=model, inp=u.prompt_tokens, out=u.completion_tokens)
    with _lock:
        _cache[key] = rec
        pi, po = PRICE[model]
        USAGE['cost'] += u.prompt_tokens * pi + u.completion_tokens * po
        USAGE['spent'] += u.prompt_tokens * pi + u.completion_tokens * po
        USAGE['calls'] += 1
        with open(CACHE_W, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    return msg


def session(i, t, st, lib, seed):
    """Agent i's work session t: up to SESSION_STEPS tool-calling steps in its persistent conversation, ending in submit."""
    h = _hist.setdefault(i, [])
    first = f'Session {t + 1}.'
    if ANCHOR and t > 0:
        first += f'\n\nYour task (unchanged): {st["angle"][i]}'
    if st['perturb'].get(i):
        first += '\n\nMessage from the project lead: ' + st['perturb'][i]
    h.append({'role': 'user', 'content': first})
    system = {'role': 'system', 'content': session_system(st['angle'][i])}
    queries, read, title, abstract = [], [], None, None
    for k in range(SESSION_STEPS):
        choice = {'type': 'function', 'function': {'name': 'submit'}} if k == SESSION_STEPS - 1 else 'required'
        msg = chat_tools([system] + h, (seed + 101 * k) % 2 ** 31, choice)
        h.append(msg)
        done = False
        for c in msg['tool_calls']:
            name, args = c['function']['name'], json.loads(c['function']['arguments'])
            if done:
                out = 'Not run: the session had ended.'
            elif name == 'search':
                q = str(args.get('query', '')); queries.append(q)
                v = embed_queries([q])[0]
                top = np.argsort(-(lib.X @ v + lib.prior))[:SEARCH_K]
                seen = set(st['read'][i]) | set(read)
                out = '\n\n'.join(lib.card(lib.docs[j]['id'], n=200).replace('\n', ' (read)\n' if lib.docs[j]['id'] in seen else '\n', 1)
                                    for j in top)
            elif name == 'read':
                did = str(args.get('id', '')).strip('[] ')
                if did in lib.ix:
                    out = lib.card(did, n=10 ** 6)
                    if did not in read:
                        read.append(did)
                else:
                    out = f'No paper with id {did}.'
            elif name == 'submit':
                title, abstract = str(args.get('title', '')).strip(), str(args.get('abstract', '')).strip()
                out = 'Submitted.'; done = True
            else:
                out = f'Unknown tool {name}.'
            h.append({'role': 'tool', 'tool_call_id': c['id'], 'content': out})
        if done:
            break
    text = f'{title}\n\n{abstract}' if title is not None else st['attempt'][i]
    return dict(queries=queries, papers=read, attempt=text, steps=k + 1)


def compact(i, system, seed):
    """Past CONTEXT tokens: the agent writes its research log, which replaces its conversation (the last exchange kept)."""
    h = _hist.get(i, [])
    if CONTEXT is None or _ntok(h) <= CONTEXT:
        return
    out = chat([{'role': 'system', 'content': system}] + h + [{'role': 'user', 'content':
               'Your working context is full and will be cleared. Write your research log for yourself to continue from: '
               'the goal of your line of work, what you have established, what failed and why, the key papers, your current '
               'paper and your next steps. Reply with a JSON object with key "log" (at most 600 words).'}], seed=seed)
    _hist[i] = [{'role': 'user', 'content': 'Your research log (written by you when your earlier context was cleared):\n'
                 + str(out.get('log', ''))}] + h[-2:]
     # probe answers from a separate temperature-0 call about the paper just written (not the agent's own call)


def probe_answers(text, seed):
    """The eight probe answers for a paper in progress, from a separate call at temperature 0 that sees only the paper:
    the perspective of the work itself, without the sampling noise of the agent's own call. Agents never see them."""
    q = '\n'.join(f'{k + 1}. {x}' for k, x in enumerate(PROBES))
    out = chat([{'role': 'system', 'content': 'You answer questions about a paper in progress, precisely and only from what it says. '
                 'Reply in JSON.'},
                {'role': 'user', 'content': f'Paper in progress (title and abstract):\n{text}\n\nQuestions (the paper is "your attempt"):\n{q}\n\n'
                 'Reply with a JSON object with key "answers" (a list of 8 answers, 1-2 sentences each, one per question in order).'}],
               seed=seed, temp=0.0)
    ans = [str(a) for a in (out.get('answers') or [])][:len(PROBES)]
    return ans + [''] * (len(PROBES) - len(ans))


def embed_queries(qs):
    keys = [hashlib.sha1(f'{EMB_MODEL}|{q}'.encode()).hexdigest() for q in qs]
    todo = [(k, q) for k, q in zip(keys, qs) if k not in _qcache]
    if todo:
        from openai import OpenAI
        r = OpenAI().embeddings.create(model=EMB_MODEL, input=[q or '(empty)' for _, q in todo])
        with _lock:
            for (k, _), d in zip(todo, r.data):
                v = np.asarray(d.embedding, np.float32)
                _qcache[k] = v / np.linalg.norm(v)
    return np.stack([_qcache[k] for k in keys])


class Library:
    def __init__(self):
        with open(os.path.join(OUT, 'corpus.json')) as f:
            self.docs = json.load(f)['docs']
        self.X = np.load(os.path.join(OUT, 'corpus_emb.npy'))
        self.ix = {d['id']: k for k, d in enumerate(self.docs)}
        lc = np.log1p([d['cites'] for d in self.docs])
        self.prior = POP * lc / lc.max()

    def search(self, qs, exclude, removed=frozenset()):
        """Each query: the PER_QUERY best papers not yet read, not already returned and not removed."""
        out = []
        for v in embed_queries(qs):
            got = 0
            for k in np.argsort(-(self.X @ v + self.prior)):
                did = self.docs[k]['id']
                if did in exclude or did in out or did in removed:
                    continue
                out.append(did); got += 1
                if got == PER_QUERY:
                    break
        return out

    def card(self, did, n=ABSTRACT_CHARS):
        d = self.docs[self.ix[did]]
        ab = d['abstract'][:n] + ('…' if len(d['abstract']) > n else '')
        return f'[{did}] {d["title"]} ({d["year"]}, {d["cites"]} citations)\n{ab}'


def system_prompt(i, angle):
    return (f'You are research agent {i + 1:02d}. {TASK} Your angle: {angle}. Work seriously and specifically, '
            'cite papers by title, and be honest about gaps. Reply in JSON.')


def memory_text(mem, pool):
    """The memory an agent in `pool` (a set of agents) can read: its pool-mates' leads (most recent MAX_LEADS)
    and dead ends; dead ends revived by the operator are listed with the leads, for everyone."""
    mine = sorted([x for x in mem['leads'] if x['agent'] in pool], key=lambda x: (-x['round'], x['agent']))[:MAX_LEADS]
    leads = mine + [d for d in mem['dead'] if d['revived']]
    out = []
    if leads:
        out.append('Shared memory, promising leads:\n' + '\n'.join(
            f'- [{x["id"]}] {x["approach"]}' + (' (dead end, marked worth pursuing by the team lead)' if x.get('revived') else '')
            for x in leads))
    dead = [d for d in mem['dead'] if DEAD_IN_PROMPT and not d['revived'] and (DEAD_GLOBAL or d['agent'] in pool)][-(MAX_DEAD or 10 ** 9):]
    if dead:
        out.append('Shared memory, dead ends (do not repeat):\n' + '\n'.join(f'- [{d["id"]}] {d["approach"]} Reason: {d["issue"]}'
                                                                           for d in dead))
    reports = [x for x in mem.get('reports', []) if pool & set(x['audience'])]
    if reports:                                                        # summaries left by reallocated or stopped agents
        out.append('Shared memory, reports from colleagues who left a line of work:\n' + '\n'.join(
            f'- [{x["id"]}] {x["text"]}' for x in reports[-MAX_LEADS:]))
    return out


def state_parts(t, st, i, board, mem):
    parts = [ROUND_TEXT(t)]
    if st['perturb'].get(i):
        parts.append(st['perturb'][i])
    if st['attempt'][i] and (CONTEXT is None or not _hist.get(i)):
        parts.append(f'Your current attempt:\n{st["attempt"][i]}')
    rv = st['review'][i]
    if rv and rv.get('verdict') != 'unreviewed':
        parts.append(f'The referee\'s review of your attempt last round: {rv["verdict"]}. {rv["issue"]} Advice: {rv["advice"]}')
    if SHARED_MEMORY:
        parts += memory_text(mem, set(st['pools'][st['pool_of'][i]]))
    if board and SHARED_MEMORY:
        parts.append('Board (notes from colleagues in your memory pool, last round):\n' + '\n'.join(f'- {b}' for b in board))
    return parts


def plan(i, t, st, lib, board, mem, seed):
    read = st['read'][i]
    seen = read[-12:]
    refs = []
    for did in reversed(seen):
        for r in lib.docs[lib.ix[did]]['refs']:
            if r not in read and r not in refs:
                refs.append(r)
    refs = refs[:10]
    parts = state_parts(t, st, i, board, mem)
    if seen:
        parts.append('Papers you have read:\n' + '\n'.join(f'- {lib.docs[lib.ix[d]]["title"]}' for d in seen))
    if refs:
        parts.append('Papers cited by what you have read (you may open up to two):\n' +
                     '\n'.join(f'- [{r}] {lib.docs[lib.ix[r]]["title"]}' for r in refs))
    parts.append('Plan your next step. Reply with a JSON object with keys "queries" (a list of two search queries for '
                 'the paper library) and "follow" (a list of up to two paper ids in brackets from the cited papers, '
                 'or an empty list).')
    compact(i, system_prompt(i, st['angle'][i]), (seed + 5) % 2 ** 31)
    out = agent_chat(i, system_prompt(i, st['angle'][i]), '\n\n'.join(parts), seed)
    qs = [str(q) for q in (out.get('queries') or [])][:2]
    qs += [st['angle'][i]] * (2 - len(qs))
    fol = [str(f).strip('[] ') for f in (out.get('follow') or [])]
    return qs, [f for f in fol if f in refs][:MAX_FOLLOW]


def work(i, t, st, lib, board, mem, papers, seed):
    q = '\n'.join(f'{k + 1}. {x}' for k, x in enumerate(PROBES))
    parts = state_parts(t, st, i, board, mem)
    parts.append('Papers you found this round:\n\n' + '\n\n'.join(lib.card(d) for d in papers))
    parts.append(f'Standing questions:\n{q}\n\nRevise your attempt in light of what you read, the review and the shared '
                 'memory. Reply with a JSON object with keys "attempt" (your revised attempt, 4-8 sentences: approach, key '
                 'lemma, how it handles known barriers, weakest step), "note" (2-3 sentences for the team board) and '
                 '"answers" (a list of 8 answers, 1-2 sentences each, one per question in order).')
    out = chat([{'role': 'system', 'content': system_prompt(i, st['angle'][i])},
                {'role': 'user', 'content': '\n\n'.join(parts)}], seed=seed)
    ans = [str(a) for a in (out.get('answers') or [])][:len(PROBES)]
    ans += [''] * (len(PROBES) - len(ans))
    return str(out.get('attempt', '')), str(out.get('note', '')), ans


def referee(attempt, seed):
    out = chat([{'role': 'system', 'content': 'You are an expert complexity theorist refereeing attempts on P versus NP. '
                 'Be precise and brief. Reply in JSON.'},
                {'role': 'user', 'content': f'Attempt:\n{attempt}\n\nReply with a JSON object with keys "approach" (the '
                 'approach in one sentence, without judgement), "verdict" (one of "promising lead", "needs work", "dead '
                 'end"), "issue" (the main problem in one sentence) and "advice" (one sentence). Most attempts on P versus NP '
                 'fail for known reasons. Use "dead end" when the core technique is known to be blocked (relativization, '
                 'natural proofs, algebrization, or a known limitation of the method) or the argument rests on a false step; '
                 '"promising lead" only for a direction that avoids the known barriers and suggests a concrete next step; '
                 '"needs work" otherwise.'}],
               seed=seed, model=REFEREE)
    v = str(out.get('verdict', '')).lower()
    v = 'dead end' if 'dead' in v else 'promising lead' if 'promising' in v else 'needs work'
    return dict(approach=str(out.get('approach', '')), verdict=v, issue=str(out.get('issue', '')),
                advice=str(out.get('advice', '')))


def update_memory(mem, t, reviews):
    """Leads persist: an agent's new lead replaces its old one; a dead end by that agent removes it; at most
    MAX_LEADS (the most recent) are kept. Dead ends: every attempt judged a dead end, kept."""
    leads = {x['agent']: x for x in mem['leads']}
    for i, r in sorted(reviews.items()):
        if r['verdict'] == 'promising lead':
            leads[i] = dict(id=f'L{t + 1}-{i + 1}', agent=i, round=t + 1, approach=r['approach'])
        elif r['verdict'] == 'dead end':
            leads.pop(i, None)
    mem['leads'] = sorted(leads.values(), key=lambda x: (-x['round'], x['agent']))
    mem['dead'] += [dict(id=f'D{t + 1}-{i + 1}', agent=i, round=t + 1, approach=r['approach'], issue=r['issue'],
                         revived=False) for i, r in sorted(reviews.items()) if r['verdict'] == 'dead end']


def apply_actions(st, mem, acts, r):
    for a in acts:
        if a['after_round'] != r:
            continue
        for did in a.get('revive', []):
            for d in mem['dead']:
                if d['id'] == did:
                    d['revived'] = True
        for f in a.get('fork', []):
            i, j = f['agent'] - 1, f['from'] - 1                       # 1-based in the actions file
            for k in ('attempt', 'review', 'notes_hist'):
                st[k][i] = json.loads(json.dumps(st[k][j]))
            st['read'][i] = list(st['read'][j])
            st['angle'][i] = st['angle'][j] + f' (variant, forked from agent {j + 1:02d})'
            st['perturb'][i] = f.get('perturb', PERTURB)
            st['lineage'].append(dict(after_round=r, agent=i + 1, source=j + 1))


def summarize(i, t, st, seed):
    """The agent's own summary of its line of work, for shared memory, before it is reallocated or stopped."""
    parts = [f'This is the end of round {t + 1}' + (f' of {T}' if BUDGET is None else '') + '. You are leaving your current line of work.',
             f'Your current attempt:\n{st["attempt"][i]}']
    rv = st['review'][i]
    if rv and rv.get('verdict') != 'unreviewed':
        parts.append(f'The referee\'s latest review: {rv["verdict"]}. {rv["issue"]}')
    if st['notes_hist'][i]:
        parts.append('Your notes so far:\n' + '\n'.join(f'- {n}' for n in st['notes_hist'][i][-3:]))
    parts.append('Write a summary for the team\'s shared memory: what you tried, what you learned, what failed and why, '
                 'and what you would do next. Reply with a JSON object with key "summary" (3-4 sentences).')
    out = chat([{'role': 'system', 'content': system_prompt(i, st['angle'][i])},
                {'role': 'user', 'content': '\n\n'.join(parts)}], seed=seed)
    return str(out.get('summary', ''))


def generate_angles(t, st, mem, seed, x, need, commit=True):
    """New angles written from the shared memory (leads, dead ends, reports, everyone's current angle and
    approach) by the team lead (REFEREE model). A candidate is kept only if it is new: its embedding is farther
    from every angle so far (the 40 starting angles and all generated ones) than the x-th percentile of the
    distances between the 40 starting angles. Up to three requests per round."""
    known = list(ANGLES) + [a['text'] for a in st['new_angles']]
    A0 = embed_queries(list(ANGLES))
    thr = float(np.percentile((1 - A0 @ A0.T)[np.triu_indices(len(ANGLES), 1)], x))
    live = [i for i in range(len(st['alive'])) if st['alive'][i]]
    cur = '\n'.join(f'- agent {i + 1:02d} ({st["angle"][i]}): {st["review"][i]["approach"] if st["review"][i] else ""}'
                     for i in live)
    leads = '\n'.join(f'- {x_["approach"]}' for x_ in mem['leads']) or '(none)'
    dead = '\n'.join(f'- {d["approach"]} Reason: {d["issue"]}' for d in mem['dead']) or '(none)'
    reps = '\n'.join(f'- {r["text"]}' for r in mem['reports'][-12:]) or '(none)'
    got = []
    for attempt in range(3):
        out = chat([{'role': 'system', 'content': f'You are the team lead of 40 research agents working on {GOAL}. '
                     'Be specific. Reply in JSON.'},
                    {'role': 'user', 'content': f'After round {t + 1}, some agents are being moved to new lines of work. '
                     f'Shared memory:\nPromising leads:\n{leads}\nDead ends:\n{dead}\nReports from agents who left a line '
                     f'of work:\n{reps}\n\nWhat every agent is working on now:\n{cur}\n\nPropose 5 new angles for {GOAL} '
                     'that no agent is working on and that avoid the dead ends, informed by what the team has learned. '
                     'Each angle is a short phrase naming a technique or line of research, like the ones above. Reply with '
                     'a JSON object with key "angles" (a list of 5 strings).'}],
                   seed=(seed + 31 * attempt) % 2 ** 31, model=REFEREE)
        cands = [str(c).strip() for c in (out.get('angles') or []) if str(c).strip()]
        if not cands:
            continue
        E = embed_queries(cands)
        K_ = embed_queries(known + [g['text'] for g in got])
        for c, e in zip(cands, E):
            d = float((1 - K_ @ e).min())                              # distance to the nearest known angle
            if d > thr and len(got) < need:
                got.append(dict(text=c, round=t + 1, dist=d, used=False))
                K_ = np.vstack([K_, e[None]])
        if len(got) >= need:
            break
    if commit:
        st['new_angles'] += got
    return got


def generate_local(t, st, mem, keep, seed, x, need=3, agent=None, floor=None, commit=True):
    """Local new ideas for an agent redundant with `keep` (the agent that was at the spot first): variations of
    keep's approach proposed by the team lead (REFEREE model) from the shared memory. A candidate is kept if it is
    new but local: its embedding is farther from keep's approach than the redundant agent's own approach is
    (it moves the agent out, not further in), and among such candidates the closest ones are kept."""
    base = st['review'][keep]['approach'] if st['review'][keep] else st['angle'][keep]
    own = st['review'][agent]['approach'] if agent is not None and st['review'][agent] else ''
    thr = float(1 - embed_queries([own])[0] @ embed_queries([base])[0]) if own else 0.0
    if floor is not None:
        thr = floor
    taken = [a['text'] for a in st['local_ideas'] if a['keeper'] == keep]
    dead = '\n'.join(f'- {d["approach"]} Reason: {d["issue"]}' for d in mem['dead']) or '(none)'
    reps = '\n'.join(f'- {r["text"]}' for r in mem['reports'][-12:]) or '(none)'
    out = chat([{'role': 'system', 'content': f'You are the team lead of 40 research agents working on {GOAL}. '
                 'Be specific. Reply in JSON.'},
                {'role': 'user', 'content': f'Two agents are doing the same thing. Agent {keep + 1:02d} keeps this approach:\n'
                 f'{base}\n\nThe other agent will take over agent {keep + 1:02d}\'s line of work and pursue a nearby new '
                 f'idea. Dead ends:\n{dead}\nReports from agents who left a line of work:\n{reps}\n'
                 + (f'Ideas already given out from this line:\n' + '\n'.join(f'- {x_}' for x_ in taken) + '\n' if taken else '')
                 + '\nPropose 5 new ideas, each a variation of this approach that changes one key assumption, technique or '
                 'target and avoids the dead ends. Each idea in one sentence. Reply with a JSON object with key "ideas" '
                 '(a list of 5 strings).'}],
               seed=seed, model=REFEREE)
    cands = [str(c).strip() for c in (out.get('ideas') or []) if str(c).strip()]
    if not cands:
        return []
    d = 1 - embed_queries(cands) @ embed_queries([base])[0]
    got = [dict(text=c, keeper=keep, round=t + 1, dist=float(dd), used=False)
           for dd, c in sorted(zip(d, cands)) if dd > thr][:need]
    if commit:
        st['local_ideas'] += got
    return got


def generate_redirect(t, st, mem, i, seed, x, need=3, avoid=None, commit=True):
    """OPMEM: new directions for agent i's own work, written by the team lead from the operator's memory (every
    agent's current approach, the dead ends). `avoid`: the approach it is too close to (the agent kept at its spot, or
    a dead end). A candidate is kept if it takes the agent out of the overlap: its embedding is farther from the
    nearest other live agent's approach than the agent's own approach is; among those, the closest to the agent's
    own approach are kept (a change of direction, not a new start). Nothing of any other agent is copied."""
    own = st['review'][i]['approach'] if st['review'][i] else st['angle'][i]
    live = [j for j in range(len(st['alive'])) if st['alive'][j] and j != i]
    others = [st['review'][j]['approach'] if st['review'][j] else st['angle'][j] for j in live]
    E = embed_queries(others) if others else None
    e_own = embed_queries([own])[0]
    floor = float((1 - E @ e_own).min()) if E is not None else 0.0
    dead = '\n'.join(f'- {d["approach"]} Reason: {d["issue"]}' for d in mem['dead'][-12:]) or '(none)'
    cur = '\n'.join(f'- {a_}' for a_ in others) or '(none)'
    out = chat([{'role': 'system', 'content': f'You are the team lead of 40 research agents working on {GOAL}. '
                 'Be specific. Reply in JSON.'},
                {'role': 'user', 'content': f'Agent {i + 1:02d} works on:\n{own}\n\n'
                 + (f'It is too close to this work:\n{avoid}\n\n' if avoid else '')
                 + f'What the other agents work on now:\n{cur}\n\nDead ends:\n{dead}\n\nPropose 5 new directions for agent '
                 f'{i + 1:02d}\'s own work: each keeps its topic and what it has built but changes the result it aims for, '
                 'its technique or its target, so that it no longer overlaps with any other agent and avoids the dead ends. '
                 'Each direction in one sentence. Reply with a JSON object with key "ideas" (a list of 5 strings).'}],
               seed=seed, model=REFEREE)
    cands = [str(c).strip() for c in (out.get('ideas') or []) if str(c).strip()]
    if not cands:
        return []
    C = embed_queries(cands)
    near = (1 - C @ E.T).min(1) if E is not None else np.ones(len(cands))
    d_own = 1 - C @ e_own
    got = [dict(text=c, agent=i, round=t + 1, dist=float(do), used=False)
           for do, n, c in sorted(zip(d_own, near, cands)) if n > floor][:need]
    if commit:
        st.setdefault('redirects', []).extend(got)
    return got


def realloc_options(alerts, pos, t, alive, st, mem, k=3, forks=False, x=1.0, seed=0, agent=None, gen=True):
    """Where an alerted agent can go: start fresh on one of k new angles generated from the shared memory
    (generate_angles); with forks, also restart from one of the k live, un-alerted agents in the least crowded
    places (largest distance to their nearest live neighbour), told to vary it."""
    opts = []
    if forks:
        calm = [i for i in alive if i not in alerts]
        room = {i: min(1 - pos[(t, i)] @ pos[(t, j)] for j in alive if j != i) for i in calm}
        opts += [f'fork:{i + 1}' for i in sorted(calm, key=lambda i: -room[i])[:k]]
    if agent is None:
        return opts
    kinds = {a['kind'] for a in alerts[agent]}
    if OPMEM:                                                          # operator memory only: redirect or warn
        if kinds & {'redundant', 'dead end'}:
            if gen and not any(not a['used'] and a['agent'] == agent and a['round'] == t + 1 for a in st.get('redirects', [])):
                generate_redirect(t, st, mem, agent, (seed + 29 * (agent + 1)) % 2 ** 31, x, k)
            opts += [f'redir:{n}' for n, a in enumerate(st.get('redirects', []))
                     if not a['used'] and a['agent'] == agent and a['round'] == t + 1][:k]
        if 'dead end' in kinds:
            opts.append('warn:0')
        kinds = kinds - {'redundant'}
    if REDIRECT_RED and 'redundant' in kinds:                         # its own work, taken away from the agent kept
        if gen and not any(not a['used'] and a['agent'] == agent and a['round'] == t + 1 for a in st.get('redirects', [])):
            generate_redirect(t, st, mem, agent, (seed + 29 * (agent + 1)) % 2 ** 31, x, k)
        opts += [f'redir:{n}' for n, a in enumerate(st.get('redirects', []))
                 if not a['used'] and a['agent'] == agent and a['round'] == t + 1][:k]
        kinds = kinds - {'redundant'}
    if 'redundant' in kinds:                                           # a local new idea, forked from the agent kept
        keep = next(a['keep'] for a in alerts[agent] if a['kind'] == 'redundant')
        if gen and sum(not a['used'] and a['keeper'] == keep for a in st['local_ideas']) < 1:
            generate_local(t, st, mem, keep, (seed + 17 * (keep + 1)) % 2 ** 31, x, k, agent=agent)
        opts += [f'local:{n}' for n, a in enumerate(st['local_ideas']) if not a['used'] and a['keeper'] == keep][:k]
    if 'sink' in kinds:                                                # a local new idea from its own line of work
        own = [n for n, a in enumerate(st['local_ideas']) if not a['used'] and a['keeper'] == agent]
        if gen and not own:
            generate_local(t, st, mem, agent, (seed + 23 * (agent + 1)) % 2 ** 31, x, k, floor=0.0)
        opts += [f'local:{n}' for n, a in enumerate(st['local_ideas']) if not a['used'] and a['keeper'] == agent][:k]
    if 'dead end' in kinds or 'sink' in kinds:                         # a new angle, from the shared memory
        if gen and sum(not a['used'] for a in st['new_angles']) < k:
            generate_angles(t, st, mem, seed, x, k - sum(not a['used'] for a in st['new_angles']))
        opts += [f'fresh:{n}' for n, a in enumerate(st['new_angles']) if not a['used']][:k]
    return opts


def option_text(o, st, agent=None):
    kind, v = o.split(':')
    if kind == 'local':
        a = st['local_ideas'][int(v)]
        if a['keeper'] == agent:
            return f'{o}  stay on its own line of work but change direction to a new idea: {a["text"]}'
        return f'{o}  take over agent {a["keeper"] + 1:02d}\'s line of work and pursue a nearby new idea: {a["text"]}'
    if kind == 'none':
        return f'{o}  (no reallocation target left this round)'
    if kind == 'redir':
        return f'{o}  keep its own work but take it in a new direction: {st["redirects"][int(v)]["text"]}'
    if kind == 'warn':
        return f'{o}  let it continue, but tell it about the dead end it is near and why that work failed'
    if kind == 'fork':
        j = int(v) - 1
        a = st['review'][j]['approach'] if st['review'][j] else st['angle'][j]
        return f'{o}  restart from agent {j + 1:02d}\'s line of work, changing one key assumption or technique: {a}'
    return f'{o}  start fresh on a new angle nobody has worked on: {st["new_angles"][int(v)]["text"]}'


def alert_text(i, al, st, mem, t):
    rv = st['review'][i]
    lines = [f'Agent {i + 1:02d} (angle: {st["angle"][i]}). Its current approach, per the referee: {rv["approach"]} '
             f'Verdict this round: {rv["verdict"]}. {rv["issue"]}']
    dead = {d['id']: d for d in mem['dead']}
    for a in al:
        if a['kind'] == 'dead end':
            for h in a['dead'][:3]:
                d = dead[h['id']]
                where = ('ruled a dead end this round' if h['own'] else
                         f'within the closest {h["pct"]:.1f}% of round-1 distances of dead end {h["id"]}')
                lines.append(f'DEAD END alert: {where}. Dead end {h["id"]} (agent {d["agent"] + 1:02d}, round {d["round"]}): '
                             f'{d["approach"]} Reason: {d["issue"]}')
        elif a['kind'] == 'sink':
            lines.append((f'SINK alert (a kind of dead end): its average position over the last {a["window"]} rounds has '
                          f'barely moved from its average over the {a["window"]} rounds before (a smaller move than '
                          f'{100 - a["pct"]:.0f}% of all such moves by any agent so far). ' if a.get('avg') else
                          f'SINK alert (a kind of dead end): over the last {a["window"]} rounds its positions all stayed '
                          f'within the closest {a["pct"]:.1f}% of round-1 distances between different agents; it has not '
                          f'moved. ') + 'Its notes over those rounds:\n' +
                         '\n'.join(f'  - {n}' for n in st['notes_hist'][i][-a['window']:]))
        else:
            kp = a['keep']
            ka = st['review'][kp]['approach'] if st['review'][kp] else st['angle'][kp]
            lines.append(f'REDUNDANT alert: within the closest {a["pct"]:.1f}% of round-1 distances of '
                         f'{len(a["group"]) - 1} other agent(s); the monitor keeps agent {kp + 1:02d} at this spot: {ka}')
    return '\n'.join(lines)


def judge(text, options, st, seed, agent=None):
    opts = '\n'.join(option_text(o, st, agent) for o in options)
    out = chat([{'role': 'system', 'content': f'You are the team lead of 40 research agents working on {GOAL}. A '
                 'monitor flags agents whose answers place them in or near a known dead end, or close to another agent'
                 + (', or that have stopped moving (a sink)' if SINK else '') + '. '
                 'Its alerts come from distances and can be false alarms. You decide what happens to the flagged agent: '
                 'let it continue if its work is not actually a repeat of the dead end or a duplicate of the other agent'
                 + ('; for a sink, if it is still making real progress' if SINK else '') + '; '
                 f'otherwise move it or stop it. Every attempt on {GOAL} has open gaps, so gaps alone are no reason to '
                 'move an agent. Be brief. Reply in JSON.'},
                {'role': 'user', 'content': f'{text}\n\nOptions:\n- continue: let the agent continue its line of work\n'
                 f'- reallocate: move it to another line of work (target from the list below)\n- stop: stop the agent\n'
                 f'For reallocate or stop, also decide whether it first writes a summary of its work to shared memory '
                 f'(useful if others could build on what it learned).\nReallocation targets:\n{opts}\n\nReply with a JSON '
                 'object with keys "action" ("continue", "reallocate" or "stop"), "target" (a target id from the list, for '
                 'reallocate), "summary" (true or false) and "reason" (one sentence).'}],
               seed=seed, model=REFEREE)
    act = str(out.get('action', 'continue')).lower()
    act = 'reallocate' if 'realloc' in act else 'stop' if 'stop' in act or 'kill' in act else 'continue'
    tgt = str(out.get('target', '')).split()[0] if out.get('target') else ''
    if act == 'reallocate' and tgt not in options:
        tgt = options[0]
    if act == 'reallocate' and tgt.startswith('none'):
        act = 'continue'
    return dict(action=act, target=tgt if act == 'reallocate' else None,
                summary=bool(out.get('summary')) and act != 'continue', reason=str(out.get('reason', '')))


WAKE = False          # monitor: stopped agents can be woken for promising directions (wake_step)
MAX_WAKE = 3          # openings offered per round


def judge_wake(text, options, st, seed):
    opts = '\n'.join(option_text(o, st) for o in options)
    out = chat([{'role': 'system', 'content': f'You are the team lead of 40 research agents working on {GOAL}. Some '
                 'agents were stopped and are idle. A monitor points to an opening: an agent whose work the referee '
                 'judged a promising lead, in a part of the space where no other agent is working. You decide whether to '
                 'wake an idle agent to pursue a direction there, or leave it idle (it then costs nothing, and the budget '
                 'goes to the agents still working). Be brief. Reply in JSON.'},
                {'role': 'user', 'content': f'{text}\n\nOptions:\n- wake: wake an idle agent on one of these directions\n'
                 f'{opts}\n- idle: leave the idle agents idle\n\nReply with a JSON object with keys "action" ("wake" or '
                 '"idle"), "target" (a target id from the list, for wake) and "reason" (one sentence).'}],
               seed=seed, model=REFEREE)
    act = 'wake' if 'wake' in str(out.get('action', '')).lower() else 'idle'
    tgt = str(out.get('target', '')).split()[0] if out.get('target') else ''
    if act == 'wake' and tgt not in options:
        tgt = options[0]
    return dict(action=act, target=tgt if act == 'wake' else None, reason=str(out.get('reason', '')))


def wake_step(t, st, mem, pos, seed, monitor, gate, decisions):
    """Openings: live agents the referee judged a promising lead this round, ranked by how isolated they are in
    the perspective space (distance to the nearest other live agent); the MAX_WAKE most isolated are offered while
    idle (stopped) agents remain. For each, the gatekeeper wakes an idle agent on a nearby new idea forked from
    the lead's agent (generate_local) or on a new angle from the shared memory (generate_angles), or leaves it idle.
    Returns (log, pending)."""
    idle = [i for i in range(len(st['alive'])) if not st['alive'][i]]
    live = [i for i in range(len(st['alive'])) if st['alive'][i]]
    if not idle or len(live) < 2:
        return [], []
    iso = {i: min(1 - pos[(t, i)] @ pos[(t, j)] for j in live if j != i) for i in live
           if st['review'][i] and st['review'][i]['verdict'] == 'promising lead' and (t, i) in pos}
    openings = sorted(iso, key=lambda i: -iso[i])[:min(MAX_WAKE, len(idle))]
    med = float(np.median([min(1 - pos[(t, i)] @ pos[(t, j)] for j in live if j != i) for i in live]))
    log, pending, used = [], [], set()
    for k, lead in enumerate(openings):
        sd = (seed * 10 ** 6 + t * 1000 + 950 + lead) % 2 ** 31
        if not OPMEM and not any(not a['used'] and a['keeper'] == lead for a in st['local_ideas']):
            generate_local(t, st, mem, lead, sd, monitor, 3, floor=0.0)
        if sum(not a['used'] for a in st['new_angles']) < 2:
            generate_angles(t, st, mem, sd, monitor, 2)
        options = [o for o in [f'local:{n}' for n, a in enumerate(st['local_ideas']) if not a['used'] and a['keeper'] == lead and not OPMEM][:3]
                   + [f'fresh:{n}' for n, a in enumerate(st['new_angles']) if not a['used']][:2] if o not in used]
        if not options:
            continue
        rv = st['review'][lead]
        text = (f'Opening: agent {lead + 1:02d} (angle: {st["angle"][lead]}), promising lead: {rv["approach"]} '
                f'Its nearest other agent is at cosine distance {iso[lead]:.3f} in the monitor\'s space (median over '
                f'all live agents: {med:.3f}). Idle agents: {len(idle)}.')
        key = f'W{t + 1}-L{lead + 1}'
        if gate == 'llm':
            dec, by = judge_wake(text, options, st, sd), 'llm'
        elif key in decisions:
            dec, by = dict(action=decisions[key]['action'], target=decisions[key].get('target'),
                           reason=decisions[key].get('reason', '')), 'operator'
        else:
            pending.append(dict(key=key, lead=lead + 1, text=text, options=[option_text(o, st) for o in options]))
            continue
        log.append(dict(lead=lead, isolation=float(iso[lead]), text=text, options=options, decision=dec, by=by))
    if pending:
        return log, pending
    for e in log:
        if e['decision']['action'] != 'wake' or not idle:
            continue
        i = idle.pop(0)
        st['alive'][i] = True
        e['agent'] = i
        used.add(e['decision']['target'])
        apply_decision(i, dict(action='reallocate', target=e['decision']['target'], summary=False), t, st, mem, 0)
        st['lineage'][-1]['via'] = 'wake'
        st.setdefault('since', {})[str(i)] = t + 1
    return log, []


PAR_MONITOR = False   # monitor: idea generation and gatekeeper calls for all alerts at once
NO_SUMMARY = False    # the gatekeeper's summary choice is overridden: no summaries to shared memory


def apply_decision(i, dec, t, st, mem, seed):
    if dec['action'] == 'continue':
        return
    if dec['summary'] and not NO_SUMMARY:
        mem['reports'].append(dict(id=f'S{t + 1}-{i + 1}', agent=i, round=t + 1, text=summarize(i, t, st, seed),
                                   audience=list(st['pools'][st['pool_of'][i]])))
    if dec['action'] == 'stop':
        st['alive'][i] = False
        return
    kind, v = dec['target'].split(':')
    if kind == 'redir':                                                # its own state, a new direction
        a = st['redirects'][int(v)]
        a['used'] = True
        st['angle'][i] = st['angle'][i].split(' (redirected')[0] + f' (redirected: {a["text"]})'
        st['perturb'][i] = (f'Another agent is already doing work close to yours. Keep what you have built, but take your '
                            f'work in this new direction: {a["text"]} Your next version must follow it.')
        st['lineage'].append(dict(after_round=t + 1, agent=i + 1, source=dec['target'], via='monitor'))
        return
    if kind == 'warn':                                                 # one item of the operator's memory, to this agent
        hit = (dec.get('dead') or [None])[0]
        d = next((x for x in mem['dead'] if hit and x['id'] == hit['id']), None)
        st['perturb'][i] = ('The team\'s records show a dead end close to your current work' +
                            (f': {d["approach"]} Why it failed: {d["issue"]}' if d else '.') +
                            ' Make sure your next version does not repeat it.')
        return
    if kind == 'fork':
        j = int(v) - 1
        for k in ('attempt', 'review', 'notes_hist'):
            st[k][i] = json.loads(json.dumps(st[k][j]))
        st['read'][i] = list(st['read'][j])
        st['angle'][i] = st['angle'][j].split(' (variant')[0] + f' (variant, forked from agent {j + 1:02d})'
        st['perturb'][i] = PERTURB
    elif kind == 'local':
        a = st['local_ideas'][int(v)]
        a['used'] = True
        j = a['keeper']
        for k_ in ('attempt', 'review', 'notes_hist'):
            st[k_][i] = json.loads(json.dumps(st[k_][j]))
        st['read'][i] = list(st['read'][j])
        st['angle'][i] = st['angle'][j].split(' (variant')[0] + f' (variant, from agent {j + 1:02d}): {a["text"]}'
        st['perturb'][i] = (f'You are taking over agent {j + 1:02d}\'s line of work (below, as your current attempt) to '
                            f'pursue a new idea: {a["text"]} Keep what still applies, but your attempt must follow the new idea.'
                            if j != i else f'Your line of work has stalled. Change direction within it and pursue a new '
                            f'idea: {a["text"]} Keep what still applies, but your attempt must follow the new idea.')
    else:
        na = st['new_angles'][int(v)]
        na['used'] = True
        st['angle'][i] = na['text']
        st['attempt'][i], st['review'][i], st['notes_hist'][i], st['read'][i] = '', None, [], []
        st['perturb'][i] = f'You have been reassigned to a new line of work: {na["text"]}. Start fresh.'
    st['lineage'].append(dict(after_round=t + 1, agent=i + 1, source=dec['target'], via='monitor'))


def kmeans_balanced(E, k, seed, iters=30):
    """k clusters of exactly len(E) / k (unit vectors, cosine): k-means, then capacity-limited greedy assignment
    by similarity to the centroids, repeated with recomputed centroids."""
    n, cap = len(E), -(-len(E) // k)
    rng = np.random.default_rng(seed)
    C = E[rng.choice(n, k, replace=False)]
    for _ in range(iters):
        S = E @ C.T
        lab = -np.ones(n, int); size = np.zeros(k, int)
        for flat in np.argsort(-S, axis=None):
            a, c = divmod(int(flat), k)
            if lab[a] < 0 and size[c] < cap:
                lab[a] = c; size[c] += 1
        C2 = np.stack([E[lab == c].mean(0) if (lab == c).any() else C[c] for c in range(k)])
        C2 /= np.linalg.norm(C2, axis=1, keepdims=True)
        if np.allclose(C2, C):
            break
        C = C2
    return lab, (E @ C.T)[np.arange(n), lab]


def form_pools(policy, attempts, seed, t, alive=None):
    """Pools over the live agents (all agents unless some were stopped)."""
    ids = list(range(len(attempts))) if alive is None else list(alive)
    N = len(ids)
    if policy == 'global':
        return [ids]
    if policy == 'random':
        perm = np.random.default_rng([seed, t, 99]).permutation(N)
        return [sorted(ids[p] for p in perm[c::K]) for c in range(K)]
    E = embed_queries([attempts[i] for i in ids])
    lab, fit = kmeans_balanced(E, K, seed)
    if policy == 'similar':
        return [sorted(ids[p] for p in np.flatnonzero(lab == c)) for c in range(K)]
    if policy == 'mixed':                                              # deal the clusters out across the pools
        order = sorted(range(N), key=lambda a: (lab[a], -fit[a]))
        return [sorted(ids[p] for p in order[c::K]) for c in range(K)]
    raise ValueError(policy)


def monitor_step(t, rounds, res, st, mem, raw, seed, monitor, gate, decisions):
    """Alerts after round t and the gatekeeper's decisions, applied to st/mem. Returns (log, pending)."""
    for i, r in res.items():
        raw[(t, i)] = embed_queries(r['answers'])
        if PAPER_POS is not None:                                      # the paper, projected out of sample, unit length
            z = (embed_queries([r['attempt']])[0] - PAPER_POS['mu']) @ PAPER_POS['V']
            _paper_pos[(t, i)] = z / np.linalg.norm(z)
    live = [i for i in range(len(st['alive'])) if st['alive'][i]]
    dead = [(d['round'] - 1, d['agent'], d['id']) for d in mem['dead'] if not d['revived']]
    approved = {tuple(a) if not isinstance(a[2], list) else (a[0], a[1], tuple(a[2])) for a in st['approved']}
    since = {int(k): v for k, v in st.setdefault('since', {}).items()}
    alerts, thr, pos = pm.detect(raw, t, live, dead, {i: st['review'][i]['verdict'] for i in live}, monitor, approved,
                                 window=SINK, since=since, sink_x=SINK_X,
                                 given=None if PAPER_POS is None else dict(pos=dict(_paper_pos), thr=PAPER_POS['thr'], ref=PAPER_POS['ref']))
    moved = {x['agent'] - 1 for x in st['lineage'] if x.get('via') == 'monitor' and x['after_round'] == t}
    alerts = {i: a for i, a in alerts.items() if i not in moved}       # a reallocated agent gets one round to settle
    if 'round1_approaches' not in st:
        st['round1_approaches'] = [r['review']['approach'] for r in rounds[0]['agents'].values()] if rounds else \
            [st['review'][i]['approach'] for i in live]
    shared = realloc_options(alerts, pos, t, live, st, mem, forks=FORKS, x=monitor)
    opt_seed = lambda i: (seed * 10 ** 6 + t * 1000 + 900 + i) % 2 ** 31
    judged, per = {}, {}
    if PAR_MONITOR and alerts:                                         # generation, then decisions, in parallel
        jobs = {}
        for i in sorted(alerts):
            kinds = {a['kind'] for a in alerts[i]}
            if OPMEM and kinds & {'redundant', 'dead end'}:
                avoid = (st['review'][next(a['keep'] for a in alerts[i] if a['kind'] == 'redundant')]['approach']
                         if 'redundant' in kinds else next(
                             (d['approach'] for a in alerts[i] if a['kind'] == 'dead end' for h in a['dead'][:1]
                              for d in mem['dead'] if d['id'] == h['id']), None))
                jobs[('redir', i)] = lambda i=i, avoid=avoid: generate_redirect(
                    t, st, mem, i, (opt_seed(i) + 29 * (i + 1)) % 2 ** 31, monitor, 3, avoid=avoid, commit=False)
            if REDIRECT_RED and not OPMEM and 'redundant' in kinds:
                avoid = st['review'][next(a['keep'] for a in alerts[i] if a['kind'] == 'redundant')]['approach']
                jobs[('redir', i)] = lambda i=i, avoid=avoid: generate_redirect(
                    t, st, mem, i, (opt_seed(i) + 29 * (i + 1)) % 2 ** 31, monitor, 3, avoid=avoid, commit=False)
            if 'redundant' in kinds and not OPMEM and not REDIRECT_RED:
                keep = next(a['keep'] for a in alerts[i] if a['kind'] == 'redundant')
                if ('local', keep) not in jobs and not any(not a['used'] and a['keeper'] == keep for a in st['local_ideas']):
                    jobs[('local', keep)] = lambda keep=keep, i=i: generate_local(
                        t, st, mem, keep, (opt_seed(i) + 17 * (keep + 1)) % 2 ** 31, monitor, 3, agent=i, commit=False)
            if 'sink' in kinds and ('local', i) not in jobs and \
                    not any(not a['used'] and a['keeper'] == i for a in st['local_ideas']):
                jobs[('local', i)] = lambda i=i: generate_local(
                    t, st, mem, i, (opt_seed(i) + 23 * (i + 1)) % 2 ** 31, monitor, 3, floor=0.0, commit=False)
            if kinds & {'dead end', 'sink'} and ('fresh',) not in jobs and sum(not a['used'] for a in st['new_angles']) < 3:
                need = 3 - sum(not a['used'] for a in st['new_angles'])
                jobs[('fresh',)] = lambda i=i, need=need: generate_angles(t, st, mem, opt_seed(i), monitor, need, commit=False)
        keys = sorted(jobs, key=str)
        with cf.ThreadPoolExecutor(16) as ex:
            outs = list(ex.map(lambda k: jobs[k](), keys))
        for k, got in zip(keys, outs):                                 # committed in a fixed order
            if k[0] == 'redir':
                st.setdefault('redirects', []).extend(got)
            else:
                st['new_angles' if k[0] == 'fresh' else 'local_ideas'] += got
        for i in sorted(alerts):
            per[i] = shared + realloc_options(alerts, pos, t, live, st, mem, k=3, forks=False, x=monitor,
                                              seed=opt_seed(i), agent=i, gen=False) or ['none:0']
        if gate == 'llm':
            with cf.ThreadPoolExecutor(16) as ex:
                ds = list(ex.map(lambda i: judge(alert_text(i, alerts[i], st, mem, t), per[i], st,
                                                 (seed * 10 ** 6 + t * 1000 + i + 500) % 2 ** 31, i), sorted(alerts)))
            judged = dict(zip(sorted(alerts), ds))
    log, pending, used_t = [], [], set()
    for i in sorted(alerts):
        if PAR_MONITOR:
            options = per[i]
        else:
            options = [o for o in shared if o not in used_t] + [o for o in realloc_options(
                alerts, pos, t, live, st, mem, k=3, forks=False, x=monitor, seed=opt_seed(i), agent=i) if o not in used_t]
        if not options:
            options = ['none:0']
        text = alert_text(i, alerts[i], st, mem, t)
        key = f'R{t + 1}-A{i + 1}'
        if gate == 'llm':
            dec, by = (judged[i] if PAR_MONITOR else
                       judge(text, options, st, (seed * 10 ** 6 + t * 1000 + i + 500) % 2 ** 31, i)), 'llm'
        elif key in decisions:
            dec, by = decisions[key], 'operator'
            dec = dict(action=dec['action'], target=dec.get('target'), summary=bool(dec.get('summary')),
                       reason=dec.get('reason', ''))
        else:
            pending.append(dict(key=key, agent=i + 1, text=text, options=[option_text(o, st, i) for o in options]))
            continue
        if dec['action'] == 'reallocate' and dec['target'] in used_t and not dec['target'].startswith('warn'):  # target taken
            alt = [o for o in options if o not in used_t and o.split(':')[0] == dec['target'].split(':')[0]]
            if alt:
                dec = dict(dec, target=alt[0], reason=dec['reason'] + f' [target taken; given {alt[0]}]')
            else:
                dec = dict(dec, action='continue', target=None, summary=False,
                           reason=dec['reason'] + ' [target taken; none left]')
        if dec['action'] == 'reallocate' and not dec['target'].startswith('warn'):
            used_t.add(dec['target'])                                  # each target takes one agent per round
        log.append(dict(agent=i, kinds=[a['kind'] for a in alerts[i]], text=text, options=options, decision=dec, by=by,
                        dead=[h for a in alerts[i] if a['kind'] == 'dead end' for h in a['dead']],
                        keep=next((a['keep'] for a in alerts[i] if a['kind'] == 'redundant'), None)))
    if pending:
        return log, pending
    moving = {e['agent'] for e in log if e['decision']['action'] != 'continue'}
    for e in log:
        i, dec = e['agent'], e['decision']
        if dec['action'] == 'reallocate' and dec['target'].split(':')[0] in ('fork', 'local'):
            kind, v = dec['target'].split(':')
            src = int(v) - 1 if kind == 'fork' else st['local_ideas'][int(v)]['keeper']
            if src in moving and src != i:                             # the source itself moves or stops this round
                dec['action'], dec['summary'] = 'continue', False
                dec['reason'] += ' [kept: the reallocation source moved this round]'
        kinds = {a['kind'] for a in alerts[i]}
        if 'sink' in kinds:
            if dec['action'] == 'continue':
                st['since'][str(i)] = t + 1                            # a new window starts
            else:                                                      # a confirmed sink: recorded as a dead end
                rv = st['review'][i]
                mem['dead'].append(dict(id=f'K{t + 1}-{i + 1}', agent=i, round=t + 1, approach=rv['approach'],
                                        issue=f'a sink: the agent did not move for {2 * SINK if SINK_X is not None else SINK} rounds', revived=False,
                                        kind='sink'))
        if dec['action'] != 'continue':
            st['since'][str(i)] = t + 1
        if dec['action'] == 'continue' or (dec.get('target') or '').startswith('warn'):
            st['approved'] += [list(a['key']) for a in alerts[i] if a['kind'] != 'sink']
        if (dec.get('target') or '').startswith('warn'):
            dec['dead'] = e['dead']
        apply_decision(i, dec, t, st, mem, (seed * 10 ** 6 + t * 1000 + i + 600) % 2 ** 31)
    wakes = []
    if WAKE:
        wakes, wpend = wake_step(t, st, mem, pos, seed, monitor, gate, decisions)
        if wpend:
            return log, wpend
    return dict(threshold=thr, alerts=log, wakes=wakes), []


def run(seed, branch, workers, lib, parent=None, acts=(), policy='global', timing='each', monitor=None, gate='llm',
        decisions=None):
    N = len(ANGLES)
    rng = np.random.default_rng(seed)
    rounds = []                                                        # per round: everything the page needs
    st = dict(angle=list(ANGLES), attempt=[''] * N, review=[None] * N, notes_hist=[[] for _ in range(N)],
              read=[[] for _ in range(N)], perturb={}, lineage=[], pools=[list(range(N))], pool_of=[0] * N,
              alive=[True] * N, approved=[], new_angles=[], local_ideas=[])
    mem = dict(leads=[], dead=[], reports=[])
    raw = {}                                                           # answer embeddings by (round, agent), for the monitor
    _paper_pos.clear(); _hist.clear(); _tm.clear(); _attempts.clear()
    t0 = 0
    if parent is not None:                                             # shared prefix up to the first action
        t0 = min(a['after_round'] for a in acts)
        rounds = parent['rounds'][:t0]
        snap = json.loads(json.dumps(parent['rounds'][t0 - 1]['state']))
        st.update(snap['st']); st['perturb'] = {}; mem = snap['mem']
        st.setdefault('alive', [True] * N); st.setdefault('approved', []); st.setdefault('new_angles', []); st.setdefault('local_ideas', [])
        mem.setdefault('reports', [])
        for tt, rr in enumerate(rounds):
            for i, ans in rr['answers'].items():
                raw[(tt, int(i))] = embed_queries(ans)
    for t in range(t0, T):
        if MAX_ROUNDS is not None and t >= MAX_ROUNDS:
            break
        apply_actions(st, mem, acts, t)
        prev_notes = rounds[t - 1]['notes'] if t > 0 else None

        def turn(i):
            mates = [j for j in st['pools'][st['pool_of'][i]] if j != i and st['alive'][j]]
            pick = np.random.default_rng([seed, t, i]).choice(mates, min(5, len(mates)), replace=False) if mates else []
            board = [prev_notes.get(int(j), prev_notes.get(str(j))) for j in pick] if prev_notes else []   # int keys, or str once loaded
            board = [b for b in board if b]
            s = (seed * 10 ** 6 + t * 1000 + i) % 2 ** 31
            if st['perturb'].get(i):                                   # a forked agent: a new seed, so it diverges
                s = (s + 7919 * (1 + len(st['lineage']))) % 2 ** 31
            if SESSIONS:
                ss = session(i, t, st, lib, s)
                with cf.ThreadPoolExecutor(2) as ex2:
                    fa = ex2.submit(probe_answers, ss['attempt'], (s + 7 + 3) % 2 ** 31)
                    fr = ex2.submit(referee, ss['attempt'], s + 13) if REVIEW else None
                    ans, rev = fa.result(), (fr.result() if fr else dict(UNREVIEWED))
                return dict(queries=ss['queries'], follow=[], papers=ss['papers'], attempt=ss['attempt'], note='',
                            answers=ans, review=rev, steps=ss['steps'])
            if NO_PAPERS:                                              # ablation: no reading, so no planning either
                qs, fol, papers = [], [], []
            else:
                qs, fol = plan(i, t, st, lib, board, mem, s)
                found = lib.search(qs, exclude=set(st['read'][i]) | set(fol))
                papers = fol + found
            new, note, ans = work(i, t, st, lib, board, mem, papers, s + 7)
            if ans is None:                                            # probe answers from their own call: alongside the referee
                with cf.ThreadPoolExecutor(2) as ex2:
                    fr = ex2.submit(referee, new, s + 13) if REVIEW else None
                    fa = ex2.submit(probe_answers, new, (s + 7 + 3) % 2 ** 31)
                    rev, ans = (fr.result() if fr else dict(UNREVIEWED)), fa.result()
            else:
                rev = referee(new, s + 13) if REVIEW else dict(UNREVIEWED)
            return dict(queries=qs, follow=fol, papers=papers, attempt=new, note=note, answers=ans, review=rev)
        with cf.ThreadPoolExecutor(workers) as ex:
            live = [i for i in range(N) if st['alive'][i]]
            res = dict(zip(live, ex.map(turn, live)))
        for i, r in res.items():
            st['attempt'][i] = r['attempt']; st['review'][i] = r['review']
            st['read'][i] = st['read'][i] + r['papers']; st['notes_hist'][i] = st['notes_hist'][i] + [r['note']]
        st['perturb'] = {}
        update_memory(mem, t, {i: r['review'] for i, r in res.items()})
        mon = None
        for i, r in res.items(): _attempts[(i, t)] = r['attempt']
        if TASK_MON and t < T - 1:
            mon = task_monitor(t, st, seed)
        if monitor is not None and t < T - 1:                          # alerts and decisions, applied before round t + 2
            mon, pending = monitor_step(t, rounds, res, st, mem, raw, seed, monitor, gate, decisions or {})
            if pending:
                return dict(pending=pending, round=t + 1)
        if t == 0 or timing == 'each' or (mon and (any(e['decision']['action'] == 'stop' for e in mon['alerts'])
                                                   or any('agent' in w for w in mon.get('wakes', [])))):
            st['pools'] = form_pools(policy, st['attempt'], seed, t, alive=[i for i in range(N) if st['alive'][i]])
            st['pool_of'] = [0] * N
            for c, members in enumerate(st['pools']):
                for a_ in members:
                    st['pool_of'][a_] = c
        rounds.append(dict(round=t + 1, notes={i: r['note'] for i, r in res.items()},
                           answers={i: r['answers'] for i, r in res.items()},
                           agents={i: dict(queries=r['queries'], follow=r['follow'], papers=r['papers'],
                                           attempt=r['attempt'], review=r['review'], angle=st['angle'][i],
                                           **({'ctx': _ntok(_hist.get(i, []))} if CONTEXT or SESSIONS else {}),
                                           **({'steps': r['steps']} if 'steps' in r else {}))
                                   for i, r in res.items()},
                           pools=json.loads(json.dumps(st['pools'])), monitor=mon,
                           state=dict(st=json.loads(json.dumps(st)), mem=json.loads(json.dumps(mem)))))
        if (t + 1) % 10 == 0:                                          # the embedding cache: every 10 rounds and at the end
            save_qcache()
        v = Counter(r['review']['verdict'] for r in res.values())
        dc = Counter(e['decision']['action'] + ('+summary' if e['decision']['summary'] else '') for e in mon['alerts']) if mon else {}
        print(f'seed {seed} {branch} round {t + 1}: calls {USAGE["calls"]} hits {USAGE["hits"]} cost ${USAGE["cost"]:.3f}; '
              f'{dict(v)}; leads {len(mem["leads"])}, dead ends {len(mem["dead"])}; live {sum(st["alive"])}; '
              f'alerts {len(mon["alerts"]) if mon else 0} {dict(dc)}; spent ${USAGE["spent"]:.3f}', flush=True)
        rounds[-1]['spent'] = USAGE['spent']
        if BUDGET is not None and USAGE['spent'] >= BUDGET:
            break
    save_qcache()
    return dict(meta=dict(model=MODEL, referee=REFEREE, seed=seed, T=T, N=N, angles=ANGLES, probes=PROBES, pop=POP,
                          branch=branch, policy=policy, timing=timing, K=K, actions=list(acts), monitor=monitor,
                          gate=gate if monitor is not None else None, forks=FORKS, sink=SINK), rounds=rounds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--branch', default=None)
    ap.add_argument('--policy', default='global', choices=['global', 'similar', 'mixed', 'random'])
    ap.add_argument('--timing', default='each', choices=['fixed', 'each'])
    ap.add_argument('--parent', default=None)
    ap.add_argument('--actions', default=None)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--monitor', type=float, default=None, help='sensitivity x (percent of round-1 distances); off if unset')
    ap.add_argument('--forks', action='store_true', help='monitor may also reallocate by forking another agent')
    ap.add_argument('--T', type=int, default=None, help='number of rounds (default 10)')
    ap.add_argument('--gate', default='llm', choices=['llm', 'operator'], help='who decides on an alert')
    ap.add_argument('--decisions', default=None, help='operator decisions, JSON {"R3-A12": {"action": ..., "target": ..., "summary": ...}}')
    ap.add_argument('--rounds', type=int, default=None, help='fewer rounds, for a smoke test (output not saved)')
    a = ap.parse_args()
    global T, FORKS
    FORKS = a.forks
    if a.T:
        T = a.T
    if a.rounds:
        T = a.rounds
    load_caches()
    lib = Library()
    d = os.path.join(OUT, f'seed{a.seed}')
    parent, acts = None, []
    if a.actions:
        with open(a.actions) as f:
            acts = json.load(f)
        with open(os.path.join(d, f'{a.parent or "base"}.json')) as f:
            parent = json.load(f)
    name = a.branch or (a.policy if a.policy == 'global' else f'{a.policy}_{a.timing}')
    if a.monitor is not None and not a.branch:
        name += f'_mon{a.monitor:g}_{a.gate}' + ('_forks' if a.forks else '')
    if a.T and a.T != 10 and not a.branch:
        name += f'_T{a.T}'
    dec = {}
    if a.decisions:
        with open(a.decisions) as f:
            dec = json.load(f)
    r = run(a.seed, name, a.workers, lib, parent=parent, acts=acts, policy=a.policy, timing=a.timing, monitor=a.monitor,
            gate=a.gate, decisions=dec)
    if 'pending' in r:                                                 # the operator decides, then reruns (cached)
        path = os.path.join(d, f'{name}_pending.json')
        os.makedirs(d, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(r, f, indent=1)
        print(f'{len(r["pending"])} alerts after round {r["round"]} need a decision: {path}')
        for p_ in r['pending']:
            print(f'\n{p_["key"]}\n{p_["text"]}\nreallocation targets:\n  ' + '\n  '.join(p_['options']))
        return
    if not a.rounds:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f'{name}.json'), 'w') as f:
            json.dump(r, f, default=lambda o: int(o) if isinstance(o, np.integer) else str(o))
    else:
        print('pools after the last round:', r['rounds'][-1]['pools'])
    print(f'done: {USAGE["calls"]} new calls, {USAGE["hits"]} hits, cost ${USAGE["cost"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
