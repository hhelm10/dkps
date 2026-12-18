"""Cache-only replay of a recorded complexity swarm (template 1's fixture), emitting swint events and edges.

The recorded run is re-executed by cc_run.py / pnp_run.py exactly as recorded, with every model and embedding call
answered from the run's own request-hash caches. The API client is disabled, so a cache miss stops the replay
instead of making a paid call, and nothing is written to the run's caches or outputs. Hooks around the swarm's
functions act as the v1 broker: they emit one event per operation (model call, library search and read, submitted
paper, judge verdict, probe answers, monitor alert, gate decision, intervention) and an edge for every delivery
from one participant to another (review to agent, operator message to agent, state copied from one agent to another).
At the end the replayed run is checked against the recording (every agent's paper in every round), and the metered
spend (catalogue prices: templates/catalog_prices.json) against the recorded spend.

Times are virtual: the recording has no wall clock per call, so round t starts at T0 + t * ROUND seconds and each
phase of a round has a fixed offset. Event ids are ULIDs derived from those times and a hash of the event's identity,
so replaying twice gives the same ids (ingest is idempotent).

Output (data/derived/swarm/swint_replay/<run id>/):
  events.jsonl       every event, in time order (the draft format: swint event kinds; edges as {"edge": ...} lines)
  batches/*.json     POST bodies for /v1/ingest; --compat keeps only what the current server accepts (edges dropped,
                     their information kept in the events' refs); default also writes the draft `edges` with targets
  summary.json       counts, spend check, reproduction check

    python swarm/swint_replay.py [--fixture templates/research_cc/fixture_seed10.json] [--compat] [--rounds N]
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import types

import numpy as np
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CROCKFORD = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'
T0 = datetime(2026, 12, 7, 0, 0, tzinfo=timezone.utc)
ROUND = 60.0
PHASE = dict(start=0.0, review_in=0.5, plan=1.0, search=5.0, read=6.0, work=20.0, output=25.0, judge=30.0, probe=32.0,
             monitor=50.0, gate=53.0, command=56.0, metric=59.0)
MAX_EVENTS, MAX_BYTES = 2000, 3_500_000                                  # server: 2,000 events and 4 MB per batch


def ulid(ts, key):
    ms = int(ts.timestamp() * 1000)
    r = int(hashlib.sha1(key.encode()).hexdigest(), 16) & ((1 << 80) - 1)
    n = (ms << 80) | r
    return ''.join(CROCKFORD[(n >> (5 * i)) & 31] for i in range(25, -1, -1))


class CacheMiss(RuntimeError):
    pass


class Emitter:
    def __init__(self, run_id):
        self.run_id, self.events, self.edges, self.lock, self.n = run_id, [], [], threading.Lock(), Counter()

    def at(self, t, phase, sub=0.0):
        return T0 + timedelta(seconds=t * ROUND + PHASE[phase] + sub)

    def event(self, t, phase, kind, agent, payload, sub=0.0, refs=None, parent=None):
        ts = self.at(t, phase, sub)
        with self.lock:
            k = (t, phase, kind, agent); self.n[k] += 1
            eid = ulid(ts, f'{self.run_id}|{t}|{phase}|{kind}|{agent}|{self.n[k]}|{json.dumps(payload, sort_keys=True, default=str)[:2000]}')
            self.events.append(dict(id=eid, ts=ts.isoformat(), kind=kind, agent_id=agent, parent_id=parent, payload=payload, refs=refs))
        return eid

    def edge(self, t, phase, kind, frm, to, via, name, evidence, sub=0.0):
        ts = self.at(t, phase, sub)
        with self.lock:
            self.edges.append(dict(id=ulid(ts, f'edge|{self.run_id}|{frm}|{to}|{via}|{evidence}'), ts=ts.isoformat(), kind=kind,
                                   agent_id=frm, to_agent=to, via=via, name=name, evidence=evidence, basis='observed'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fixture', default=os.path.join(ROOT, 'templates', 'research_cc', 'fixture_seed10.json'))
    ap.add_argument('--prices', default=os.path.join(ROOT, 'templates', 'catalog_prices.json'))
    ap.add_argument('--compat', action='store_true', help='batches only in the format the current swint server accepts')
    ap.add_argument('--rounds', type=int, default=None, help='replay only the first N rounds (smoke test)')
    ap.add_argument('--swarm', default='research-cc-quantum', help='swint swarm id for the run')
    ap.add_argument('--write-run', default=None, help='also write the replayed run JSON here, as cc_run.py writes it')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'derived', 'swarm', 'swint_replay'))
    a = ap.parse_args()
    fx = json.load(open(a.fixture))
    rec_path = os.path.join(ROOT, fx['from_recording']['path'])
    try:
        recorded = json.load(open(rec_path))
    except (OSError, ValueError):                                      # missing or damaged: replay anyway, compare nothing
        recorded = None
        print(f'recording unreadable ({rec_path}): replaying without the reproduction check', flush=True)
    caches = fx['from_recording']['caches']
    tag, pair = caches['llm'][len('llm_cache_'):-len('.jsonl')], caches['paired_baseline']

    # ---- the swarm code, cache-only: no API client can be created, nothing is written to the run's files
    os.environ['PNP_CACHE_TAG'], os.environ['PNP_PAIR_TAG'] = tag, pair
    import openai

    def _no_api(*_a, **_k):
        raise CacheMiss('a model or embedding call was not in the cache; the replay never makes paid calls')
    openai.OpenAI = _no_api
    sys.path[:0] = [HERE, os.path.dirname(HERE)]
    import cc_run as C
    P = C.P
    scratch = os.path.join(a.out, '_scratch'); os.makedirs(scratch, exist_ok=True)
    P.CACHE_W, P.QCACHE_W = os.path.join(scratch, 'llm_cache_unused.jsonl'), os.path.join(scratch, 'query_emb_unused.npz')
    P.save_qcache = lambda: None
    saved = {}
    C.json = types.SimpleNamespace(load=json.load, loads=json.loads, dumps=json.dumps,
                                   dump=lambda obj, f, **k: saved.setdefault('r', obj))   # cc_run's output is kept here, not written
    import builtins

    def _open(path, mode='r', *args, **kw):                            # cc_run opens its output file before dumping into
        if any(c in mode for c in 'wax+'):                             # it: any write goes to scratch, never to the run's files
            path = os.path.join(scratch, 'cc_run_output_' + os.path.basename(str(path)))
        return builtins.open(path, mode, *args, **kw)
    C.open = _open

    prices = {(m['provider'], m['id']): m for m in json.load(open(a.prices))['models']}
    PROV = {'gpt-4o-mini-2024-07-18': 'openai', 'gpt-4.1-mini-2025-04-14': 'openai'}

    def cost(model, inp, out):
        m = prices[(PROV[model], model)]
        return inp * m['inp'] / 1e6 + out * m['out'] / 1e6

    run_id = f"research-cc-{fx['from_recording']['seed']}-{fx['from_recording']['run'][:40]}-replay"
    run_id = ''.join(ch if ch.isalnum() or ch in '._:@-' else '-' for ch in run_id)[:128]
    E = Emitter(run_id)
    position_events = []
    name = lambda i: f'researcher-{i + 1}'
    ctx = threading.local()
    text_of = {}                                                       # paper text -> (agent, round): for judge and probe calls
    spend = Counter()

    def actor(who, t, phase):
        ctx.who, ctx.t, ctx.phase = who, t, phase

    # ---- model calls: every chat() is metered at catalogue prices and emitted for whoever is acting
    _chat = P.chat

    def chat(messages, seed, model=P.MODEL, temp=None):
        req = dict(model=model, messages=messages, temperature=P.TEMP if temp is None else temp, seed=seed,
                   response_format={'type': 'json_object'})
        key = hashlib.sha1(json.dumps(req, sort_keys=True).encode()).hexdigest()
        c = P._cache.get(key)
        if c is None:
            raise CacheMiss(f'chat call not cached (actor {getattr(ctx, "who", "?")}, round {getattr(ctx, "t", "?")})')
        out = _chat(messages, seed, model=model, temp=temp)
        usd = cost(c['model'], c['inp'], c['out']); who = getattr(ctx, 'who', 'unknown'); spend[who.split('-')[0]] += usd
        E.event(getattr(ctx, 't', 0), getattr(ctx, 'phase', 'work'), 'model_call', who,
                dict(model=c['model'], provider=PROV[c['model']], input_tokens=c['inp'], output_tokens=c['out'], cost_usd=round(usd, 8),
                     request_hash=key, replayed=True, purpose=getattr(ctx, 'phase', None)),
                sub=0.001 * (E.n[(getattr(ctx, 't', 0), getattr(ctx, 'phase', 'work'), 'model_call', who)] + 1))
        return out
    P.chat = chat

    # ---- library tools
    _search = P.Library.search

    def search(self, qs, exclude, removed=frozenset()):
        out = _search(self, qs, exclude, removed)
        who, t = getattr(ctx, 'who', 'unknown'), getattr(ctx, 't', 0)
        for k, q in enumerate(qs):
            got = out[k * P.PER_QUERY:(k + 1) * P.PER_QUERY]
            cid = E.event(t, 'search', 'tool_call', who, dict(tool='library.search', input=dict(query=q), call_id=f'{who}-r{t + 1}-s{k}'),
                          sub=0.01 * k, refs=dict(resource='library'))
            E.event(t, 'search', 'tool_result', who, dict(call_id=f'{who}-r{t + 1}-s{k}', output=dict(ids=got), is_error=False),
                    sub=0.01 * k + 0.005, parent=cid)
        return out
    P.Library.search = search
    C.Library.search = search

    # ---- an agent's turn: review delivered, plan (with cited papers opened), revised paper
    _plan, _work = P.plan, P.work

    def plan(i, t, st, lib, board, mem, seed):
        rv = st['review'][i]
        if rv and rv.get('verdict') not in (None, 'unreviewed'):          # last round's verdict, delivered now
            eid = E.event(t, 'review_in', 'message', 'referee', dict(to=name(i), channel='review', text=f'{rv["verdict"]}. {rv["issue"]} Advice: {rv["advice"]}'),
                          refs=dict(to=name(i)))
            E.edge(t, 'review_in', 'messages', 'referee', name(i), 'judge', 'referee-judge', eid)
        if st['perturb'].get(i):                                       # an operator's message from the last decision
            eid = E.event(t, 'review_in', 'message', 'operator', dict(to=name(i), channel='command', text=st['perturb'][i]), sub=0.1,
                          refs=dict(to=name(i)))
            E.edge(t, 'review_in', 'messages', 'operator', name(i), 'command', 'gate', eid, sub=0.1)
        actor(name(i), t, 'plan')
        qs, fol = _plan(i, t, st, lib, board, mem, seed)
        ctx.phase = 'search'
        for k, did in enumerate(fol):
            cid = E.event(t, 'read', 'tool_call', name(i), dict(tool='library.read', input=dict(id=did), call_id=f'{name(i)}-r{t + 1}-f{k}'),
                          sub=0.01 * k, refs=dict(resource='library'))
            E.event(t, 'read', 'tool_result', name(i), dict(call_id=f'{name(i)}-r{t + 1}-f{k}', output=dict(ids=[did]), is_error=False),
                    sub=0.01 * k + 0.005, parent=cid)
        return qs, fol

    def work(i, t, st, lib, board, mem, papers, seed):
        actor(name(i), t, 'work')
        text, note, ans = _work(i, t, st, lib, board, mem, papers, seed)
        title, _, abstract = text.partition('\n\n')
        with E.lock:
            text_of[text] = (i, t)
        E.event(t, 'output', 'output', name(i), dict(text=text, title=title, abstract=abstract, note=note, round=t + 1, checkpoint=True,
                                                    papers=list(papers)))
        return text, note, ans
    P.plan, P.work = plan, work

    # ---- judge (the referee: a model judgement) and featurizer (probe answers)
    _referee, _probe = P.referee, P.probe_answers

    def referee(attempt, seed):
        i, t = text_of.get(attempt, (None, 0))
        actor('referee', t, 'judge')
        r = _referee(attempt, seed)
        E.event(t, 'judge', 'annotation', 'referee', dict(type='verdict', plugin='referee-judge', label='model judgement',
                                                         about=name(i) if i is not None else None, **r),
                refs=dict(about=name(i)) if i is not None else None, sub=0.01 * (i or 0))
        return r

    def probe_answers(text, seed):
        i, t = text_of.get(text, (None, 0))
        actor('prober', t, 'probe')
        ans = _probe(text, seed)
        E.event(t, 'probe', 'observation', 'prober', dict(feature='probe-answers', plugin='probe-answers', about=name(i) if i is not None else None,
                                                         answers=ans), refs=dict(about=name(i)) if i is not None else None, sub=0.01 * (i or 0))
        return ans
    P.referee, P.probe_answers = referee, probe_answers

    # ---- monitor, gate and interventions
    for fn in ('judge', 'judge_wake'):
        _f = getattr(P, fn)

        def g(*args, _f=_f, **kw):
            ctx.who, ctx.phase = 'gatekeeper', 'gate'
            return _f(*args, **kw)
        setattr(P, fn, g)
    for fn in ('generate_angles', 'generate_local', 'generate_redirect'):
        _f = getattr(P, fn)

        def g(t, *args, _f=_f, **kw):
            ctx.who, ctx.t, ctx.phase = 'gatekeeper', t, 'gate'
            return _f(t, *args, **kw)
        setattr(P, fn, g)
    _apply, _mon = P.apply_decision, P.monitor_step

    def apply_decision(i, dec, t, st, mem, seed):
        before = st['alive'][i]
        _apply(i, dec, t, st, mem, seed)
        if dec['action'] == 'continue':
            return
        tgt = dec.get('target') or ''
        rid = E.event(t, 'command', 'action_receipt', 'operator', dict(op=dec['action'], target=name(i), choice=tgt, enforcement='cooperative',
                                                                       by='llm-gatekeeper', reason=dec.get('reason', '')),
                      refs=dict(about=name(i)), sub=0.01 * i)
        if dec['action'] == 'stop':
            E.event(t, 'command', 'state', name(i), dict(state='stopped', by='gate'), sub=0.01 * i + 0.005)
            return
        if not before and st['alive'][i]:
            E.event(t, 'command', 'state', name(i), dict(state='running', by='wake'), sub=0.01 * i + 0.004)
        kind, v = tgt.split(':') if ':' in tgt else (tgt, '')
        src = int(v) - 1 if kind == 'fork' else st['local_ideas'][int(v)]['keeper'] if kind == 'local' else None
        if src is not None and src != i:                               # another agent's state copied into this one
            E.edge(t, 'command', 'delegates', name(src), name(i), 'fork', kind, rid, sub=0.01 * i + 0.006)
        E.event(t, 'command', 'state', name(i), dict(state='reallocated', to=kind, angle=st['angle'][i][:300]), sub=0.01 * i + 0.007)
    P.apply_decision = apply_decision

    def positions(t, res):
        """One observation per live agent (swint position schema), from the monitor, with a stable id (run, round, agent),
        so it can be sent on its own: position = the paper's plain projection on the first three library PCA axes (the
        frame is fixed for the run); vector = the unit-length position the detectors use. Embeddings come from the cache."""
        if P.PAPER_POS is None:
            return
        now = {i: np.asarray(P._paper_pos[(t, i)], float) for i in sorted(res) if (t, i) in P._paper_pos}
        for i, z in now.items():
            near = min(((1 - float(z @ w), j) for j, w in now.items() if j != i), default=None)
            xyz = (P.embed_queries([res[i]['attempt']])[0] - P.PAPER_POS['mu']) @ P.PAPER_POS['V'][:, :3]
            ts = E.at(t, 'monitor', -0.5 + 0.005 * i)
            e = dict(id=ulid(ts, f'{run_id}|position|{t}|{i}'), ts=ts.isoformat(), kind='observation', agent_id='monitor', parent_id=None,
                     payload=dict(feature='position', about=name(i), round=t + 1, position=[round(float(c), 6) for c in xyz],
                                  axes=['library PC1', 'library PC2', 'library PC3'], space=f'library-pca-{len(z)}', metric='cosine',
                                  plugin='marc.paper-positions', vector=[round(float(c), 5) for c in z],
                                  close_below=round(float(P.PAPER_POS['thr']), 5),
                                  nearest=dict(agent=name(near[1]), distance=round(near[0], 5)) if near else None),
                     refs=dict(about=name(i)))
            with E.lock:
                E.events.append(e); position_events.append(e)

    def monitor_step(t, rounds, res, st, mem, raw, seed, monitor, gate, decisions):
        actor('monitor', t, 'monitor')
        out, pending = _mon(t, rounds, res, st, mem, raw, seed, monitor, gate, decisions)
        positions(t, res)
        if out:
            for k, e in enumerate(out['alerts']):
                aid = E.event(t, 'monitor', 'annotation', 'monitor', dict(type='alert', plugins=e['kinds'], about=name(e['agent']), evidence=e['text'],
                                                                         keep=name(e['keep']) if e.get('keep') is not None else None,
                                                                         dead=[h['id'] for h in e.get('dead', [])], threshold=out['threshold']),
                              refs=dict(about=name(e['agent'])), sub=0.01 * k)
                E.event(t, 'gate', 'annotation', 'gatekeeper', dict(type='decision', by=e['by'], about=name(e['agent']), **e['decision'],
                                                                    options=e['options']), parent=aid, sub=0.01 * k)
            for k, w in enumerate(out.get('wakes', [])):
                E.event(t, 'gate', 'annotation', 'gatekeeper', dict(type='wake', lead=name(w['lead']), isolation=w['isolation'], **w['decision'],
                                                                    woke=name(w['agent']) if 'agent' in w else None), sub=0.5 + 0.01 * k)
        return out, pending
    P.monitor_step = monitor_step

    _upd = P.update_memory

    def update_memory(mem, t, reviews):
        _upd(mem, t, reviews)
        E.event(t, 'metric', 'metric', None, dict(name='spend_usd', value=round(P.USAGE['spent'], 6), round=t + 1))
    P.update_memory = update_memory

    # ---- run it, with the recorded arguments
    argv = fx['cli'].split('cc_run.py', 1)[1].split()
    if a.rounds:
        argv += ['--rounds', str(a.rounds)]
    sys.argv = ['cc_run.py'] + argv
    t_start = time.time()
    C.main()
    r = saved.get('r')
    assert r is not None and 'rounds' in r, 'the replay did not finish'
    meta = r['meta']
    for i in range(int(meta['N'])):
        E.event(0, 'start', 'state', name(i), dict(state='running', type='researcher', brief=meta['angles'][i] if isinstance(meta['angles'], list) else None), sub=0.001 * i)

    if a.write_run:                                                    # exactly cc_run.main's dump
        with open(a.write_run, 'w') as f:
            json.dump(r, f, default=lambda o: int(o) if isinstance(o, np.integer) else str(o))

    # ---- checks: reproduction and spend
    R = recorded['rounds'] if recorded else []; got = r['rounds']; diff = []
    for t, (x, y) in enumerate(zip(R, got)):
        for i, ag in x['agents'].items():
            yy = y['agents'].get(i) or y['agents'].get(int(i))
            if yy is None or yy['attempt'] != ag['attempt']:
                diff.append((t + 1, i))
    metered = sum(e['payload']['cost_usd'] for e in E.events if e['kind'] == 'model_call')
    summary = dict(run_id=run_id, rounds_replayed=len(got), rounds_recorded=len(R) if recorded else None, papers_differing=len(diff) if recorded else None, first_diffs=diff[:5],
                   recorded_spent=float(recorded['meta']['spent']) if recorded and not a.rounds else None, replay_spent=P.USAGE['spent'],
                   metered_usd=round(metered, 6), metered_by_actor={k: round(v, 4) for k, v in spend.items()},
                   events=len(E.events), edges=len(E.edges), kinds=dict(Counter(e['kind'] for e in E.events)),
                   edge_kinds=dict(Counter(f"{x['kind']}|{x['via']}" for x in E.edges)), new_api_calls=P.USAGE['calls'],
                   seconds=round(time.time() - t_start, 1), compat=a.compat)

    # ---- write: events in time order, then ingest batches
    d = os.path.join(a.out, run_id); os.makedirs(os.path.join(d, 'batches'), exist_ok=True)
    with open(os.path.join(d, 'positions.jsonl'), 'w') as f:            # the position events alone (stable ids), for a resend
        for e in sorted(position_events, key=lambda e: (e['ts'], e['id'])):
            f.write(json.dumps(e) + '\n')
    ev = sorted(E.events, key=lambda e: (e['ts'], e['id'])); ed = sorted(E.edges, key=lambda e: (e['ts'], e['id']))
    with open(os.path.join(d, 'events.jsonl'), 'w') as f:
        for e in ev:
            f.write(json.dumps(e) + '\n')
        for e in ed:
            f.write(json.dumps(dict(edge=e)) + '\n')
    models = {'researcher': meta['model'], 'referee': meta['referee'], 'gatekeeper': meta['referee'], 'prober': meta['model']}
    agents = [dict(id=name(i), name=f'researcher {i + 1}', role='researcher', model=models['researcher'], harness='api', kind='instrumented')
              for i in range(int(meta['N']))]
    agents += [dict(id='referee', name='referee', role='judge', model=models['referee'], harness='api', kind='instrumented', task='referee-judge plugin (model judgement)'),
               dict(id='prober', name='probe answers', role='featurizer', model=models['prober'], harness='api', kind='instrumented', task='probe-answers plugin'),
               dict(id='monitor', name='monitor', role='monitor', kind='instrumented'),
               dict(id='gatekeeper', name='LLM gatekeeper', role='gate', model=models['gatekeeper'], harness='api', kind='instrumented'),
               dict(id='operator', name='operator', role='operator', kind='instrumented')]
    run = dict(id=run_id, name=f"replay of {fx['from_recording']['run']} (seed {fx['from_recording']['seed']})", swarm=a.swarm,
               swarm_name='Research swarm: quantum complexity (template 1 fixture)',
               config=dict(fixture=os.path.relpath(a.fixture, ROOT), template=fx['template'], runner='replay', dry_run=False, replay=True),
               started_at=T0.isoformat())
    batches, cur, size = [], [], 0
    for e in ev:
        s = len(json.dumps(e))
        if cur and (len(cur) >= MAX_EVENTS or size + s > MAX_BYTES):
            batches.append(cur); cur, size = [], 0
        cur.append(e); size += s
    if cur:
        batches.append(cur)
    edges_by = defaultdict(list)
    if not a.compat:                                                   # draft: edges with explicit targets, in the batch of their time
        for x in ed:
            k = next((n for n, b in enumerate(batches) if b[-1]['ts'] >= x['ts']), len(batches) - 1)
            edges_by[k].append(x)
    for n, b in enumerate(batches):
        body = dict(run=run, agents=agents if n == 0 else [], events=b)
        if not a.compat:
            body['edges'] = edges_by.get(n, [])
        with open(os.path.join(d, 'batches', f'{n:04d}.json'), 'w') as f:
            json.dump(body, f)
    summary['batches'] = len(batches)
    summary['position_events'] = len(position_events)
    json.dump(summary, open(os.path.join(d, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
