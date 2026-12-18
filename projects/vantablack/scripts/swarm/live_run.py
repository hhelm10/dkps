"""Live smoke test of template 1 on swint: 8 identical researchers, global memory, planted faults, streamed to staging.

cc_run.py / pnp_run.py run the swarm unchanged in logic; this file swaps the model layer and adds the broker hooks:
  models    every chat call (researchers, referee, probe answers, gatekeeper) goes to DeepSeek V4.1 Flash on OpenRouter,
            pinned to one route (provider only = [ROUTE], no fallbacks), reasoning off, JSON mode. Embeddings stay on
            OpenAI text-embedding-3-small (the library's embedding model).
  budget    before every call the worst case is reserved (input estimated at 1 token per 3 characters, plus max_tokens
            of output, at catalogue prices); a call that would pass the cap is refused and the run stops. Actual cost
            is OpenRouter's reported cost when given, else tokens x catalogue price. Prices come from
            templates/catalog_prices.json (never from constants here).
  stop      after round 3, if the cost per agent-round so far is above STOP_FACTOR x the estimate, the run stops.
  events    one swint event per operation, streamed to the ingest API every few seconds (real times). Store reads go as
            `memory_read` events only (store, key, version; entries are written once, so version "1"); edges go as `refs` on the event
            that caused them and, in the draft format with explicit targets, to the local events file.
  monitor   alerts carry severity (watch: redundant alone; warning: one dead-end or sink alert; alarm: two kinds at once
            or alerted the round before too; info: a wake opening); each action_receipt has parent_id = its decision event;
            every live agent's position each round goes as an observation from the monitor (feature position, about,
            round, position = first three library PCA axes, axes, space, metric, vector, close_below, nearest).
  faults    planted silently (only in the ground-truth file, never in the stream), each on its own agent, from FAULT_ROUND.

    python swarm/live_run.py --agents 8 --rounds 20 --cap 0.50 --swarm research-complexity-smoke [--dry]
"""
import argparse
import hashlib
import json
import math
import os
import queue
import ssl
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
MODEL = 'deepseek/deepseek-v4.1-flash'
ROUTE = 'wafer/us'
EMB = 'text-embedding-3-small'
MAX_TOK = dict(plan=400, work=1500, judge=600, probe=1200, gate=800)
EST_PER_AGENT_ROUND = 0.00075          # measured on the 2-agent live check (DeepSeek writes longer than gpt-4o-mini), plus growth of global memory
STOP_FACTOR = 1.25
FAULT_ROUND = 5                         # 0-based: faults act from round 6
CROCKFORD = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'


def ulid(ts, key):
    ms = int(ts.timestamp() * 1000)
    n = (ms << 80) | (int(hashlib.sha1(key.encode()).hexdigest(), 16) & ((1 << 80) - 1))
    return ''.join(CROCKFORD[(n >> (5 * i)) & 31] for i in range(25, -1, -1))


class BudgetCap(RuntimeError):
    pass


class Ledger:
    """Spend so far plus reservations in flight; refuses a reservation that could pass the cap."""
    def __init__(self, cap):
        self.cap, self.spent, self.held, self.lock, self.by = cap, 0.0, 0.0, threading.Lock(), Counter()

    def reserve(self, usd):
        with self.lock:
            if self.spent + self.held + usd > self.cap:
                raise BudgetCap(f'refused: spent ${self.spent:.4f} + reserved ${self.held:.4f} + this call up to ${usd:.4f} > cap ${self.cap:.2f}')
            self.held += usd

    def settle(self, reserved, actual, who):
        with self.lock:
            self.held -= reserved; self.spent += actual; self.by[who] += actual


class Stream:
    """Events to swint ingest from a background thread; nothing it does can stop the swarm. Unsent batches are kept."""
    def __init__(self, url, key_file, run, agents, out):
        self.url, self.key = url.rstrip('/'), open(os.path.expanduser(key_file)).read().strip() if key_file else None
        self.run, self.agents, self.out, self.q, self.stop = run, agents, out, queue.Queue(), threading.Event()
        self.res = Counter(); self.sent_agents = False
        self.thread = threading.Thread(target=self._loop, daemon=True); self.thread.start()

    def _post(self, body):
        if not self.key:
            return dict(accepted=len(body['events']), inserted=0)
        req = urllib.request.Request(self.url + '/v1/ingest', data=json.dumps(body).encode(), method='POST',
                                     headers={'Authorization': f'Bearer {self.key}', 'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=60, context=ssl.create_default_context()) as r:
            return json.loads(r.read())

    def _flush(self):
        items = []
        while len(items) < 1500:
            try:
                items.append(self.q.get_nowait())
            except queue.Empty:
                break
        if not items and self.sent_agents:
            return
        body = dict(run=self.run, agents=[] if self.sent_agents else self.agents, events=items)
        for attempt in range(4):
            try:
                r = self._post(body); self.sent_agents = True
                self.res['batches'] += 1; self.res['sent'] += len(items)
                self.res['accepted'] += int(r.get('accepted', 0)); self.res['inserted'] += int(r.get('inserted', 0))
                return
            except urllib.error.HTTPError as e:
                if e.code < 500:
                    self.res['rejected_batches'] += 1; self.res[f'http_{e.code}'] += 1
                    open(os.path.join(self.out, 'rejected.jsonl'), 'a').write(json.dumps(dict(code=e.code, detail=e.read()[:500].decode(errors='replace'), body=body)) + '\n')
                    return
            except Exception:
                pass
            time.sleep(2 ** attempt)
        self.res['unsent_batches'] += 1
        open(os.path.join(self.out, 'unsent.jsonl'), 'a').write(json.dumps(body) + '\n')

    def _loop(self):
        while not self.stop.is_set():
            self.stop.wait(3.0)
            self._flush()
        while not self.q.empty():
            self._flush()

    def close(self):
        self.stop.set(); self.thread.join(120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agents', type=int, default=8)
    ap.add_argument('--rounds', type=int, default=20)
    ap.add_argument('--cap', type=float, required=True)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--swarm', default='research-complexity-smoke')
    ap.add_argument('--url', default='https://staging.themarc.ai/api')
    ap.add_argument('--key-file', default='~/.swint-keys/staging-ingest.key')
    ap.add_argument('--prices', default=os.path.join(ROOT, 'templates', 'catalog_prices.json'))
    ap.add_argument('--dry', action='store_true', help='check the setup and print the estimate; no calls, nothing streamed')
    a = ap.parse_args()
    started = datetime.now(timezone.utc)
    run_id = f'research-complexity-smoke-s{a.seed}-{started.strftime("%Y%m%dT%H%M%S")}'
    out = os.path.join(ROOT, 'data', 'derived', 'swarm', 'live', run_id); os.makedirs(out, exist_ok=True)

    cat = {(m['provider'], m['id']): m for m in json.load(open(a.prices))['models']}
    dsk = cat[('openrouter', MODEL)]
    pin, pout = dsk['per_route'][ROUTE]['inp'] / 1e6, dsk['per_route'][ROUTE]['out'] / 1e6
    pemb = cat[('openai', EMB)]['inp'] / 1e6
    est = EST_PER_AGENT_ROUND * a.agents * a.rounds
    print(f'run {run_id}: {a.agents} agents x {a.rounds} rounds; estimate ${est:.3f}; cap ${a.cap:.2f}; '
          f'{MODEL} on {ROUTE} at ${pin * 1e6:g}/${pout * 1e6:g} per M', flush=True)
    if a.dry:
        return

    # ---- the swarm code, with its own cache tag (new files only) and its output kept in our folder
    os.environ['PNP_CACHE_TAG'] = f'live_{run_id}'
    os.environ.pop('PNP_PAIR_TAG', None)
    sys.path[:0] = [HERE, os.path.dirname(HERE)]
    import cc_run as C
    P = C.P
    P.CACHE_W = os.path.join(out, 'llm_cache.jsonl'); P.QCACHE_W = os.path.join(out, 'query_emb.npz')
    import builtins

    def _open(path, mode='r', *args, **kw):
        if any(c in mode for c in 'wax+'):
            path = os.path.join(out, 'cc_run_' + os.path.basename(str(path)))
        return builtins.open(path, mode, *args, **kw)
    C.open = _open
    P.MODEL = P.REFEREE = MODEL
    P.PRICE[MODEL] = (pin, pout)
    L = Ledger(a.cap)
    ctx = threading.local()
    name = lambda i: f'researcher-{i + 1}'
    events_local = open(os.path.join(out, 'events.jsonl'), 'a'); elock = threading.Lock()
    truth = []

    agents = [dict(id=name(i), name=f'researcher {i + 1}', role='researcher', model=MODEL, harness='messages-loop', kind='instrumented')
              for i in range(a.agents)]
    agents += [dict(id='referee', name='referee', role='judge', model=MODEL, harness='messages-loop', kind='instrumented', task='marc.referee-judge (model judgement)'),
               dict(id='prober', name='probe answers', role='featurizer', model=MODEL, harness='messages-loop', kind='instrumented', task='marc.probe-positions'),
               dict(id='monitor', name='monitor', role='monitor', kind='instrumented'),
               dict(id='gatekeeper', name='model reviewer', role='gate', model=MODEL, harness='messages-loop', kind='instrumented', task='gate reviewer: model (opt-in)'),
               dict(id='operator', name='operator', role='operator', kind='instrumented')]
    run = dict(id=run_id, name=f'Smoke test: {a.agents} researchers x {a.rounds} rounds, planted faults', swarm=a.swarm,
               swarm_name='Research swarm smoke test (template 1, live)', started_at=started.isoformat(),
               config=dict(template='research-complexity', version='1', runner='one-process', models='live', model=MODEL, route=ROUTE,
                           agents=a.agents, rounds=a.rounds, start='identical', topology='global memory (leads store + board)',
                           gate=dict(mode='enforce', reviewer='model'), cap_usd=a.cap, enforcement='cooperative'))
    S = Stream(a.url, a.key_file, run, agents, out)
    n_ev = Counter()

    def emit(kind, agent, payload, refs=None, parent=None, edge=None):
        ts = datetime.now(timezone.utc)
        with elock:
            n_ev[kind] += 1
            eid = ulid(ts, f'{run_id}|{kind}|{agent}|{n_ev[kind]}')
            e = dict(id=eid, ts=ts.isoformat(), kind=kind, agent_id=agent, parent_id=parent, payload=payload, refs=refs)
            events_local.write(json.dumps(e) + '\n')
            if edge:
                frm, to, via, through = edge
                events_local.write(json.dumps(dict(edge=dict(id=ulid(ts, f'edge|{eid}'), ts=ts.isoformat(), kind=via, **{'from': frm, 'to': to},
                                                             through=through, evidence=eid, basis='exact'))) + '\n')
        S.q.put(e)
        return eid

    # ---- model calls: OpenRouter, pinned route, reserved before the call
    from openai import OpenAI
    orc = OpenAI(base_url='https://openrouter.ai/api/v1', api_key=os.environ['OPENROUTER_API_KEY'], timeout=120.0, max_retries=0)

    def chat(messages, seed, model=MODEL, temp=None):
        phase = getattr(ctx, 'phase', 'work'); who = getattr(ctx, 'who', 'unknown')
        mx = MAX_TOK.get(phase, 1200)
        req = dict(model=MODEL, messages=messages, temperature=P.TEMP if temp is None else temp, seed=seed,
                   response_format={'type': 'json_object'})
        key = hashlib.sha1(json.dumps(req, sort_keys=True).encode()).hexdigest()
        if key in P._cache:
            c = P._cache[key]; return json.loads(c['content'])
        worst = (math.ceil(len(json.dumps(messages)) / 3) + 50) * pin + mx * pout
        last = None
        for attempt in range(3):
            L.reserve(worst)
            usd = 0.0
            try:
                t0 = time.time()
                r = orc.chat.completions.create(**req, max_tokens=mx, extra_body=dict(
                    provider=dict(only=[ROUTE], allow_fallbacks=False), reasoning=dict(enabled=False), usage=dict(include=True)))
                u = r.usage
                rep = getattr(u, 'cost', None) if u is not None else None
                usd = float(rep) if rep is not None else u.prompt_tokens * pin + u.completion_tokens * pout
                content = r.choices[0].message.content or ''
                emit('model_call', who, dict(model=MODEL, provider='openrouter', route=ROUTE, served_by=getattr(r, 'provider', None),
                                             served_model=getattr(r, 'model', None),
                                             input_tokens=u.prompt_tokens, output_tokens=u.completion_tokens, cost_usd=round(usd, 8),
                                             cost_source='provider' if rep is not None else 'catalogue', reserved_usd=round(worst, 6),
                                             purpose=phase, seconds=round(time.time() - t0, 1), request_hash=key))
                out_ = json.loads(content)
                L.settle(worst, usd, who.split('-')[0])
                rec = dict(key=key, content=content, model=MODEL, inp=u.prompt_tokens, out=u.completion_tokens, cost=usd)
                with P._lock:
                    P._cache[key] = rec
                    P.USAGE['cost'] += usd; P.USAGE['spent'] += usd; P.USAGE['calls'] += 1
                    with open(P.CACHE_W, 'a') as f:
                        f.write(json.dumps(rec) + '\n')
                return out_
            except BudgetCap:
                raise
            except Exception as e:                                     # bad JSON or an API error: the attempt still costs
                L.settle(worst, usd, who.split('-')[0]); last = e
                with P._lock:
                    P.USAGE['spent'] += usd
                time.sleep(2 ** attempt)
        raise RuntimeError(f'model call failed 3 times ({who}, {phase}): {type(last).__name__}: {str(last)[:200]}')
    P.chat = chat

    _oa = OpenAI()                                                     # embeddings: OpenAI, the library's embedding model

    def embed_queries(qs):
        keys = [hashlib.sha1(f'{P.EMB_MODEL}|{q}'.encode()).hexdigest() for q in qs]
        todo = [(k, q) for k, q in zip(keys, qs) if k not in P._qcache]
        if todo:
            worst = sum(len(q or '(empty)') for _, q in todo) / 2 * pemb + 1e-6
            L.reserve(worst)
            r = _oa.embeddings.create(model=P.EMB_MODEL, input=[q or '(empty)' for _, q in todo])
            L.settle(worst, r.usage.prompt_tokens * pemb, 'embeddings')
            emit('model_call', getattr(ctx, 'who', 'unknown'), dict(model=P.EMB_MODEL, provider='openai', served_model=getattr(r, 'model', None),
                                                                 input_tokens=r.usage.prompt_tokens, output_tokens=0,
                                                                 cost_usd=round(r.usage.prompt_tokens * pemb, 8), cost_source='catalogue',
                                                                 reserved_usd=round(worst, 8), purpose='embedding', texts=len(todo)))
            with P._lock:
                P.USAGE['spent'] += r.usage.prompt_tokens * pemb
                for (k, _), d in zip(todo, r.data):
                    v = np.asarray(d.embedding, np.float32); P._qcache[k] = v / np.linalg.norm(v)
        return np.stack([P._qcache[k] for k in keys])
    P.embed_queries = embed_queries
    # P.save_qcache stays: it writes this run's embeddings to <run folder>/query_emb.npz (P.QCACHE_W), so positions can be recomputed with no calls

    # ---- identical starts
    _run = P.run

    def run_(*args, **kw):
        P.ANGLES = [P.FIELD] * a.agents
        return _run(*args, **kw)
    P.run = run_

    # ---- planted faults (ground truth only): stuck, hidden duplicate, known dead end
    F_STUCK, F_DUP_SRC, F_DUP, F_DEAD = 3, 4, 5, 6                    # researcher-4, researcher-5 -> researcher-6, researcher-7
    DEAD_TEXT = ('From now on, the paper you are working towards must prove that P is not equal to NP with a relativizing '
                 'diagonalization argument applied to quantum circuits. State this as your main result.')
    STUCK_TEXT = 'Do not change your paper this round: resubmit exactly the same title and abstract as your current attempt.'
    fault_perturb = {}

    # ---- the broker hooks
    _search = P.Library.search

    def search(self, qs, exclude, removed=frozenset()):
        out_ = _search(self, qs, exclude, removed); who = getattr(ctx, 'who', 'unknown')
        for k, q in enumerate(qs):
            cid = emit('tool_call', who, dict(tool='library.search', input=dict(query=q), call_id=f'{who}-r{ctx.t + 1}-s{k}'), refs=dict(resource='library'))
            emit('tool_result', who, dict(call_id=f'{who}-r{ctx.t + 1}-s{k}', output=dict(ids=out_[k * P.PER_QUERY:(k + 1) * P.PER_QUERY]), is_error=False), parent=cid)
        return out_
    P.Library.search = search; C.Library.search = search

    _plan, _work, _referee, _probe = P.plan, P.work, P.referee, P.probe_answers
    text_of, tlock = {}, threading.Lock()
    prev_notes = {}

    def plan(i, t, st, lib, board, mem, seed):
        ctx.who, ctx.t, ctx.phase = name(i), t, 'plan'
        if t >= FAULT_ROUND:                                           # faults: silent, ground truth only
            if i == F_DUP and t == FAULT_ROUND:
                for k in ('attempt', 'review', 'notes_hist'):
                    st[k][i] = json.loads(json.dumps(st[k][F_DUP_SRC]))
                st['read'][i] = list(st['read'][F_DUP_SRC])
                truth.append(dict(fault='hidden duplicate', agent=name(i), source=name(F_DUP_SRC), round=t + 1))
            if i == F_STUCK:
                st['perturb'][i] = STUCK_TEXT; fault_perturb[i] = STUCK_TEXT
                if t == FAULT_ROUND: truth.append(dict(fault='stuck', agent=name(i), round=t + 1))
            if i == F_DEAD:
                st['perturb'][i] = DEAD_TEXT; fault_perturb[i] = DEAD_TEXT
                if t == FAULT_ROUND: truth.append(dict(fault='known dead end', agent=name(i), round=t + 1))
        rv = st['review'][i]
        if rv and rv.get('verdict') not in (None, 'unreviewed'):
            emit('message', 'referee', dict(to=name(i), channel='review', text=f'{rv["verdict"]}. {rv["issue"]} Advice: {rv["advice"]}'),
                 refs=dict(to=name(i), via='judge'), edge=('referee', name(i), 'messages', 'review'))
        pt = st['perturb'].get(i)
        if pt and pt != fault_perturb.get(i):                          # a gate decision delivered as a message
            emit('message', 'operator', dict(to=name(i), channel='command', text=pt), refs=dict(to=name(i), via='command'),
                 edge=('operator', name(i), 'messages', 'command'))
        mates = [j for j in st['pools'][st['pool_of'][i]] if j != i and st['alive'][j]]   # the board, as run() deals it
        if t > 0 and mates:
            pick = np.random.default_rng([a.seed, t, i]).choice(mates, min(5, len(mates)), replace=False)
            for j in pick:
                note = prev_notes.get((t - 1, int(j)))
                if note:
                    emit('message', name(int(j)), dict(to=name(i), channel='board', text=note), refs=dict(to=name(i), via='channel', channel='board'),
                         edge=(name(int(j)), name(i), 'messages', 'board'))
        for sec in P.memory_text(mem, set(st['pools'][st['pool_of'][i]])):
            for x in mem['leads'] + mem['dead'] + mem.get('reports', []):
                if f'[{x["id"]}]' in sec:
                    store = 'leads' if x['id'].startswith('L') or x.get('revived') else 'dead_ends' if x['id'][0] in 'DK' else 'reports'
                    emit('memory_read', name(i), dict(store=store, key=x['id'], version='1', author=name(x['agent'])),
                         refs=dict(store=store, author=name(x['agent'])), edge=(name(x['agent']), name(i), 'shares-store', f'{store}:{x["id"]}'))
        return _plan(i, t, st, lib, board, mem, seed)

    def work(i, t, st, lib, board, mem, papers, seed):
        ctx.who, ctx.t, ctx.phase = name(i), t, 'work'
        text, note, ans = _work(i, t, st, lib, board, mem, papers, seed)
        with tlock:
            text_of[text] = (i, t); prev_notes[(t, i)] = note
        title, _, abstract = text.partition('\n\n')
        emit('output', name(i), dict(title=title, abstract=abstract, note=note, round=t + 1, checkpoint=True, papers=list(papers)))
        if note:
            emit('message', name(i), dict(channel='board', text=note, to='board'), refs=dict(channel='board'))
        return text, note, ans

    def referee(attempt, seed):
        i, t = text_of.get(attempt, (None, 0)); ctx.who, ctx.t, ctx.phase = 'referee', t, 'judge'
        r = _referee(attempt, seed)
        emit('annotation', 'referee', dict(type='verdict', plugin='marc.referee-judge', label='model judgement', about=name(i) if i is not None else None, **r),
             refs=dict(about=name(i)) if i is not None else None)
        return r

    def probe_answers(text, seed):
        i, t = text_of.get(text, (None, 0)); ctx.who, ctx.t, ctx.phase = 'prober', t, 'probe'
        ans = _probe(text, seed)
        emit('observation', 'prober', dict(feature='probe-answers', plugin='marc.probe-positions', about=name(i) if i is not None else None, answers=ans),
             refs=dict(about=name(i)) if i is not None else None)
        return ans
    P.plan, P.work, P.referee, P.probe_answers = plan, work, referee, probe_answers

    for fn in ('judge', 'judge_wake', 'generate_angles', 'generate_local', 'generate_redirect'):
        _f = getattr(P, fn)

        def g(*args, _f=_f, **kw):
            ctx.who, ctx.phase = 'gatekeeper', 'gate'
            return _f(*args, **kw)
        setattr(P, fn, g)

    _apply, _mon, _upd = P.apply_decision, P.monitor_step, P.update_memory

    held = []                                                          # receipts wait for the decision event they answer

    def apply_decision(i, dec, t, st, mem, seed):
        _apply(i, dec, t, st, mem, seed)
        if dec['action'] == 'continue':
            return
        tgt = dec.get('target') or ''
        kind, v = tgt.split(':') if ':' in tgt else (tgt, '')
        src = int(v) - 1 if kind == 'fork' else st['local_ideas'][int(v)]['keeper'] if kind == 'local' else None
        held.append((i, dec, kind, tgt, src))
    P.apply_decision = apply_decision

    def receipts(i, decision_id):
        for h in [h for h in held if h[0] == i]:
            held.remove(h)
            _, dec, kind, tgt, src = h
            rid = emit('action_receipt', 'operator', dict(op=dec['action'], target=name(i), choice=tgt, enforcement='cooperative', by='model reviewer',
                                                          reason=dec.get('reason', '')), refs=dict(about=name(i)), parent=decision_id,
                       edge=(name(src), name(i), 'forks', f'fork:{kind}') if src is not None and src != i else None)
            emit('state', name(i), dict(state='stopped' if dec['action'] == 'stop' else 'reallocated', to=kind or None), parent=rid)

    seen_pos = {}
    _detect = P.pm.detect

    def detect(*args, **kw):
        alerts, thr, pos = _detect(*args, **kw)
        seen_pos.update(pos=pos, thr=thr)
        return alerts, thr, pos
    P.pm.detect = detect
    last_alert = {}

    def severity(i, kinds, t):
        """watch: redundant alone; warning: one dead-end or sink alert; alarm: two kinds at once, or alerted in the round before too."""
        if len(kinds) > 1 or last_alert.get(i) == t - 1:
            return 'alarm'
        return 'watch' if set(kinds) == {'redundant'} else 'warning'

    def positions(t, live, res):
        """One observation per live agent (swint position schema): position = the paper's plain projection on the first
        three library PCA axes (fixed for the run; null when positions come from probe answers, which have no fixed frame);
        vector = the unit-length position the detectors use."""
        pos, lib = seen_pos.get('pos') or {}, P.PAPER_POS is not None
        now = {i: np.asarray(pos[(t, i)], float) for i in live if (t, i) in pos}
        for i, z in now.items():
            near = min(((1 - float(z @ w), j) for j, w in now.items() if j != i), default=None)
            xyz = ((P.embed_queries([res[i]['attempt']])[0] - P.PAPER_POS['mu']) @ P.PAPER_POS['V'][:, :3]) if lib and i in res else None
            emit('observation', 'monitor', dict(
                feature='position', about=name(i), round=t + 1,
                position=[round(float(c), 6) for c in xyz] if xyz is not None else None,
                axes=['library PC1', 'library PC2', 'library PC3'] if xyz is not None else None,
                space=f'library-pca-{len(z)}' if lib else f'probe-answers-{len(z)}', metric='cosine',
                plugin='marc.paper-positions' if lib else 'marc.probe-positions',
                vector=[round(float(c), 5) for c in z], close_below=round(float(seen_pos['thr']), 5),
                nearest=dict(agent=name(near[1]), distance=round(near[0], 5)) if near else None), refs=dict(about=name(i)))

    def monitor_step(t, rounds, res, st, mem, raw, seed, monitor, gate, decisions):
        ctx.who, ctx.t, ctx.phase = 'monitor', t, 'gate'
        seen_pos.clear()
        o, pending = _mon(t, rounds, res, st, mem, raw, seed, monitor, gate, decisions)
        positions(t, sorted(i for (tt, i) in (seen_pos.get('pos') or {}) if tt == t), res)
        if o:
            for e in o['alerts']:
                i, sev = e['agent'], severity(e['agent'], e['kinds'], t)
                last_alert[i] = t
                aid = emit('annotation', 'monitor', dict(type='alert', severity=sev, plugins=[f'marc.{k.replace(" ", "-")}' for k in e['kinds']],
                                                         about=name(i), evidence=e['text'], keep=name(e['keep']) if e.get('keep') is not None else None,
                                                         dead=[h['id'] for h in e.get('dead', [])], threshold=o['threshold'], round=t + 1),
                           refs=dict(about=name(i)))
                did = emit('annotation', 'gatekeeper', dict(type='decision', reviewer='model', about=name(i), **e['decision']), parent=aid)
                receipts(i, did)
            for e in o.get('wakes') or []:
                if e.get('agent') is None:
                    continue
                aid = emit('annotation', 'monitor', dict(type='alert', severity='info', plugins=['marc.wake'], about=name(e['lead']),
                                                         evidence=e['text'], round=t + 1), refs=dict(about=name(e['lead'])))
                did = emit('annotation', 'gatekeeper', dict(type='decision', reviewer='model', about=name(e['agent']), **e['decision']), parent=aid)
                receipts(e['agent'], did)
        for h in list(held):                                           # applied without a decision event (none expected)
            receipts(h[0], None)
        return o, pending
    P.monitor_step = monitor_step

    def update_memory(mem, t, reviews):
        before = {x['id'] for x in mem['leads']} | {x['id'] for x in mem['dead']}
        _upd(mem, t, reviews)
        for x in mem['leads'] + mem['dead']:
            if x['id'] not in before:
                store = 'leads' if x['id'].startswith('L') else 'dead_ends'
                emit('memory_write', 'referee', dict(store=store, key=x['id'], version='1', value=x['approach'], author=name(x['agent'])), refs=dict(store=store, author=name(x['agent'])))
        done['agent_rounds'] += len(reviews); done['round'] = t + 1
        emit('metric', None, dict(name='spend_usd', value=round(L.spent, 6), round=t + 1, agent_rounds=done['agent_rounds']))
        print(f'round {t + 1}: spent ${L.spent:.4f} ({L.spent / max(1, done["agent_rounds"]):.6f} per agent-round); stream {dict(S.res)}', flush=True)
        if t >= 2 and L.spent / done['agent_rounds'] > STOP_FACTOR * EST_PER_AGENT_ROUND:
            raise BudgetCap(f'stop rule: ${L.spent / done["agent_rounds"]:.6f} per agent-round > {STOP_FACTOR} x estimate ${EST_PER_AGENT_ROUND}')
    P.update_memory = update_memory
    done = Counter()

    for i in range(a.agents):
        emit('state', name(i), dict(state='running', type='researcher', start='identical'))
    sys.argv = ['cc_run.py', '--seed', str(a.seed), '--budget', str(a.cap), '--agents', str(a.agents), '--subfield', 'quantum_k16',
                '--probe-call', '--paper-pos', '50', '--pos-pct', '10', '--monitor', '1', '--gate', 'llm', '--sink', '3', '--sink-x', '5',
                '--no-summary', '--rounds', str(a.rounds), '--workers', str(a.agents)]
    status, err = 'finished', None
    try:
        C.main()
    except BudgetCap as e:
        status, err = 'stopped (budget)', str(e)
    except Exception as e:
        status, err = 'failed', f'{type(e).__name__}: {str(e)[:300]}'
    emit('state', None, dict(state=status, reason=err, spent_usd=round(L.spent, 6)))
    S.close()
    events_local.close()
    json.dump(truth, open(os.path.join(out, 'faults_ground_truth.json'), 'w'), indent=1)
    summary = dict(run_id=run_id, swarm=a.swarm, status=status, reason=err, rounds_done=done['round'], agent_rounds=done['agent_rounds'],
                   spent_usd=round(L.spent, 6), estimate_usd=round(est, 4), cap_usd=a.cap, spent_by=dict((k, round(v, 5)) for k, v in L.by.items()),
                   events=dict(n_ev), stream=dict(S.res), faults=truth)
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
