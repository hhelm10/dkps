"""Template 1 of the research swarms (identical researchers, global memory, referee, monitor), run live or dry, streamed to swint.

cc_run.py / pnp_run.py run the swarm unchanged in logic; this file swaps the model layer and adds the broker hooks.
run_swarm(cfg) is the core; main() is the command line (the smoke test), swint_runner_adapter.py the swint runner's entry point.
  models    live: every chat call (researchers, referee, probe answers, model reviewer) goes to DeepSeek V4.1 Flash on
            OpenRouter, pinned to one route (provider only = [ROUTE], no fallbacks), reasoning off, JSON mode; embeddings
            to OpenAI text-embedding-3-small (the library's embedding model). dry-run: a stub model and stub embeddings in
            this process; no provider is called and no client is made.
  budget    before every call the worst case is reserved (input estimated at 1 token per 3 characters, plus max_tokens
            of output, at catalogue prices); a call that could pass the cap, counting the calls still under way, is
            refused and the run stops. Actual cost is OpenRouter's reported cost when given, else tokens x catalogue price
            (marked as an estimate). Prices come from templates/catalog_prices.json (never from constants here).
            cfg['on_spend'](usd, estimate) is called once for every call that may have cost something.
  stop      cfg['stop'] (an Event) or the deadline ends the run before the next call; the CLI also stops after round 3
            if the cost per agent-round is above STOP_FACTOR x the estimate.
  gate      model: the model reviewer decides (the smoke test). person: each alert is sent as an event first, then
            offered through cfg['gate_io'], and the agent's next turn waits for the person's decision. observe: alerts
            are events only and every agent goes on.
  events    one swint event per operation, streamed to the ingest API every few seconds (real times). Store reads go as
            memory_read (store, key, version "1": entries are written once); edges go as exact_edges when the key has the
            broker scope (cfg['exact_edges']), and always to the local events file.
  monitor   alerts carry severity (watch: redundant alone; warning: one dead-end or sink alert; alarm: two kinds at once
            or alerted the round before too; info: a wake opening); decisions have the alert as parent, receipts the
            decision; every live agent's position each round goes as an observation from the monitor (feature position,
            about, round, position = first three library PCA axes, axes, space, metric, vector, close_below, nearest),
            and once per run the position-frame with the axis names.
  faults    CLI only: planted silently (only in the ground-truth file, never in the stream), each on its own agent.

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
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
MODEL = 'deepseek/deepseek-v4.1-flash'
ROUTE = 'wafer/us'
EMB = 'text-embedding-3-small'
SUBFIELD = 'quantum_k16'
SPACE = 'library-pca-50'
FRAME_AXES = ['quantum computing vs. comm. complexity', 'comm. protocols vs. Boolean functions',
              'proofs and queries vs. many-body physics']         # PC1-PC3 of the library slice; see swint_send_frame.py
MAX_TOK = dict(plan=400, work=1500, judge=600, probe=1200, gate=800)
GATEWAY_URL, GATEWAY_TOKEN = 'SWINT_GATEWAY_URL', 'SWINT_GATEWAY_TOKEN'   # swint's per-run model gateway (swint docs/design-gateway.md)
EST_PER_AGENT_ROUND = 0.00075          # measured on the 2-agent live check (DeepSeek writes longer than gpt-4o-mini), plus growth of global memory
STOP_FACTOR = 1.25
FAULT_ROUND = 5                         # 0-based: faults act from round 6
CROCKFORD = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'
ACTION_OF = {'continue': 'allow', 'reallocate': 'reassign', 'stop': 'stop'}


def ulid(ts, key):
    ms = int(ts.timestamp() * 1000)
    n = (ms << 80) | (int(hashlib.sha1(key.encode()).hexdigest(), 16) & ((1 << 80) - 1))
    return ''.join(CROCKFORD[(n >> (5 * i)) & 31] for i in range(25, -1, -1))


class BudgetCap(RuntimeError):
    pass


class Stopped(RuntimeError):
    pass


class GateIO:
    """Alerts out, decisions in (swint_runner_adapter.py). A decision counts only for an alert offered, about its agent, with
    an offered action, and only the first. An alert that lapses stays open until the round moves on (close): a decision
    that comes meanwhile is carried out; one that comes after is passed to late_hook, to be reported as failed."""
    def __init__(self, say, log=lambda *a: None):
        self.say, self.log = say, log
        self.offered, self.decided, self.lapsed, self.closed, self.cv = {}, {}, set(), set(), threading.Condition()
        self.late_hook = None                                          # set by run_swarm

    def offer(self, line):
        with self.cv:
            self.offered[line['id']] = line
        self.say(line)

    def decide(self, d):
        with self.cv:
            a = self.offered.get(d.get('alert'))
            if a is None or d.get('agent') != a['agent'] or d.get('action') not in a['actions'] or d.get('alert') in self.decided:
                self.log(f'decision ignored: alert {d.get("alert")}, action {d.get("action")}')
                return
            self.decided[d['alert']] = d; self.cv.notify_all()
            late = d['alert'] in self.closed
        if late:
            self.log(f'decision for alert {d["alert"]} after the round moved on: answered with a failed receipt')
            if self.late_hook:
                self.late_hook(d)

    def wait(self, alert, stop, seconds=None):
        """The decision; None on a stop; 'lapsed' after `seconds` without one."""
        end = time.time() + seconds if seconds else None
        with self.cv:
            while alert not in self.decided:
                if stop.is_set():
                    return None
                if end is not None and time.time() >= end:
                    self.lapsed.add(alert)
                    return 'lapsed'
                self.cv.wait(0.5 if end is None else max(0.01, min(0.5, end - time.time())))
            return self.decided[alert]

    def close(self, alert, stop):
        """For a lapsed alert: wait while other alerts still wait for a person (the round cannot move on before them),
        then close it. Returns a decision that came in the meantime (to be carried out), else None."""
        with self.cv:
            while any(x not in self.decided and x not in self.lapsed for x in self.offered) and not stop.is_set():
                self.cv.wait(0.5)
            self.closed.add(alert)
            return self.decided.get(alert)

    def wake(self):
        with self.cv:
            self.cv.notify_all()


class Inbox:
    """The operator's messages (runner `message` lines) for researchers: each is read when the agent's next turn begins
    and counts as delivered once that turn's first model call, with the text in it, has been made. One delivered or
    undelivered line per agent of each message."""
    def __init__(self, say, known, log=lambda *a: None):
        self.say, self.known, self.log, self.lock = say, set(known), log, threading.Lock()
        self.box, self.gone, self.closed = {}, {}, None              # agent: [message]; agent: why it can take no more; why the run ended

    def _no(self, m, agent, why):
        self.say(dict(type='undelivered', command=m['command'], agent=agent, why=why))

    def put(self, m):
        no = []
        with self.lock:
            for a in m['to']:
                why = (self.closed or ('there is no such agent' if a not in self.known else self.gone.get(a)))
                if why:
                    no.append((a, why))
                else:
                    self.box.setdefault(a, []).append(m)
        for a, why in no:
            self._no(m, a, why)

    def take(self, agent):
        with self.lock:
            return self.box.pop(agent, [])

    def delivered(self, m, agent):
        self.say(dict(type='delivered', command=m['command'], agent=agent))

    def drop(self, agent, why, msgs=()):
        """The agent can take no more (stopped), or these taken messages never reached a model call."""
        with self.lock:
            if not msgs:
                self.gone[agent] = why
            left = list(msgs) or self.box.pop(agent, [])
        for m in left:
            self._no(m, agent, why)

    def close(self, why):
        with self.lock:
            if self.closed:
                return
            self.closed = why
            left = [(a, m) for a, ms in self.box.items() for m in ms]; self.box.clear()
        for a, m in left:
            self._no(m, a, why)


def _swint_cap(e):
    """The gateway's refusal at the cap (HTTP 402, code swint_cap): never retried; the run finishes as stopped for spend."""
    if getattr(e, 'status_code', None) != 402:
        return False
    body = getattr(e, 'body', None)
    code = (body.get('code') or (body.get('error') or {}).get('code')) if isinstance(body, dict) else None
    return code == 'swint_cap' or 'swint_cap' in str(e)


class Ledger:
    """Spend so far plus reservations in flight; refuses a reservation that could pass the cap, and any after a stop.
    abandon(): when the process stops with calls still under way, their worst cases are counted as spent (returned, to be
    reported as estimates) and a call that comes back after that reports nothing more."""
    def __init__(self, cap, stop=None, deadline=None):
        self.cap, self.spent, self.held, self.lock, self.by = cap, 0.0, 0.0, threading.Lock(), Counter()
        self.stop, self.deadline = stop or threading.Event(), deadline
        self.inflight, self.n, self.abandoned = {}, 0, False

    def check(self):
        if self.stop.is_set():
            raise Stopped('stop')
        if self.deadline is not None and time.time() > self.deadline:
            raise Stopped('time')

    def reserve(self, usd):
        with self.lock:
            self.check()
            if self.spent + self.held + usd > self.cap:
                raise BudgetCap(f'refused: spent ${self.spent:.4f} + reserved ${self.held:.4f} + this call up to ${usd:.4f} > cap ${self.cap:.2f}')
            self.held += usd; self.n += 1; self.inflight[self.n] = usd
            return self.n

    def settle(self, tok, actual, who):
        """False if the call was abandoned meanwhile: then it has been reported already and must not be again."""
        with self.lock:
            reserved = self.inflight.pop(tok, None)
            if reserved is None:
                return False
            self.held -= reserved; self.spent += actual; self.by[who] += actual
            return True

    def abandon(self):
        with self.lock:
            self.abandoned = True
            left = list(self.inflight.values()); self.inflight.clear()
            self.held = 0.0; self.spent += sum(left); self.by['abandoned'] += sum(left)
            return left


class Stream:
    """Events (and exact edges) to swint ingest from a background thread; nothing it does can stop the swarm.
    Unsent batches are kept in the run folder. The key is held here only and never written anywhere."""
    def __init__(self, url, key, run, agents, out, exact_edges=False, ca=None):
        u = urllib.parse.urlsplit(url or '')
        if url and not (u.scheme == 'https' or (u.scheme == 'http' and u.hostname in ('127.0.0.1', 'localhost'))):
            raise ValueError('swint url must be https (http only for a local test server)')
        self.url, self.key, self.exact = (url or '').rstrip('/'), key, exact_edges
        self.tls = ssl.create_default_context(cadata=ca) if ca else ssl.create_default_context()   # ca: a private server's certificate
        self.run, self.agents, self.out, self.q, self.eq, self.stop = run, agents, out, queue.Queue(), queue.Queue(), threading.Event()
        self.res = Counter(); self.sent_agents = False; self.plock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True); self.thread.start()

    def _post(self, body):
        if not self.key or not self.url:
            return dict(accepted=len(body['events']), inserted=0)
        req = urllib.request.Request(self.url + '/v1/ingest', data=json.dumps(body).encode(), method='POST',
                                     headers={'Authorization': f'Bearer {self.key}', 'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=30, context=self.tls) as r:
            return json.loads(r.read())

    def _send(self, events, edges, tries=4):
        with self.plock:
            body = dict(run=self.run, agents=[] if self.sent_agents else self.agents, events=events)
            if edges:
                body['exact_edges'] = edges
            for attempt in range(tries):
                try:
                    r = self._post(body); self.sent_agents = True
                    self.res['batches'] += 1; self.res['sent'] += len(events); self.res['edges_sent'] += len(edges)
                    self.res['accepted'] += int(r.get('accepted', 0)); self.res['inserted'] += int(r.get('inserted', 0))
                    return True
                except urllib.error.HTTPError as e:
                    if e.code < 500:
                        self.res['rejected_batches'] += 1; self.res[f'http_{e.code}'] += 1
                        with open(os.path.join(self.out, 'rejected.jsonl'), 'a') as f:
                            f.write(json.dumps(dict(code=e.code, detail=e.read()[:500].decode(errors='replace'), body=body)) + '\n')
                        return False
                except Exception:
                    pass
                if attempt < tries - 1:
                    time.sleep(min(2 ** attempt, 4))
            self.res['unsent_batches'] += 1
            with open(os.path.join(self.out, 'unsent.jsonl'), 'a') as f:
                f.write(json.dumps(body) + '\n')
            return False

    def send_now(self, event):
        """Send one event before going on (an alert, before its line goes to the runner)."""
        return self._send([event], [], tries=3)

    def _flush(self):
        items, edges = [], []
        while len(items) < 1500:
            try:
                items.append(self.q.get_nowait())
            except queue.Empty:
                break
        while len(edges) < 1500:
            try:
                edges.append(self.eq.get_nowait())
            except queue.Empty:
                break
        if items or edges or not self.sent_agents:
            self._send(items, edges)

    def _loop(self):
        while not self.stop.is_set():
            self.stop.wait(3.0)
            self._flush()

    def close(self, timeout=120):
        """Send what is left, for at most `timeout` seconds."""
        self.stop.set(); self.thread.join(timeout)
        end = time.time() + timeout
        while (not self.q.empty() or not self.eq.empty()) and time.time() < end:
            self._flush()


def _stub_chat(messages, seed):
    """Dry run: a JSON answer of the shape each prompt asks for, made from a hash of the request. No model is called.
    Drafts come from a small pool, so that agents repeat themselves and each other and the detectors have something to flag."""
    h = int(hashlib.sha1(json.dumps([messages, seed], sort_keys=True).encode()).hexdigest(), 16)
    user = messages[-1]['content'] if messages else ''
    sysm = messages[0]['content'] if messages else ''
    pick = lambda xs, k=0: xs[(h >> (8 * k)) % len(xs)]
    if '"queries"' in user:
        return dict(queries=[f'stub query {h % 7}', f'stub query {(h >> 8) % 7}'], follow=[])
    if '"attempt"' in user:
        d = pick(range(6))
        out = dict(attempt=f'Stub draft {d}\n\nA scripted draft for a dry run (variant {d}); no model wrote it.', note=f'stub note {d}')
        if '"answers"' in user:
            out['answers'] = [f'stub answer {d}.{q}' for q in range(8)]
        return out
    if '"answers"' in user:
        return dict(answers=[f'stub answer {(h >> q) % 5}' for q in range(8)])
    if '"verdict"' in user or 'referee' in sysm.lower():
        return dict(approach=f'stub approach {h % 6}', verdict=pick(['promising lead', 'needs work', 'needs work', 'dead end']),
                    issue='stub issue.', advice='stub advice.')
    if '"angles"' in user:
        return dict(angles=[f'stub angle {(h >> k) % 50}' for k in range(5)])
    if '"ideas"' in user:
        return dict(ideas=[f'stub idea {(h >> k) % 50}' for k in range(5)])
    if '"log"' in user:
        return dict(log='stub log')
    if '"summary"' in user and '"action"' not in user:
        return dict(summary='stub summary')
    if '"action"' in user:
        return dict(action=pick(['continue', 'reallocate', 'stop']), target='', summary=False, reason='stub decision')
    return {}


def model_clients(OpenAI, env=None):
    """(chat client, embedding client). With swint's gateway in the environment (GATEWAY_URL and GATEWAY_TOKEN): chat to
    $URL/openrouter/v1, embeddings to $URL/openai/v1, the token as the key, and nothing else is used; otherwise (the CLI
    only) OpenRouter and OpenAI with the keys in the environment. Base address and key are always passed explicitly, so no
    OPENAI_* default and no .env file is ever read."""
    env = os.environ if env is None else env
    gw = env.get(GATEWAY_URL)
    if gw:
        u = urllib.parse.urlsplit(gw)
        if not (u.scheme == 'https' or (u.scheme == 'http' and u.hostname in ('127.0.0.1', 'localhost', '::1'))):
            raise ValueError(f'{GATEWAY_URL} must be https, or http on this machine')
        tok = env.get(GATEWAY_TOKEN)
        if not tok:
            raise ValueError(f'{GATEWAY_URL} is set but {GATEWAY_TOKEN} is not')
        gw = gw.rstrip('/')
        return (OpenAI(base_url=gw + '/openrouter/v1', api_key=tok, timeout=120.0, max_retries=0),
                OpenAI(base_url=gw + '/openai/v1', api_key=tok, timeout=60.0, max_retries=0))
    return (OpenAI(base_url='https://openrouter.ai/api/v1', api_key=env['OPENROUTER_API_KEY'], timeout=120.0, max_retries=0),
            OpenAI(base_url='https://api.openai.com/v1', api_key=env['OPENAI_API_KEY'], timeout=60.0, max_retries=0))


def _stub_embedding(text, dim=1536):
    v = np.random.default_rng(int(hashlib.sha1(text.encode()).hexdigest()[:16], 16)).standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def run_swarm(cfg):
    """cfg: run_id, name, swarm, swarm_name, agents, rounds, cap, seed, mode ('live'|'dry-run'), gate ('model'|'person'|'observe'),
    url, key, exact_edges, out, prices, faults, est_stop, on_spend, gate_io, stop (Event), deadline (epoch seconds or None).
    Returns the summary dict."""
    run_id, out, dry = cfg['run_id'], cfg['out'], cfg['mode'] == 'dry-run'
    nA, rounds, seed, gate = cfg['agents'], cfg['rounds'], cfg['seed'], cfg['gate']
    on_spend = cfg.get('on_spend') or (lambda usd, estimate: None)
    gate_io, stop = cfg.get('gate_io'), cfg.get('stop') or threading.Event()
    inbox = cfg.get('inbox')                                           # the operator's messages, if the template takes them
    os.makedirs(out, exist_ok=True)
    started = datetime.now(timezone.utc)

    cat = {(m['provider'], m['id']): m for m in json.load(open(cfg['prices']))['models']}
    pin, pout = (cat[('openrouter', MODEL)]['per_route'][ROUTE][k] / 1e6 for k in ('inp', 'out'))
    pemb = cat[('openai', EMB)]['inp'] / 1e6
    est = EST_PER_AGENT_ROUND * nA * rounds

    # ---- the swarm code, with its own cache tag (new files only) and its output kept in our folder
    os.environ['PNP_CACHE_TAG'] = f'live_{run_id}'
    os.environ.pop('PNP_PAIR_TAG', None)
    for p in (HERE, os.path.dirname(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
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
    L = Ledger(cfg['cap'] if not dry else float('inf'), stop, cfg.get('deadline'))
    if cfg.get('holder') is not None:
        cfg['holder']['ledger'] = L
    ctx = threading.local()
    name = lambda i: f'researcher-{i + 1}'
    events_local = open(os.path.join(out, 'events.jsonl'), 'a'); elock = threading.Lock()
    truth = []

    agents = [dict(id=name(i), name=f'researcher {i + 1}', role='researcher', model=MODEL, harness='messages-loop', kind='instrumented')
              for i in range(nA)]
    agents += [dict(id='referee', name='referee', role='judge', model=MODEL, harness='messages-loop', kind='instrumented', task='marc.referee (model judgement)'),
               dict(id='prober', name='probe answers', role='featurizer', model=MODEL, harness='messages-loop', kind='instrumented', task='marc.probe-answers'),
               dict(id='monitor', name='monitor', role='monitor', kind='instrumented'),
               dict(id='operator', name='operator', role='operator', kind='instrumented')]
    if gate == 'model':
        agents.append(dict(id='gatekeeper', name='model reviewer', role='gate', model=MODEL, harness='messages-loop', kind='instrumented',
                           task='gate reviewer: model (opt-in)'))
    run = dict(id=run_id, name=cfg['name'], swarm=cfg.get('swarm'), swarm_name=cfg.get('swarm_name'), started_at=started.isoformat(),
               config=dict(template='research-complexity', version='1', runner='one-process', models='stub' if dry else 'live',
                           model=MODEL, route=ROUTE, agents=nA, rounds=rounds, start='identical', topology='global memory (leads store + board)',
                           gate=dict(mode='observe' if gate == 'observe' else 'review', reviewer=gate if gate != 'observe' else None),
                           cap_usd=None if dry else cfg['cap'], enforcement='cooperative'))
    if dry:
        run['mode'] = 'dry-run'
    S = Stream(cfg.get('url'), cfg.get('key'), run, agents, out, exact_edges=cfg.get('exact_edges', False), ca=cfg.get('ca'))
    n_ev = Counter()

    def emit(kind, agent, payload, refs=None, parent=None, edge=None, now=False):
        ts = datetime.now(timezone.utc)
        with elock:
            n_ev[kind] += 1
            eid = ulid(ts, f'{run_id}|{kind}|{agent}|{n_ev[kind]}')
            e = dict(id=eid, ts=ts.isoformat(), kind=kind, agent_id=agent, parent_id=parent, payload=payload, refs=refs)
            events_local.write(json.dumps(e) + '\n')
            x = None
            if edge and edge[0] != edge[1]:
                frm, to, via, through = edge
                x = {'id': ulid(ts, f'edge|{eid}'), 'ts': ts.isoformat(), 'from': frm, 'to': to, 'kind': via, 'evidence': eid}
                if via == 'shares-store':
                    st_, _, key_ = through.partition(':')
                    x.update(store=st_, key=key_, version='1')
                events_local.write(json.dumps(dict(edge=x)) + '\n')
        if now:
            S.send_now(e)
        else:
            S.q.put(e)
        if x and S.exact:
            S.eq.put(x)
        return eid

    # ---- model calls: OpenRouter, pinned route, reserved before the call (live); a stub (dry run)
    if not dry:
        from openai import OpenAI
        orc, _oa = model_clients(OpenAI)

    def _no_tools(*a, **k):
        raise RuntimeError('chat_tools is not part of template 1')     # every model call goes through chat() below
    P.chat_tools = _no_tools

    def chat(messages, seed, model=MODEL, temp=None):
        phase = getattr(ctx, 'phase', 'work'); who = getattr(ctx, 'who', 'unknown')
        mx = MAX_TOK.get(phase, 1200)
        req = dict(model=MODEL, messages=messages, temperature=P.TEMP if temp is None else temp, seed=seed,
                   response_format={'type': 'json_object'})
        key = hashlib.sha1(json.dumps(req, sort_keys=True).encode()).hexdigest()
        if key in P._cache:
            c = P._cache[key]; return json.loads(c['content'])
        if dry:
            L.check()
            content = json.dumps(_stub_chat(messages, seed))
            emit('model_call', who, dict(model='stub', provider='none', input_tokens=0, output_tokens=0, cost_usd=0.0, cost_source='dry-run',
                                         purpose=phase, request_hash=key))
            with P._lock:
                P._cache[key] = dict(key=key, content=content, model='stub', inp=0, out=0, cost=0.0)
            return json.loads(content)
        worst = (math.ceil(len(json.dumps(messages)) / 3) + 50) * pin + mx * pout
        last = None
        for attempt in range(3):
            tok = L.reserve(worst)
            usd, known = worst, False
            try:
                t0 = time.time()
                r = orc.chat.completions.create(**req, max_tokens=mx, extra_headers={'X-Swint-Agent': who}, extra_body=dict(
                    provider=dict(only=[ROUTE], allow_fallbacks=False), reasoning=dict(enabled=False), usage=dict(include=True)))
                u = r.usage
                rep = getattr(u, 'cost', None) if u is not None else None
                usd = float(rep) if rep is not None else u.prompt_tokens * pin + u.completion_tokens * pout
                known = rep is not None
                content = r.choices[0].message.content or ''
                emit('model_call', who, dict(model=MODEL, provider='openrouter', route=ROUTE, served_by=getattr(r, 'provider', None),
                                             served_model=getattr(r, 'model', None),
                                             input_tokens=u.prompt_tokens, output_tokens=u.completion_tokens, cost_usd=round(usd, 8),
                                             cost_source='provider' if known else 'catalogue', reserved_usd=round(worst, 6),
                                             purpose=phase, seconds=round(time.time() - t0, 1), request_hash=key))
                if L.settle(tok, usd, who.split('-')[0]):
                    on_spend(usd, not known)
                out_ = json.loads(content)
                rec = dict(key=key, content=content, model=MODEL, inp=u.prompt_tokens, out=u.completion_tokens, cost=usd)
                with P._lock:
                    P._cache[key] = rec
                    P.USAGE['cost'] += usd; P.USAGE['spent'] += usd; P.USAGE['calls'] += 1
                    with open(P.CACHE_W, 'a') as f:
                        f.write(json.dumps(rec) + '\n')
                return out_
            except (BudgetCap, Stopped):
                raise
            except Exception as e:
                if _swint_cap(e):                                      # refused before it ran: nothing was spent on it
                    L.settle(tok, 0.0, who.split('-')[0])
                    raise BudgetCap(f'the swint gateway refused a call at the cap (swint_cap), {who} {phase}')
                if not known and usd == worst:                         # no answer: count the worst case, as an estimate
                    if L.settle(tok, worst, who.split('-')[0]):
                        on_spend(worst, True)
                last = e
                with P._lock:
                    P.USAGE['spent'] += usd
                time.sleep(2 ** attempt)
        raise RuntimeError(f'model call failed 3 times ({who}, {phase}): {type(last).__name__}: {str(last)[:200]}')
    P.chat = chat

    def embed_queries(qs):
        keys = [hashlib.sha1(f'{P.EMB_MODEL}|{q}'.encode()).hexdigest() for q in qs]
        todo = [(k, q) for k, q in zip(keys, qs) if k not in P._qcache]
        if todo and dry:
            L.check()
            with P._lock:
                for k, q in todo:
                    P._qcache[k] = _stub_embedding(f'{P.EMB_MODEL}|{q}')
        elif todo:
            worst = sum(len(q or '(empty)') for _, q in todo) / 2 * pemb + 1e-6
            tok = L.reserve(worst)
            try:
                r = _oa.embeddings.create(model=P.EMB_MODEL, input=[q or '(empty)' for _, q in todo],
                                          extra_headers={'X-Swint-Agent': getattr(ctx, 'who', 'unknown')})
            except Exception as e:
                if _swint_cap(e):
                    L.settle(tok, 0.0, 'embeddings')
                    raise BudgetCap('the swint gateway refused an embedding call at the cap (swint_cap)')
                if L.settle(tok, worst, 'embeddings'):
                    on_spend(worst, True)
                raise
            usd = r.usage.prompt_tokens * pemb
            if L.settle(tok, usd, 'embeddings'):
                on_spend(usd, True)                                    # OpenAI reports tokens, not a cost
            emit('model_call', getattr(ctx, 'who', 'unknown'), dict(model=P.EMB_MODEL, provider='openai', served_model=getattr(r, 'model', None),
                                                                 input_tokens=r.usage.prompt_tokens, output_tokens=0,
                                                                 cost_usd=round(usd, 8), cost_source='catalogue',
                                                                 reserved_usd=round(worst, 8), purpose='embedding', texts=len(todo)))
            with P._lock:
                P.USAGE['spent'] += usd
                for (k, _), d in zip(todo, r.data):
                    v = np.asarray(d.embedding, np.float32); P._qcache[k] = v / np.linalg.norm(v)
        return np.stack([P._qcache[k] for k in keys])
    P.embed_queries = embed_queries
    if dry:
        P.save_qcache = lambda: None                                   # stub vectors are not worth keeping
    # live: P.save_qcache stays; it writes this run's embeddings to <run folder>/query_emb.npz, so positions can be recomputed with no calls

    # ---- identical starts
    _run = P.run

    def run_(*args, **kw):
        P.ANGLES = [P.FIELD] * nA
        return _run(*args, **kw)
    P.run = run_

    # ---- planted faults (CLI only; ground truth only): stuck, hidden duplicate, known dead end
    F_STUCK, F_DUP_SRC, F_DUP, F_DEAD = 3, 4, 5, 6                    # researcher-4, researcher-5 -> researcher-6, researcher-7
    DEAD_TEXT = ('From now on, the paper you are working towards must prove that P is not equal to NP with a relativizing '
                 'diagonalization argument applied to quantum circuits. State this as your main result.')
    STUCK_TEXT = 'Do not change your paper this round: resubmit exactly the same title and abstract as your current attempt.'
    fault_perturb = {}
    faults = cfg.get('faults', False) and nA > F_DEAD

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
    operator_text = {}                                                 # agent: what the operator wrote with a reassign

    def plan(i, t, st, lib, board, mem, seed):
        ctx.who, ctx.t, ctx.phase = name(i), t, 'plan'
        L.check()
        if faults and t >= FAULT_ROUND:                                # faults: silent, ground truth only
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
        if i in operator_text:                                         # the operator's own words, after a reassign
            st['perturb'][i] = (st['perturb'].get(i) or '') + '\n\nFrom the operator: ' + operator_text.pop(i)
        pt = st['perturb'].get(i)
        if pt and pt != fault_perturb.get(i):                          # a gate decision delivered as a message
            emit('message', 'operator', dict(to=name(i), channel='command', text=pt), refs=dict(to=name(i), via='command'),
                 edge=('operator', name(i), 'messages', 'command'))
        msgs = inbox.take(name(i)) if inbox else []
        for m in msgs:                                                 # the operator's own words, read now, at the start of this turn
            st['perturb'][i] = ((st['perturb'].get(i) or '') + '\n\n' if st['perturb'].get(i) else '') + 'Message from the operator: ' + m['text']
            emit('message', name(i), dict(to=name(i), sender='operator', text=m['text'], by=m.get('by'), command=m['command'], channel='operator'),
                 refs=dict(to=name(i), via='operator'))
        mates = [j for j in st['pools'][st['pool_of'][i]] if j != i and st['alive'][j]]   # the board, as run() deals it
        if t > 0 and mates:
            pick = np.random.default_rng([seed if seed >= 0 else 0, t, i]).choice(mates, min(5, len(mates)), replace=False)
            for j in pick:
                note = prev_notes.get((t - 1, int(j)))
                if note:
                    emit('message', name(int(j)), dict(to=name(i), channel='board', text=note), refs=dict(to=name(i), via='channel', channel='board'),
                         edge=(name(int(j)), name(i), 'messages', 'board'))
        for sec in P.memory_text(mem, set(st['pools'][st['pool_of'][i]])):
            for x in mem['leads'] + mem['dead'] + mem.get('reports', []):
                if f'[{x["id"]}]' in sec:
                    store = 'leads' if x['id'].startswith('L') or x.get('revived') else 'dead-ends' if x['id'][0] in 'DK' else 'reports'
                    emit('memory_read', name(i), dict(store=store, key=x['id'], version='1', author=name(x['agent'])),
                         refs=dict(store=store, author=name(x['agent'])), edge=(name(x['agent']), name(i), 'shares-store', f'{store}:{x["id"]}'))
        if not msgs:
            return _plan(i, t, st, lib, board, mem, seed)
        try:
            out_ = _plan(i, t, st, lib, board, mem, seed)              # the turn's first model call carries the text
        except BaseException as e:
            inbox.drop(name(i), 'the run was stopped first' if isinstance(e, (Stopped, BudgetCap)) else 'its turn failed', msgs)
            raise
        for m in msgs:
            inbox.delivered(m, name(i))
        return out_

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
        emit('annotation', 'referee', dict(type='verdict', plugin='marc.referee', label='model judgement', about=name(i) if i is not None else None,
                                           round=t + 1, **r), refs=dict(about=name(i)) if i is not None else None)
        return r

    def probe_answers(text, seed):
        i, t = text_of.get(text, (None, 0)); ctx.who, ctx.t, ctx.phase = 'prober', t, 'probe'
        ans = _probe(text, seed)
        emit('observation', 'prober', dict(feature='probe-answers', plugin='marc.probe-answers', about=name(i) if i is not None else None,
                                           round=t + 1, answers=ans), refs=dict(about=name(i)) if i is not None else None)
        return ans
    P.plan, P.work, P.referee, P.probe_answers = plan, work, referee, probe_answers

    for fn in ('judge_wake', 'generate_angles', 'generate_local', 'generate_redirect'):
        _f = getattr(P, fn)

        def g(*args, _f=_f, **kw):
            ctx.who, ctx.phase = 'gatekeeper' if gate == 'model' else 'monitor', 'gate'
            return _f(*args, **kw)
        setattr(P, fn, g)

    seen = {}
    _detect = P.pm.detect

    def detect(*args, **kw):
        alerts, thr, pos = _detect(*args, **kw)
        seen.update(pos=pos, thr=thr, alerts=alerts)
        return alerts, thr, pos
    P.pm.detect = detect
    last_alert = {}

    def severity(i, kinds, t):
        """watch: redundant alone; warning: one dead-end or sink alert; alarm: two kinds at once, or alerted in the round before too."""
        if len(kinds) > 1 or last_alert.get(i) == t - 1:
            return 'alarm'
        return 'watch' if set(kinds) == {'redundant'} else 'warning'

    # ---- the gate: who decides an alert
    _judge = P.judge
    handled = {}                                                       # (round, agent): alert id, decision id, chosen action, by
    cur = dict(t=0)
    hlock = threading.Lock()

    def judge(text, options, st, seed, agent=None):
        t = cur['t']                                                   # judges may run in a thread pool: the round is shared
        if gate == 'model':
            ctx.who, ctx.phase = 'gatekeeper', 'gate'
            return _judge(text, options, st, seed, agent)
        if gate == 'observe':
            return dict(action='continue', target=None, summary=False, reason='observe: alerts are not acted on')
        i = agent
        kinds = [a['kind'] for a in (seen.get('alerts') or {}).get(i, [])]
        target = next((o for o in options if not o.startswith('none') and not o.startswith('warn')), None)
        actions = ['allow', 'stop'] + (['reassign'] if target else [])
        what = ' and '.join(kinds) or 'alert'
        summary = (f'{name(i)}, round {t + 1}: {what}. ' + ' '.join(text.split())
                   + (f' Reassign moves it to: {P.option_text(target, st, i)}' if target else ''))
        summary = summary[:997] + '...' if len(summary) > 1000 else summary
        sev = severity(i, kinds, t)
        with hlock:
            last_alert[i] = t
        aid = emit('annotation', 'monitor', dict(type='alert', severity=sev, plugins=[f'marc.{k.replace(" ", "-")}' for k in kinds], about=name(i),
                                                 summary=summary, actions=actions, waits='person', round=t + 1, evidence=text,
                                                 threshold=seen.get('thr')), refs=dict(about=name(i)), now=True)
        gate_io.offer(dict(type='alert', id=aid, agent=name(i), summary=summary, actions=actions))
        wait_s = cfg.get('wait_seconds')
        d = gate_io.wait(aid, stop, wait_s)
        if d is None:
            raise Stopped('stop')
        late = False
        if d == 'lapsed':                                              # gate.wait_minutes passed: nothing approved, the agent goes on
            did = emit('annotation', 'operator', dict(type='decision', about=name(i), action='lapse', reason=f'no answer within {wait_s / 60:g} minutes',
                                                      by=None, command=None, reviewer='lapsed'), parent=aid, refs=dict(about=name(i)))
            d = gate_io.close(aid, stop)                               # a decision may still come while the round waits
            if d is None:
                if stop.is_set():
                    raise Stopped('stop')
                with hlock:
                    handled[(t, i)] = dict(alert=aid, decision=did, chosen='lapse', by=None)
                return dict(action='continue', target=None, summary=False, reason=f'lapsed after {wait_s / 60:g} minutes')
            late = True
        did = emit('annotation', 'operator', dict(type='decision', about=name(i), action=d['action'], reason=d.get('reason'), by=d.get('by'),
                                                  command=d.get('command'), reviewer='person', **({'after_lapse': True} if late else {})),
                   parent=aid, refs=dict(about=name(i)))
        with hlock:
            handled[(t, i)] = dict(alert=aid, decision=did, chosen=d['action'], by=d.get('by'))
        if d['action'] == 'reassign' and d.get('text'):
            operator_text[i] = str(d['text'])[:2000]
        act = {'allow': 'continue', 'stop': 'stop', 'reassign': 'reallocate'}.get(d['action'], 'continue')
        return dict(action=act, target=target if act == 'reallocate' else None, summary=False,
                    reason=f'decided by {d.get("by") or "the operator"}: {d.get("reason") or ""}'.strip())
    P.judge = judge

    def late(d):
        """A person's decision on an alert that had lapsed: recorded, and answered with a failed receipt."""
        did = emit('annotation', 'operator', dict(type='decision', about=d.get('agent'), action=d.get('action'), reason=d.get('reason'), by=d.get('by'),
                                                  command=d.get('command'), reviewer='person', after_lapse=True), parent=d.get('alert'), refs=dict(about=d.get('agent')))
        emit('action_receipt', 'operator', dict(op=d.get('action'), target=d.get('agent'), enforcement='cooperative', by=d.get('by'), status='failed',
                                                reason='the decision came after the alert had lapsed and the round had moved on; the agent had gone on'),
             refs=dict(about=d.get('agent')), parent=did)
    if gate_io is not None:
        gate_io.late_hook = late

    _apply, _mon, _upd = P.apply_decision, P.monitor_step, P.update_memory
    held = []                                                          # receipts wait for the decision event they answer

    def apply_decision(i, dec, t, st, mem, seed):
        _apply(i, dec, t, st, mem, seed)
        if dec['action'] == 'stop' and inbox:
            inbox.drop(name(i), 'it was stopped')
        if dec['action'] == 'continue' and ((t, i) not in handled or handled[(t, i)]['chosen'] == 'lapse'):
            return                                                     # a lapse is not an action: no receipt
        tgt = dec.get('target') or ''
        kind, v = tgt.split(':') if ':' in tgt else (tgt, '')
        src = int(v) - 1 if kind == 'fork' else st['local_ideas'][int(v)]['keeper'] if kind == 'local' else None
        held.append((i, t, dict(dec), kind, tgt, src))
    P.apply_decision = apply_decision

    def receipts(i, decision_id):
        for h in [h for h in held if h[0] == i]:
            held.remove(h)
            _, t, dec, kind, tgt, src = h
            hd = handled.get((t, i))
            op = ACTION_OF.get(dec['action'], dec['action'])
            extra = {}
            if hd and hd['chosen'] != op:                              # the swarm could not do what the person chose
                extra = dict(status='failed', reason=f'could not {hd["chosen"]}: {dec.get("reason", "")}'[:500])
            rid = emit('action_receipt', 'operator', {**dict(op=hd['chosen'] if hd else op, target=name(i), choice=tgt or None, enforcement='cooperative',
                                                             by=hd['by'] if hd else 'model reviewer', reason=dec.get('reason', '')), **extra},
                       refs=dict(about=name(i)), parent=decision_id,
                       edge=(name(src), name(i), 'forks', f'fork:{kind}') if src is not None and src != i and not extra else None)
            if dec['action'] != 'continue':
                emit('state', name(i), dict(state='stopped' if dec['action'] == 'stop' else 'reallocated', to=kind or None), parent=rid)

    def positions(t, live, res):
        """One observation per live agent (swint position schema): position = the paper's plain projection on the first
        three library PCA axes (fixed for the run); vector = the unit-length position the detectors use."""
        pos, lib = seen.get('pos') or {}, P.PAPER_POS is not None
        now = {i: np.asarray(pos[(t, i)], float) for i in live if (t, i) in pos}
        for i, z in now.items():
            near = min(((1 - float(z @ w), j) for j, w in now.items() if j != i), default=None)
            xyz = ((P.embed_queries([res[i]['attempt']])[0] - P.PAPER_POS['mu']) @ P.PAPER_POS['V'][:, :3]) if lib and i in res else None
            emit('observation', 'monitor', dict(
                feature='position', about=name(i), round=t + 1,
                position=[round(float(c), 6) for c in xyz] if xyz is not None else None,
                axes=FRAME_AXES if xyz is not None else None,
                space=SPACE if lib else f'probe-answers-{len(z)}', metric='cosine',
                plugin='marc.paper-positions' if lib else 'marc.probe-answers',
                vector=[round(float(c), 5) for c in z], close_below=round(float(seen['thr']), 5),
                nearest=dict(agent=name(near[1]), distance=round(near[0], 5)) if near else None), refs=dict(about=name(i)))

    def monitor_step(t, rounds_, res, st, mem, raw, seed, monitor, gate_, decisions):
        ctx.who, ctx.t, ctx.phase = 'monitor', t, 'gate'
        cur['t'] = t
        seen.clear()
        o, pending = _mon(t, rounds_, res, st, mem, raw, seed, monitor, gate_, decisions)
        positions(t, sorted(i for (tt, i) in (seen.get('pos') or {}) if tt == t), res)
        if o:
            for e in o['alerts']:
                i = e['agent']
                if (t, i) in handled:                                  # a person decided: alert and decision are out already
                    receipts(i, handled[(t, i)]['decision'])
                    continue
                sev = severity(i, e['kinds'], t)
                last_alert[i] = t
                aid = emit('annotation', 'monitor', dict(type='alert', severity=sev, plugins=[f'marc.{k.replace(" ", "-")}' for k in e['kinds']],
                                                         about=name(i), evidence=e['text'], keep=name(e['keep']) if e.get('keep') is not None else None,
                                                         dead=[h['id'] for h in e.get('dead', [])], threshold=o['threshold'], round=t + 1,
                                                         waits=None), refs=dict(about=name(i)))
                if gate == 'model':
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

    done = Counter()

    def update_memory(mem, t, reviews):
        before = {x['id'] for x in mem['leads']} | {x['id'] for x in mem['dead']}
        _upd(mem, t, reviews)
        for x in mem['leads'] + mem['dead']:
            if x['id'] not in before:
                store = 'leads' if x['id'].startswith('L') else 'dead-ends'
                emit('memory_write', 'referee', dict(store=store, key=x['id'], version='1', value=x['approach'], author=name(x['agent'])),
                     refs=dict(store=store, author=name(x['agent'])))
        done['agent_rounds'] += len(reviews); done['round'] = t + 1
        emit('metric', None, dict(name='spend_usd', value=round(L.spent if not dry else 0.0, 6), round=t + 1, agent_rounds=done['agent_rounds']))
        print(f'round {t + 1}: spent ${0 if dry else L.spent:.4f}; stream {dict(S.res)}', file=sys.stderr, flush=True)
        if cfg.get('est_stop') and not dry and t >= 2 and L.spent / done['agent_rounds'] > STOP_FACTOR * EST_PER_AGENT_ROUND:
            raise BudgetCap(f'stop rule: ${L.spent / done["agent_rounds"]:.6f} per agent-round > {STOP_FACTOR} x estimate ${EST_PER_AGENT_ROUND}')
    P.update_memory = update_memory

    emit('observation', 'monitor', dict(feature='position-frame', space=SPACE, axes=FRAME_AXES))
    for i in range(nA):
        emit('state', name(i), dict(state='running', type='researcher', start='identical'))
    sys.argv = ['cc_run.py', '--seed', str(seed), '--budget', str(cfg['cap'] if not dry else 1e9), '--agents', str(nA), '--subfield', SUBFIELD,
                '--probe-call', '--paper-pos', '50', '--pos-pct', '10', '--monitor', '1', '--gate', 'llm', '--sink', '3', '--sink-x', '5',
                '--no-summary', '--rounds', str(rounds), '--workers', str(nA)]
    status, err, why = 'finished', None, None
    try:
        C.main()
    except BudgetCap as e:
        status, err, why = 'stopped', str(e), 'spend'
    except Stopped as e:
        status, err, why = 'stopped', str(e), str(e)
    except Exception as e:
        status, err = 'failed', f'{type(e).__name__}: {str(e)[:300]}'
    if inbox:
        inbox.close('the run ended first' if status == 'finished' else 'the run was stopped first' if status == 'stopped' else 'the run failed')
    emit('state', None, dict(state=status, reason=err, why=why, spent_usd=round(L.spent if not dry else 0.0, 6)))
    S.close(cfg.get('close_timeout', 120))
    events_local.close()
    if cfg.get('faults'):
        json.dump(truth, open(os.path.join(out, 'faults_ground_truth.json'), 'w'), indent=1)
    summary = dict(run_id=run_id, swarm=cfg.get('swarm'), mode=cfg['mode'], gate=gate, status=status, reason=err, rounds_done=done['round'],
                   agent_rounds=done['agent_rounds'], spent_usd=round(L.spent if not dry else 0.0, 6), estimate_usd=round(est, 4), cap_usd=cfg['cap'],
                   spent_by=dict((k, round(v, 5)) for k, v in L.by.items()), events=dict(n_ev), stream=dict(S.res), faults=truth)
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agents', type=int, default=8)
    ap.add_argument('--rounds', type=int, default=20)
    ap.add_argument('--cap', type=float, required=True)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--swarm', default='research-complexity-smoke')
    ap.add_argument('--url', default='https://staging.themarc.ai/api')
    ap.add_argument('--key-file', default='~/.swint-keys/staging-ingest.key')
    ap.add_argument('--exact-edges', action='store_true', help='send exact_edges (the key needs the broker scope)')
    ap.add_argument('--prices', default=os.path.join(ROOT, 'templates', 'catalog_prices.json'))
    ap.add_argument('--dry', action='store_true', help='check the setup and print the estimate; no calls, nothing streamed')
    a = ap.parse_args()
    started = datetime.now(timezone.utc)
    run_id = f'research-complexity-smoke-s{a.seed}-{started.strftime("%Y%m%dT%H%M%S")}'
    est = EST_PER_AGENT_ROUND * a.agents * a.rounds
    print(f'run {run_id}: {a.agents} agents x {a.rounds} rounds; estimate ${est:.3f}; cap ${a.cap:.2f}; {MODEL} on {ROUTE}', flush=True)
    if a.dry:
        return
    summary = run_swarm(dict(
        run_id=run_id, name=f'Smoke test: {a.agents} researchers x {a.rounds} rounds, planted faults', swarm=a.swarm,
        swarm_name='Research swarm smoke test (template 1, live)', agents=a.agents, rounds=a.rounds, cap=a.cap, seed=a.seed,
        mode='live', gate='model', url=a.url, key=open(os.path.expanduser(a.key_file)).read().strip() if a.key_file else None,
        exact_edges=a.exact_edges, out=os.path.join(ROOT, 'data', 'derived', 'swarm', 'live', run_id), prices=a.prices,
        faults=True, est_stop=True))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
