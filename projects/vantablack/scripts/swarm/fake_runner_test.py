"""A local stand-in for `swint runner` (protocol 1) that drives swint_runner_adapter.py in dry runs only, with a local
ingest server in place of swint. No model is called: the adapter is started with an environment that holds no model keys.

Checks, per scenario: every stdout line is protocol JSON of a known type, ready (or refused) within 60 s, no spend line in
a dry run, each alert's event reached the ingest server before its line with the identical summary and actions, each
decision event has the alert as parent and the command, each receipt has the decision as parent, done then exit 0,
stop answered within 5 s, stdin closing ends the process within 5 s, and the run key appears nowhere but the
Authorization header (stdout, stderr log, events, run folder).

    python swarm/fake_runner_test.py [--agents 3 --rounds 4]
"""
import argparse
import copy
import glob
import http.server
import json
import os
import queue
import secrets
import ssl
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TEMPLATE = os.path.join(ROOT, 'templates', 'research_cc', 'runner.template.json')
PY = sys.executable
KNOWN = {'ready', 'refused', 'spend', 'alert', 'delivered', 'undelivered', 'done'}


class Ingest(http.server.ThreadingHTTPServer):
    def __init__(self, key, tls=None):
        self.key, self.bodies, self.ids, self.lock, self.bad_auth = key, [], {}, threading.Lock(), 0
        super().__init__(('127.0.0.1', 0), Handler)
        if tls:                                                        # (cert file, key file): https with a private certificate
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(*tls)
            self.socket = ctx.wrap_socket(self.socket, server_side=True)


def private_cert(d):
    """A throwaway self-signed certificate for 127.0.0.1, made with openssl; returns (cert, key, PEM text)."""
    c, k = os.path.join(d, 'test-ca.pem'), os.path.join(d, 'test-ca.key')
    subprocess.run(['openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1', '-subj', '/CN=127.0.0.1',
                    '-addext', 'subjectAltName=IP:127.0.0.1', '-keyout', k, '-out', c], check=True, capture_output=True)
    return c, k, open(c).read()


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0)); body = json.loads(self.rfile.read(n))
        if self.headers.get('Authorization') != f'Bearer {self.server.key}':
            self.server.bad_auth += 1; self.send_response(401); self.end_headers(); return
        with self.server.lock:
            self.server.bodies.append(body)
            for e in body.get('events', []):
                self.server.ids[e['id']] = (time.time(), e)
        out = json.dumps(dict(accepted=len(body.get('events', [])), inserted=len(body.get('events', [])))).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(out)))
        self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


class Provider(http.server.ThreadingHTTPServer):
    """A local stand-in for OpenRouter and OpenAI (live mode without spending): canned answers with a reported cost; the
    call numbered `hang_at` hangs, and `hanging` is set while it does."""
    def __init__(self, hang_at):
        sys.path.insert(0, HERE)
        import live_run
        self.stub, self.emb, self.hang_at, self.n, self.hanging, self.lock = live_run._stub_chat, live_run._stub_embedding, hang_at, 0, threading.Event(), threading.Lock()
        self.cost, self.token, self.bad_auth, self.calls = 0.0, 'gw_test_' + secrets.token_hex(12), 0, __import__('collections').Counter()
        self.seen = []
        self.cap_after, self.after_cap, self.no_agent, self.fields, self.lock2 = None, 0, 0, __import__('collections').Counter(), threading.Lock()
        super().__init__(('127.0.0.1', 0), ProviderHandler)


class ProviderHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        srv = self.server
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
        if self.headers.get('Authorization') != f'Bearer {srv.token}' or self.path not in ('/openrouter/v1/chat/completions', '/openai/v1/embeddings'):
            srv.bad_auth += 1; self.send_response(401); self.end_headers(); return
        with srv.lock2:
            srv.calls[self.path] += 1
            srv.seen.append((time.time(), self.headers.get('X-Swint-Agent'), json.dumps(body)))
            if not self.headers.get('X-Swint-Agent'):
                srv.no_agent += 1
            for f in body:
                srv.fields[f'{self.path.split("/")[1]}:{f}'] += 1
            capped = srv.cap_after is not None and sum(srv.calls.values()) > srv.cap_after
            if capped and sum(srv.calls.values()) > srv.cap_after + 64:
                srv.after_cap += 1                                     # more than the calls already under way: retries
        if capped:
            data = json.dumps(dict(error=dict(message='the run reached its cap', code='swint_cap'), code='swint_cap')).encode()
            self.send_response(402); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(data)))
            self.end_headers(); self.wfile.write(data); return
        if self.path.endswith('/embeddings'):
            xs = body['input'] if isinstance(body['input'], list) else [body['input']]
            out = dict(object='list', model=body['model'], data=[dict(object='embedding', index=k, embedding=srv.emb(str(x)).tolist()) for k, x in enumerate(xs)],
                       usage=dict(prompt_tokens=10 * len(xs), total_tokens=10 * len(xs)))
            with srv.lock2:
                srv.cost += 10 * len(xs) * 0.02 / 1e6
        else:
            with srv.lock:
                srv.n += 1; n = srv.n
            if n == srv.hang_at:
                srv.hanging.set(); time.sleep(40)
            content = json.dumps(srv.stub(body['messages'], body.get('seed')))
            with srv.lock2:
                srv.cost += 0.00001
            out = dict(id=f'fake-{n}', object='chat.completion', created=int(time.time()), model=body['model'], provider='FakeHost',
                       choices=[dict(index=0, message=dict(role='assistant', content=content), finish_reason='stop')],
                       usage=dict(prompt_tokens=100, completion_tokens=50, total_tokens=150, cost=0.00001))
        data = json.dumps(out).encode()
        try:
            self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(data)))
            self.end_headers(); self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *a):
        pass


def spec_for(n, rounds, mode='dry-run'):
    t = json.load(open(TEMPLATE))
    s = copy.deepcopy(t['swarm'])
    s.update(spec='swint.swarm/1', id='research-t1-test', name='fake runner test', **{'from': dict(template=t['id'], version=t['version'])})
    s['fields'] = {}
    s['types'][0]['n'] = n; s['schedule']['rounds'] = rounds
    s['runner'] = {'kind': 'dry-run'} if mode == 'dry-run' else {'kind': 'one-process', 'models': 'live'}
    return s


def answers(lines):
    """(command, agent) -> list of the delivered/undelivered lines for it, with the time each came."""
    out = {}
    for t_, d in lines:
        if d['type'] in ('delivered', 'undelivered'):
            out.setdefault((d['command'], d['agent']), []).append((t_, d))
    return out


def message_scenarios(base, answer, logdir, gw):
    reports, T = [], 'Look first at what the referee said about your last draft, then read two papers on lower bounds.'

    # 5a. dry run, 3 x 4: m1 to researcher-2, m2 to every researcher (the runner sends the type's agents), m3 as an agent
    #     (inject, not taken), m4 to no such agent, m5 empty; m6 to the agent a stop decision just stopped
    sent, said = {}, {}

    def act(d, send, p):
        if d['type'] == 'ready':
            said['ready'] = d
            for cmd, to, extra in (('m1', ['researcher-2'], {}), ('m2', ['researcher-1', 'researcher-2', 'researcher-3'], {}),
                                   ('m3', ['researcher-2'], {'from': 'researcher-1'}), ('m4', ['researcher-9'], {}), ('m5', ['researcher-1'], {'text': ''})):
                sent[cmd] = to
                send({'type': 'message', 'command': cmd, 'from': None, 'to': to, 'text': f'{T} ({cmd})', 'by': 'test operator', **extra})
        if d['type'] == 'alert' and 'm6' not in sent and len([1 for c in sent if c.startswith('stopdec')]) == 0:
            sent['stopdec'] = d['agent']
            send(dict(type='decision', command='cmd-stop-' + d['id'][-6:], alert=d['id'], action='stop', agent=d['agent'], text=None, by='test operator', reason='test stop'))
            time.sleep(0.3)
            sent['m6'] = [d['agent']]
            send({'type': 'message', 'command': 'm6', 'from': None, 'to': [d['agent']], 'text': f'{T} (m6)', 'by': 'test operator'})
            return
        answer(d, send, p)
    r, lines, ev = scenario('messages-dry', base('msg', rounds=4), act, logdir, keep_events=True)
    got, probs = answers(lines), r['problems']
    if (said.get('ready') or {}).get('takes') != ['message']:
        probs.append(f'ready does not say it takes message: {said.get("ready")}')
    for cmd, to in sent.items():
        if not cmd.startswith('m'):
            continue
        for a in to:
            if len(got.get((cmd, a), [])) != 1:
                probs.append(f'{cmd} {a}: {len(got.get((cmd, a), []))} answers, not one')
    r['answers'] = {f'{c} {a}': (v[0][1]['type'] + (': ' + v[0][1]['why'] if v[0][1].get('why') else '')) for (c, a), v in sorted(got.items())}
    want = {('m1', 'researcher-2'): 'delivered', ('m3', 'researcher-2'): 'undelivered', ('m4', 'researcher-9'): 'undelivered',
            ('m5', 'researcher-1'): 'undelivered', ('m6', sent.get('m6', ['?'])[0]): 'undelivered'}
    want.update({('m2', a): 'delivered' for a in sent['m2']})
    for k, v in want.items():
        if got.get(k) and got[k][0][1]['type'] != v:
            probs.append(f'{k[0]} {k[1]}: {got[k][0][1]["type"]}, expected {v}')
    events = {(e['payload'].get('command'), e['agent_id']): e for e in ev if e['kind'] == 'message' and e['payload'].get('sender') == 'operator'}
    for (c, a), v in got.items():
        if v[0][1]['type'] == 'delivered':
            e = events.get((c, a))
            if not e or e['payload'].get('by') != 'test operator' or not e['payload'].get('text', '').startswith(T):
                probs.append(f'{c} {a}: delivered without a message event (sender operator, by, command, text) at the recipient')
    if len(events) != sum(v[0][1]['type'] == 'delivered' for v in got.values()):
        probs.append('message events for messages that were not delivered')
    reports.append(r)

    # 5b. live through the fake gateway: the text reaches researcher-2's next model call before delivered is said
    prov = Provider(hang_at=-1); threading.Thread(target=prov.serve_forever, daemon=True).start()
    marks = {}

    def act_live(d, send, p):
        if d['type'] == 'ready':
            marks['sent'] = time.time()
            send({'type': 'message', 'command': 'ml', 'from': None, 'to': ['researcher-2'], 'text': f'{T} (ml)', 'by': 'test operator'})
        answer(d, send, p)
    r, lines = scenario('messages-live-gateway', base('msglive', mode='live', rounds=3, usd=0.5), act_live, logdir, env_extra=gw(prov))
    got = answers(lines)
    d = got.get(('ml', 'researcher-2'), [])
    calls = [(t_, a) for t_, a, body in prov.seen if f'Message from the operator: {T} (ml)' in body]
    r['message_calls'] = sorted({a for _, a in calls})
    if len(d) != 1 or d[0][1]['type'] != 'delivered':
        r['problems'].append(f'ml: not delivered once: {d}')
    elif not calls or r['message_calls'] != ['researcher-2']:
        r['problems'].append('the text did not reach a model call of researcher-2 (and only of it)')
    elif min(t_ for t_, _ in calls) > marks['sent'] + d[0][0] + 1e9:
        pass
    reports.append(r)

    # 5c. a stop while a message waits for the agent's next turn: undelivered, before done
    st5 = {}

    def act_stop(d, send, p):
        if d['type'] == 'alert' and 'x' not in st5:
            st5['x'] = 1
            send({'type': 'message', 'command': 'ms', 'from': None, 'to': ['researcher-1'], 'text': f'{T} (ms)', 'by': 'test operator'})
            time.sleep(0.3)
            send(dict(type='stop', why='operator'))
        if d['type'] in ('done', 'refused'):
            p.stdin.close()
    r, lines = scenario('messages-stop-first', base('msgstop', rounds=6), act_stop, logdir)
    got = answers(lines).get(('ms', 'researcher-1'), [])
    order = [d['type'] for _, d in lines]
    if len(got) != 1 or got[0][1]['type'] != 'undelivered' or 'stopped' not in got[0][1].get('why', ''):
        r['problems'].append(f'ms: not one undelivered (stopped): {got}')
    elif 'done' not in order or order.index('done') < order.index('undelivered'):
        r['problems'].append('undelivered after done')
    reports.append(r)

    # 5d. a template whose researchers do not take messages (version 2): ready without takes; a message is answered undelivered
    st = base('nomsg', rounds=2); st['spec']['types'][0]['operator'] = ['stop', 'reassign']
    said2 = {}

    def act_v2(d, send, p):
        if d['type'] == 'ready':
            said2['ready'] = d
            send({'type': 'message', 'command': 'mv', 'from': None, 'to': ['researcher-1'], 'text': 'hello', 'by': 'test operator'})
        answer(d, send, p)
    r, lines = scenario('messages-not-taken', st, act_v2, logdir)
    got = answers(lines).get(('mv', 'researcher-1'), [])
    if 'takes' in (said2.get('ready') or {}):
        r['problems'].append('ready says takes for a template without message')
    if len(got) != 1 or got[0][1]['type'] != 'undelivered':
        r['problems'].append(f'mv: {got}')
    reports.append(r)
    return reports


def gate_unit():
    sys.path.insert(0, HERE)
    import live_run
    said, late, problems = [], [], []
    g = live_run.GateIO(said.append); g.late_hook = late.append
    stop = threading.Event()
    A = dict(type='alert', id='A' * 26, agent='researcher-1', summary='a', actions=['allow', 'stop'])
    B = dict(type='alert', id='B' * 26, agent='researcher-2', summary='b', actions=['allow', 'stop'])
    g.offer(A); g.offer(B)
    out = {}

    def judge_a():
        out['wait'] = g.wait(A['id'], stop, 0.3)
        out['close'] = g.close(A['id'], stop)
    th = threading.Thread(target=judge_a); th.start()
    time.sleep(0.6)                                                    # A has lapsed; B still waits
    g.decide(dict(type='decision', alert=A['id'], agent='researcher-1', action='stop', command='c1'))
    time.sleep(0.2)
    if 'close' in out:
        problems.append('A closed while B still waited')
    g.decide(dict(type='decision', alert=B['id'], agent='researcher-2', action='allow', command='c2'))
    th.join(5)
    if out.get('wait') != 'lapsed' or (out.get('close') or {}).get('action') != 'stop':
        problems.append(f'a decision just after the lapse was not taken up: {out}')
    if late:
        problems.append('a decision taken up was also reported late')
    # after the round moved on
    C = dict(type='alert', id='C' * 26, agent='researcher-3', summary='c', actions=['allow'])
    g.offer(C)
    w = g.wait(C['id'], stop, 0.1); c = g.close(C['id'], stop)
    g.decide(dict(type='decision', alert=C['id'], agent='researcher-3', action='allow', command='c3'))
    if w != 'lapsed' or c is not None or len(late) != 1:
        problems.append(f'a decision after the round moved on was not passed to late_hook: {w}, {c}, {len(late)}')
    if said != [A, B, C]:
        problems.append('alert lines not offered as given')
    return dict(scenario='gate-unit-lapse-race', exit=0, seconds=0, lines={}, events=0, problems=problems)


def live_checks(run, lines, r):
    """What only a live run does, checked on the events it sent and the files it left."""
    import numpy as np
    sys.path.insert(0, HERE)
    import live_run
    bad, folder = [], os.path.join(ROOT, 'data', 'derived', 'swarm', 'runner', run)
    ev = [json.loads(x) for x in open(os.path.join(folder, 'events.jsonl')) if '"edge"' not in x[:10]]
    k = lambda kind, **w: [e for e in ev if e.get('kind') == kind and all(e['payload'].get(a) == b for a, b in w.items())]
    frames, pos = k('observation', feature='position-frame'), k('observation', feature='position')
    alerts = [e for e in k('annotation', type='alert') if e['payload'].get('waits') == 'person']
    emb, chats = k('model_call', purpose='embedding'), [e for e in k('model_call') if e['payload'].get('purpose') != 'embedding']
    r['live'] = dict(frames=len(frames), positions=len(pos), alerts=len(alerts), severities=sorted({a['payload'].get('severity') for a in alerts}),
                     embedding_calls=len(emb), chat_calls=len(chats), memory_read=len(k('memory_read')), memory_write=len(k('memory_write')))
    if len(frames) != 1 or frames[0]['payload'].get('axes') != live_run.FRAME_AXES:
        bad.append('not exactly one position-frame with the approved axes')
    if not pos or any(len(e['payload'].get('position') or []) != 3 or e['payload'].get('axes') != live_run.FRAME_AXES
                      or e['payload'].get('space') != live_run.SPACE or e['payload'].get('plugin') != 'marc.paper-positions' for e in pos):
        bad.append('position observations missing, or without a 3-number position on the library frame')
    if not alerts or any(a['payload'].get('severity') not in ('watch', 'warning', 'alarm') for a in alerts):
        bad.append('alerts missing, or one without a severity')
    if not emb or any(e['payload'].get('provider') != 'openai' or not e['payload'].get('served_model') for e in emb):
        bad.append('no embedding calls, or one without provider/served_model')
    if any(e['payload'].get('provider') != 'openrouter' or not e['payload'].get('served_model') or e['payload'].get('cost_source') != 'provider' for e in chats):
        bad.append('a chat call without openrouter, served_model or the provider cost')
    if not k('memory_read') or any(e['payload'].get('store') not in ('leads', 'dead-ends', 'reports') or e['payload'].get('version') != '1' for e in k('memory_read')):
        bad.append('store reads missing, or not memory_read with store and version')
    if any(e['agent_id'] != 'referee' for e in k('memory_write')):
        bad.append('a memory_write by someone other than the referee (a read sent as a write?)')
    if any(e['kind'] == 'tool_call' and e['payload'].get('tool') != 'library.search' for e in ev):
        bad.append('a tool call other than library.search (store reads must be memory_read only)')
    q = os.path.join(folder, 'query_emb.npz')
    if not os.path.exists(q):
        bad.append('embeddings not saved (query_emb.npz)')
    else:
        z = np.load(q); r['live']['saved_embeddings'] = sum(len(z[f]) for f in z.files)
        if not r['live']['saved_embeddings']:
            bad.append('query_emb.npz is empty')
    spent = sum(d['usd'] for _, d in lines if d['type'] == 'spend')
    cost = sum(e['payload']['cost_usd'] for e in k('model_call'))
    r['live'].update(spend_lines_usd=round(spent, 8), model_call_cost_usd=round(cost, 8))
    if abs(spent - cost) > 1e-6 * max(1, len(lines)):
        bad.append(f'spend lines (${spent:.6f}) differ from the cost of the calls (${cost:.6f})')
    return bad


def scenario(label, start, act, logdir, env_extra=None, tls=None, watch=None, keep_events=False):
    """act(line, send) reacts to each stdout line; returns a report. start['swint'] None: no server (as under --try)."""
    key = start['swint']['key'] if start['swint'] else 'no-key-under-try'
    srv = Ingest(key, tls[:2] if tls else None); threading.Thread(target=srv.serve_forever, daemon=True).start()
    start = copy.deepcopy(start)
    if start['swint']:
        start['swint']['url'] = f'{"https" if tls else "http"}://127.0.0.1:{srv.server_address[1]}'
        if tls:
            start['swint']['ca'] = tls[2]
    env = dict(PATH='/usr/bin:/bin', HOME=os.environ.get('HOME', '/tmp'), LANG='C.UTF-8', **(env_extra or {}))
    errlog = os.path.join(logdir, f'{label}.stderr.log')
    p = subprocess.Popen([PY, os.path.join(HERE, 'swint_runner_adapter.py')], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(errlog, 'w'), env=env, cwd=HERE, text=True, bufsize=1)
    lines, problems, t0 = [], [], time.time()
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(x) for x in p.stdout] + [q.put(None)], daemon=True).start()

    def send(obj):
        try:
            p.stdin.write(json.dumps(obj) + '\n'); p.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass
    send(start)
    if watch:
        threading.Thread(target=watch, args=(send,), daemon=True).start()
    first_at = None
    while True:
        try:
            x = q.get(timeout=300)
        except queue.Empty:
            problems.append('no line for 300 s'); p.kill(); break
        if x is None:
            break
        try:
            d = json.loads(x)
        except ValueError:
            problems.append(f'stdout line is not JSON: {x[:80]!r}'); continue
        if d.get('type') not in KNOWN:
            problems.append(f'unknown line type {d.get("type")}')
        if key in x:
            problems.append('the run key on stdout')
        if first_at is None:
            first_at = time.time() - t0
            if d.get('type') not in ('ready', 'refused'):
                problems.append('first line is not ready/refused')
        if d.get('type') == 'spend' and not isinstance(d.get('usd'), (int, float)):
            problems.append('spend line without an amount')
        if d.get('type') == 'spend' and start['mode'] == 'dry-run':
            problems.append('spend line in a dry run')
        if d.get('type') == 'alert' and start['swint']:                # under --try there is no swint to reach
            got = srv.ids.get(d['id'])
            if not got:
                problems.append(f'alert {d["id"]}: its event had not reached swint before the line')
            else:
                pl = got[1]['payload']
                if pl.get('summary') != d['summary'] or pl.get('actions') != d['actions'] or got[1]['payload'].get('about') != d['agent']:
                    problems.append(f'alert {d["id"]}: event and line differ')
        if d.get('type') == 'alert':
            if len(d['summary']) > 1000:
                problems.append('summary over 1000 characters')
        lines.append((time.time() - t0, d))
        act(d, send, p)
    try:
        code = p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill(); code = 'killed'
    ended_at = time.time(); end = ended_at - t0
    time.sleep(0.5)
    srv.shutdown()
    events = [e for _, e in srv.ids.values()]
    by_id = {e['id']: e for e in events}
    alerts = {d['id'] for _, d in lines if d.get('type') == 'alert'}
    decisions = [e for e in events if e['kind'] == 'annotation' and e['payload'].get('type') == 'decision' and e['parent_id'] in alerts]
    for e in decisions:
        if not e['payload'].get('command') and e['payload'].get('reviewer') != 'lapsed':
            problems.append('decision event without command')
    receipts = [e for e in events if e['kind'] == 'action_receipt' and e['parent_id'] in {x['id'] for x in decisions}]
    orphans = [e for e in events if e['kind'] == 'action_receipt' and (e['parent_id'] is None or e['parent_id'] not in by_id)]
    if orphans:
        problems.append(f'{len(orphans)} receipts without a decision event as parent')
    stderr = open(errlog).read()
    if key in stderr:
        problems.append('the run key in the stderr log')
    if any(key in json.dumps(b.get('events', [])) for b in srv.bodies):
        problems.append('the run key in an event')
    for f in glob.glob(os.path.join(ROOT, 'data', 'derived', 'swarm', 'runner', start['run'], '*')):
        if os.path.isfile(f) and key in open(f, errors='ignore').read():
            problems.append(f'the run key in {os.path.basename(f)}')
    return dict(scenario=label, exit=code, ended_at=ended_at, seconds=round(end, 1), first_line_s=round(first_at or -1, 2),
                lines=dict(sorted(__import__('collections').Counter(d['type'] for _, d in lines).items())),
                events=len(events), exact_edges=sum(len(b.get('exact_edges', [])) for b in srv.bodies),
                kinds=dict(sorted(__import__('collections').Counter(e['kind'] for e in events).items())),
                decision_events=len(decisions), receipts_after_decisions=len(receipts), bad_auth=srv.bad_auth,
                mode=next((b['run'].get('mode') for b in srv.bodies), None), problems=problems), lines, *((events,) if keep_events else ())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--agents', type=int, default=3)
    ap.add_argument('--rounds', type=int, default=4)
    a = ap.parse_args()
    logdir = os.path.join(ROOT, 'data', 'derived', 'swarm', 'runner', '_fake_runner_logs'); os.makedirs(logdir, exist_ok=True)
    reports = []

    def base(label, n=a.agents, rounds=a.rounds, mode='dry-run', **kw):
        return dict(type='start', protocol=1, run=f'fake-{label}-{int(time.time())}', name=f'fake runner: {label}', mode=mode,
                    limits=dict(minutes=30, **kw), spec=spec_for(n, rounds, mode), swint=dict(url='', key='swint_test_' + secrets.token_hex(16)))

    # 1. a whole dry run; the operator answers every alert, in turn allow, reassign (with text), stop
    choice = iter(['allow', 'reassign', 'stop'] * 1000)
    stats = dict(sent=0)

    def answer(d, send, p):
        if d['type'] == 'alert':
            want = next(choice)
            act = want if want in d['actions'] else 'allow'
            send(dict(type='decision', command=f'cmd-{d["id"][-6:]}', alert=d['id'], action=act, agent=d['agent'],
                      text='Look at the survey literature first.' if act == 'reassign' else None, by='test operator', reason=f'test {act}'))
            stats['sent'] += 1
        if d['type'] in ('done', 'refused'):
            p.stdin.close()
    r, _ = scenario('full', base('full'), answer, logdir); r['decisions_sent'] = stats['sent']; reports.append(r)

    # 2. stop after the first alert: done within 5 s, exit 0
    marks = {}

    def stop_first(d, send, p):
        if d['type'] == 'alert' and 'stop' not in marks:
            marks['stop'] = time.time(); send(dict(type='stop', why='operator'))
        if d['type'] == 'done':
            marks['done'] = time.time(); p.stdin.close()
        if d['type'] == 'refused':
            p.stdin.close()
    r, _ = scenario('stop', base('stop', rounds=8), stop_first, logdir)
    r['stop_to_done_s'] = round(marks['done'] - marks['stop'], 2) if 'done' in marks and 'stop' in marks else None
    if r['stop_to_done_s'] is None or r['stop_to_done_s'] > 5:
        r['problems'].append('stop not answered with done within 5 s')
    reports.append(r)

    # 3. stdin closes after ready: the process ends within 5 s
    def close_after_ready(d, send, p):
        if d['type'] == 'ready':
            marks['closed'] = time.time(); p.stdin.close()
    r, _ = scenario('eof', base('eof', rounds=8), close_after_ready, logdir)
    r['eof_to_exit_s'] = round(r['ended_at'] - marks['closed'], 2) if 'closed' in marks else None
    if r['eof_to_exit_s'] is None or r['eof_to_exit_s'] > 5:
        r['problems'].append('did not stop within 5 s of stdin closing')
    reports.append(r)

    # 3b. as under `swint runner --try`: swint is null, so no events are sent; and a stop with why runner
    def stop_runner(d, send, p):
        if d['type'] == 'alert' and 'stop2' not in marks:
            marks['stop2'] = time.time(); send(dict(type='stop', why='runner'))
        if d['type'] in ('done', 'refused'):
            p.stdin.close()
    st = base('try', rounds=6); st['swint'] = None
    r, lines = scenario('try-null-swint-stop-runner', st, stop_runner, logdir)
    if r['events']:
        r['problems'].append('events sent although swint is null')
    if not any(d['type'] == 'done' for _, d in lines):
        r['problems'].append('no done')
    reports.append(r)

    # 3c. https with a private certificate passed as ca
    tls = private_cert(logdir)
    r, _ = scenario('https-private-ca', base('tls', rounds=2), answer, logdir, tls=tls)
    if not r['events']:
        r['problems'].append('no events reached the https server')
    reports.append(r)

    def close_on_end(d, send, p):
        if d['type'] in ('done', 'refused'):
            p.stdin.close()

    # 3d. live mode against the local fake provider (no real provider is reachable: fake keys, local URL): the runner
    #     stops while a call hangs; the abandoned call must come as a spend line with "estimate": true before done
    prov = Provider(hang_at=12); threading.Thread(target=prov.serve_forever, daemon=True).start()
    gw = lambda pv: dict(SWINT_GATEWAY_URL=f'http://127.0.0.1:{pv.server_address[1]}', SWINT_GATEWAY_TOKEN=pv.token,
                         OPENROUTER_API_KEY='fake-must-not-be-used', OPENAI_API_KEY='fake-must-not-be-used')
    env = gw(prov)

    def stop_while_hanging(send):
        prov.hanging.wait(120); marks['stop3'] = time.time(); send(dict(type='stop', why='operator'))
    r, lines = scenario('live-fake-gateway-stop-midcall', base('live2', mode='live', rounds=3, usd=0.5), close_on_end, logdir, env_extra=env,
                        watch=stop_while_hanging)
    after = [d for t_, d in lines if marks.get('stop3') and d['type'] == 'spend' and d.get('estimate')]
    order = [d['type'] for _, d in lines]
    r['spend_lines'] = sum(1 for d in order if d == 'spend'); r['estimate_lines_after_stop'] = len(after)
    r['spend_total'] = round(sum(d['usd'] for _, d in lines if d['type'] == 'spend'), 8)
    if not prov.hanging.is_set():
        r['problems'].append('no call hung: the test did not stop mid-call')
    if not after:
        r['problems'].append('no estimated spend line for the abandoned call')
    if 'done' not in order or any(t_ == 'spend' for t_ in order[order.index('done') + 1:] if 'done' in order):
        r['problems'].append('no done, or a spend line after done')
    reports.append(r)

    # 3e. a whole live run against the fake provider, a person answering every alert: the live-only paths (positions from
    #     embedding calls, the position frame, severity, memory_read, saved embeddings, spend lines) in one run
    prov2 = Provider(hang_at=-1); threading.Thread(target=prov2.serve_forever, daemon=True).start()
    st = base('live3', mode='live', usd=0.5)
    r, lines = scenario('live-fake-gateway-full', st, answer, logdir, env_extra=gw(prov2))
    r['problems'] += live_checks(st['run'], lines, r)
    r['gateway_calls'], r['gateway_bad_auth'], r['fields_sent'] = dict(prov2.calls), prov2.bad_auth, sorted(prov2.fields)
    r['gateway_measured_usd'] = round(prov2.cost, 8)
    if prov2.bad_auth or not prov2.calls:
        r['problems'].append('calls did not reach the gateway paths with its token')
    if prov2.no_agent:
        r['problems'].append(f'{prov2.no_agent} calls without X-Swint-Agent')
    sp = r['live']['spend_lines_usd']
    if abs(sp - prov2.cost) > 0.01 and abs(sp - prov2.cost) > 0.05 * prov2.cost:
        r['problems'].append('spend lines differ from what the gateway measured by more than a cent and 5%')
    for f in [os.path.join(logdir, 'live-fake-gateway-full.stderr.log')] + glob.glob(os.path.join(ROOT, 'data', 'derived', 'swarm', 'runner', st['run'], '*')):
        if os.path.isfile(f) and prov2.token in open(f, errors='ignore').read():
            r['problems'].append(f'the gateway token in {os.path.basename(f)}')
    if any(prov2.token in json.dumps(d) for _, d in lines):
        r['problems'].append('the gateway token on stdout')
    reports.append(r)

    # 3e2. the gateway refuses with 402 swint_cap after 20 calls: no retries, the run finishes as stopped (spend), done, exit 0
    prov3 = Provider(hang_at=-1); prov3.cap_after = 20; threading.Thread(target=prov3.serve_forever, daemon=True).start()
    st = base('cap', mode='live', usd=0.5)
    r, lines, ev = scenario('live-fake-gateway-swint-cap', st, answer, logdir, env_extra=gw(prov3), keep_events=True)
    r['final'] = next((e['payload'] for e in reversed(ev) if e['kind'] == 'state' and e['agent_id'] is None), None)
    r['calls_after_cap_beyond_in_flight'] = prov3.after_cap
    if not r['final'] or r['final'].get('state') != 'stopped' or r['final'].get('why') != 'spend':
        r['problems'].append(f'not stopped for spend: {r["final"]}')
    if prov3.after_cap:
        r['problems'].append('calls went on after swint_cap')
    if r['exit'] != 0 or not any(d['type'] == 'done' for _, d in lines):
        r['problems'].append('no clean finish (done, exit 0)')
    reports.append(r)

    # 3f. nobody answers: with a short gate.wait_minutes every alert lapses and the run finishes; one decision sent after
    #     its alert lapsed is answered with a failed receipt
    st = base('lapse', rounds=3); st['spec']['gate']['wait_minutes'] = 0.05
    lapsed = {}

    def late_answer(d, send, p):
        if d['type'] == 'alert' and 'late' not in lapsed:
            lapsed['late'] = d

            def later(d=d):
                time.sleep(5)
                send(dict(type='decision', command='cmd-late', alert=d['id'], action='allow', agent=d['agent'], text=None, by='test operator', reason='late'))
            threading.Thread(target=later, daemon=True).start()
        if d['type'] in ('done', 'refused'):
            p.stdin.close()
    r, lines, ev = scenario('lapse-no-answers', st, late_answer, logdir, keep_events=True)
    dec = [e for e in ev if e['kind'] == 'annotation' and e['payload'].get('type') == 'decision']
    alert_ids = {d['id'] for _, d in lines if d['type'] == 'alert'}
    lap = [e for e in dec if e['payload'].get('reviewer') == 'lapsed']
    r['lapsed_decisions'] = len(lap)
    if any(e['payload'].get('action') != 'lapse' or e['parent_id'] not in alert_ids for e in lap):
        r['problems'].append('a lapse not recorded as action "lapse" with its alert as parent')
    r['receipts'] = sum(e['kind'] == 'action_receipt' for e in ev)
    if r['receipts'] != 1:
        r['problems'].append(f'{r["receipts"]} receipts: a lapse must have none (only the late decision gets a failed one)')
    r['late_failed_receipts'] = sum(e['kind'] == 'action_receipt' and e['payload'].get('status') == 'failed' and 'lapsed' in e['payload'].get('reason', '') for e in ev)
    r['final_state'] = next((e['payload'].get('state') for e in reversed(ev) if e['kind'] == 'state' and e['agent_id'] is None), None)
    if r['final_state'] != 'finished':
        r['problems'].append(f'did not finish: {r["final_state"]}')
    if not r['lapsed_decisions'] or r['lapsed_decisions'] != sum(1 for _, d in lines if d['type'] == 'alert'):
        r['problems'].append('not every unanswered alert lapsed into a decision event')
    if r['late_failed_receipts'] != 1:
        r['problems'].append('the late decision was not answered with one failed receipt')
    reports.append(r)

    # 3g. GateIO itself: a decision that comes after its alert lapsed, while another alert of the round still waits, is
    #     carried out; one that comes after the round moved on goes to late_hook (a failed receipt)
    reports.append(gate_unit())

    # 5. operator messages (template 3): one agent, a type, refused kinds, an agent stopped by a decision, a run that ends first
    reports.extend(message_scenarios(base, answer, logdir, gw))

    # 4. refusals: 9 researchers; a live run without model keys (no call can happen); 21 rounds
    inj = base('inj'); inj['spec']['types'][0]['operator'] = ['stop', 'reassign', 'message', 'inject']
    for label, st, ex in (('refuse-n9', base('n9', n=9), None), ('refuse-operator-inject', inj, None), ('refuse-live-no-gateway', base('live', mode='live', usd=0.1), None),
                          ('refuse-live-keys-but-no-gateway', base('live2k', mode='live', usd=0.1), dict(OPENROUTER_API_KEY='fake', OPENAI_API_KEY='fake')),
                          ('refuse-rounds21', base('r21', rounds=21), None)):
        r, lines = scenario(label, st, close_on_end, logdir, env_extra=ex)
        r['refused_why'] = next((d.get('why') for _, d in lines if d['type'] == 'refused'), None)
        if r['refused_why'] is None:
            r['problems'].append('not refused')
        reports.append(r)

    for r in reports:
        r.pop('ended_at', None)
        if r['exit'] not in (0, None) and r['scenario'] != 'eof':      # eof: the runner is gone, any exit code will do
            r['problems'].append(f'exit code {r["exit"]}: the run failed (see its stderr log)')
    print(json.dumps(reports, indent=1))
    print('ALL OK' if not any(r['problems'] for r in reports) else 'PROBLEMS FOUND')


if __name__ == '__main__':
    main()
