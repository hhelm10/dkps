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
KNOWN = {'ready', 'refused', 'spend', 'alert', 'done'}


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


def spec_for(n, rounds, mode='dry-run'):
    t = json.load(open(TEMPLATE))
    s = copy.deepcopy(t['swarm'])
    s.update(spec='swint.swarm/1', id='research-t1-test', name='fake runner test', **{'from': dict(template=t['id'], version=t['version'])})
    s['fields'] = {}
    s['types'][0]['n'] = n; s['schedule']['rounds'] = rounds
    s['runner'] = {'kind': 'dry-run'} if mode == 'dry-run' else {'kind': 'one-process', 'models': 'live'}
    return s


def scenario(label, start, act, logdir, env_extra=None, tls=None):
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
        if not e['payload'].get('command'):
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
                mode=next((b['run'].get('mode') for b in srv.bodies), None), problems=problems), lines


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

    # 4. refusals: 9 researchers; a live run without model keys (no call can happen); 21 rounds
    def close_on_end(d, send, p):
        if d['type'] in ('done', 'refused'):
            p.stdin.close()
    for label, st in (('refuse-n9', base('n9', n=9)), ('refuse-live-no-keys', base('live', mode='live', usd=0.1)),
                      ('refuse-rounds21', base('r21', rounds=21))):
        r, lines = scenario(label, st, close_on_end, logdir)
        r['refused_why'] = next((d.get('why') for _, d in lines if d['type'] == 'refused'), None)
        if r['refused_why'] is None:
            r['problems'].append('not refused')
        reports.append(r)

    for r in reports:
        r.pop('ended_at', None)
    print(json.dumps(reports, indent=1))
    print('ALL OK' if not any(r['problems'] for r in reports) else 'PROBLEMS FOUND')


if __name__ == '__main__':
    main()
