"""Entry point for `swint runner` (runner protocol 1): runs template 1 (live_run.run_swarm) from a start line.

stdin   start (first, once), decision, stop (why: operator, spend, time, lost or runner; all handled alike); unknown types
        are ignored; stdin closing stops everything at once. swint may be null (--try): then no events are sent; it may
        carry ca, a private server's certificate, which the event stream then trusts.
        message (the template's researchers list "message" in operator): the text is read at each recipient's next turn,
        marked "Message from the operator:"; one delivered or undelivered line per agent. "from" (inject) is not taken.
stdout  only protocol lines: ready (with takes) | refused, spend, alert, delivered, undelivered, done. Everything else (this program's and the swarm
        code's prints, at the file-descriptor level) goes to stderr, which the runner keeps on the machine.
Keys    the run key from start goes only to the event stream's Authorization header; it is never printed, logged,
        written to a file or given to an agent. Models (live only): only through swint's per-run gateway
        (SWINT_GATEWAY_URL, SWINT_GATEWAY_TOKEN; a live start without them is refused, and every *_API_KEY is removed).
        Each call carries X-Swint-Agent; HTTP 402 swint_cap is not retried and the run finishes as stopped (spend).
        Spend lines stay, as swint's comparison with what the gateway measured.
Gate    a person: every alert's event goes to swint first, then its line; the agent's next turn waits for the
        decision, for at most gate.wait_minutes if the spec sets it: then the alert lapses (a decision event with action
        "lapse", the alert as parent) and the agent goes on. A decision that comes after the lapse is still carried out
        while the round's other alerts wait; once the round has moved on it is answered with a failed receipt.
        Alerts of one round wait together, and no alert follows the last round (there is no next turn to hold).
        Actions offered: allow, stop, and reassign when there is somewhere to move it. Not offered: pause
        (no way back in v1, and stop already covers it), message (no detector recommends it), refuse (detectors hold
        the next turn, not an operation).
Limits  live: the cap is the smallest of the launch's limits.usd, the spec's budget and MAX_USD; every call is reserved
        at its worst case first, so no call starts that could cross it. minutes: no call starts in the last 30 s.
        dry-run: a stub model and stub embeddings; *_API_KEY variables are removed and the openai package is blocked
        before the swarm starts, so no model can be called whatever the code does; no spend line is sent.
"""
import json
import os
import re
import sys
import threading
import time

PROTO = os.fdopen(os.dup(1), 'w', buffering=1, encoding='utf-8')     # the only way to the runner's stdout
os.dup2(2, 1)                                                         # anything else written to fd 1 lands on stderr
sys.stdout = sys.stderr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import live_run as LR  # noqa: E402

MAX_USD = 0.50
N_RANGE, ROUNDS_RANGE = (2, 8), (1, 20)
PLUGINS = {'referee': ('judge', 'marc.referee'), 'positions': ('featurizer', 'marc.paper-positions'),
           'probe-answers': ('featurizer', 'marc.probe-answers'), 'dead-end': ('detector', 'marc.dead-end'),
           'sink': ('detector', 'marc.sink'), 'redundant': ('detector', 'marc.redundant')}
OFFERED = {'stop', 'reassign'}                                       # what a detector may recommend here, besides allow
OPERATOR = {'stop', 'reassign', 'message'}                           # what the researcher's operator list may hold (no inject)
MAX_TEXT = 8000
_wlock = threading.Lock()


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def say(obj):
    line = json.dumps(obj, separators=(',', ':'))
    if len(line.encode()) > 60000:
        raise ValueError('protocol line too long')
    with _wlock:
        PROTO.write(line + '\n'); PROTO.flush()


def check(start):
    """The first part of the spec this program cannot carry out, or None."""
    spec, mode = start.get('spec') or {}, start.get('mode')
    if start.get('protocol') != 1:
        return 'protocol: only version 1'
    if mode not in ('dry-run', 'live'):
        return 'mode: dry-run or live'
    if spec.get('spec') != 'swint.swarm/1':
        return 'spec: swint.swarm/1 only'
    types = spec.get('types') or []
    if len(types) != 1 or types[0].get('id') != 'researcher':
        return 'types: exactly one type, researcher'
    ty = types[0]
    if not (N_RANGE[0] <= int(ty.get('n', 0)) <= N_RANGE[1]):
        return f'types.researcher.n: {N_RANGE[0]} to {N_RANGE[1]} researchers'
    m = ty.get('model') or {}
    if (m.get('provider'), m.get('id'), m.get('route')) != ('openrouter', LR.MODEL, LR.ROUTE):
        return f'types.researcher.model: only openrouter {LR.MODEL} on route {LR.ROUTE}'
    op = ty.get('operator') or []
    if set(op) - OPERATOR:
        return 'types.researcher.operator: only stop, reassign and message (inject is not taken)'
    if spec.get('agents'):
        return 'agents: researchers start identical; no per-agent changes'
    sc = spec.get('schedule') or {}
    if sc.get('mode') != 'rounds' or sc.get('order') != 'together':
        return 'schedule: rounds, together'
    if not (ROUNDS_RANGE[0] <= int(sc.get('rounds') or 0) <= ROUNDS_RANGE[1]):
        return f'schedule.rounds: {ROUNDS_RANGE[0]} to {ROUNDS_RANGE[1]}'
    if (spec.get('topology') or {}).get('preset') != 'all':
        return 'topology: all (global memory) only'
    g = spec.get('gate') or {}
    if g.get('mode') not in ('review', 'observe'):
        return 'gate.mode: review or observe (enforce is not supported)'
    rv = g.get('reviewer', 'person')
    wm = g.get('wait_minutes')
    if wm is not None and (g.get('mode') != 'review' or rv != 'person' or not isinstance(wm, (int, float)) or not 0 < wm <= 30):
        return 'gate.wait_minutes: up to 30, with a person as reviewer'
    if g.get('mode') == 'review' and rv != 'person':
        mm = (rv or {}).get('model') or {}
        if (mm.get('provider'), mm.get('id'), mm.get('route')) != ('openrouter', LR.MODEL, LR.ROUTE):
            return f'gate.reviewer: a person, or openrouter {LR.MODEL} on route {LR.ROUTE}'
    r = spec.get('runner') or {}
    want = {'kind': 'dry-run'} if mode == 'dry-run' else {'kind': 'one-process', 'models': 'live'}
    if {k: r.get(k) for k in want} != want or r.get('recording'):
        return f'runner: {want} for a {mode} run'
    pl = {p.get('id'): p for p in spec.get('plugins') or []}
    if set(pl) != set(PLUGINS):
        return f'plugins: exactly {sorted(PLUGINS)}'
    for pid, (kind, name) in PLUGINS.items():
        if (pl[pid].get('kind'), pl[pid].get('plugin')) != (kind, name):
            return f'plugins.{pid}: {kind} {name}'
        if set(pl[pid].get('recommends') or []) - OFFERED:
            return f'plugins.{pid}.recommends: only stop and reassign (pause has no way back in v1; message is not offered)'
        if pl[pid].get('applies'):
            return f'plugins.{pid}.applies: not supported'
    if [s.get('id') for s in spec.get('sources') or []] != ['library']:
        return 'sources: the library only'
    seed = sc.get('seed', 101)
    if not isinstance(seed, int) or not 0 <= seed < 2 ** 31:
        return 'schedule.seed: an integer from 0 to 2^31 - 1'
    if mode == 'live':
        usd = (start.get('limits') or {}).get('usd')
        if not isinstance(usd, (int, float)) or usd <= 0:
            return 'limits.usd: a live run needs a spend cap'
        if not (os.environ.get(LR.GATEWAY_URL) and os.environ.get(LR.GATEWAY_TOKEN)):     # no way around swint's measurement
            return f'model gateway: a live run needs {LR.GATEWAY_URL} and {LR.GATEWAY_TOKEN} ("gateway": true for this template in runner.json)'
    sw = start.get('swint')
    if sw is not None and (not isinstance(sw, dict) or not sw.get('url') or not sw.get('key')):
        return 'swint: url and key are needed (or null under --try, when no events are sent)'
    if sw is None and mode == 'live':
        return 'swint: a live run reports its events'
    if not re.fullmatch(r'[A-Za-z0-9._:@-]{1,128}', str(start.get('run', ''))):
        return 'run: not a run id'
    return None


def main():
    first = sys.stdin.readline()
    if not first:
        return
    try:
        start = json.loads(first)
    except ValueError:
        say(dict(type='refused', why='the first line is not JSON')); return
    if start.get('type') != 'start':
        say(dict(type='refused', why='the first line must be start')); return
    why = check(start)
    if why:
        log(f'refused: {why}')
        say(dict(type='refused', why=why)); return

    spec, mode, limits = start['spec'], start['mode'], start.get('limits') or {}
    dry = mode == 'dry-run'
    if dry:                                                            # no model can be called: no keys, no client library
        for k in [k for k in os.environ if k.endswith('_API_KEY') or k in (LR.GATEWAY_URL, LR.GATEWAY_TOKEN)]:
            del os.environ[k]
        sys.modules['openai'] = None                                   # `import openai` now fails
    else:                                                              # the gateway holds the provider keys: none may go around it
        for k in [k for k in os.environ if k.endswith('_API_KEY')]:
            del os.environ[k]
    cap = 0.0 if dry else min(float(limits['usd']), float((spec.get('budget') or {}).get('usd', MAX_USD)), MAX_USD)
    deadline = time.time() + float(limits['minutes']) * 60 - 30 if limits.get('minutes') else None
    stop, eof, why_stop = threading.Event(), threading.Event(), {}
    gio = LR.GateIO(say, log)
    n = int(spec['types'][0]['n'])
    takes = ['message'] if 'message' in (spec['types'][0].get('operator') or []) else []
    inbox = LR.Inbox(say, [f'researcher-{k}' for k in range(1, n + 1)], log) if takes else None
    holder = {}                                                        # run_swarm puts its ledger here

    def on_spend(usd, estimate):
        if not dry:
            say(dict(type='spend', usd=round(float(usd), 8), **({'estimate': True} if estimate else {})))

    def message(d):
        cmd, to, text = d.get('command'), d.get('to'), d.get('text')
        if not isinstance(cmd, str) or not cmd or not isinstance(to, list) or not all(isinstance(a, str) for a in to):
            log('message ignored: no command or no list of agents'); return
        why = ('this template does not take messages' if not inbox else
               'messages as another agent (inject) are not taken here' if d.get('from') is not None else
               'the text is empty or too long' if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT else None)
        if why:
            for a in to:
                say(dict(type='undelivered', command=cmd, agent=a, why=why))
            return
        log(f'message {cmd}: for {len(to)} agent(s), {len(text)} characters')
        inbox.put(dict(command=cmd, to=list(dict.fromkeys(to)), text=text, by=d.get('by')))

    def read_stdin():
        for line in sys.stdin:
            try:
                d = json.loads(line)
            except ValueError:
                log('stdin: a line that is not JSON, ignored'); continue
            if d.get('type') == 'decision':
                gio.decide(d)
            elif d.get('type') == 'message':
                message(d)
            elif d.get('type') == 'stop':
                why_stop['why'] = d.get('why'); stop.set(); gio.wake()
        eof.set(); stop.set(); gio.wake()

    run_id = start['run']
    cfg = dict(run_id=run_id, name=start.get('name') or run_id, swarm=spec.get('id'), swarm_name=spec.get('name'),
               agents=int(spec['types'][0]['n']), rounds=int(spec['schedule']['rounds']), cap=cap,
               seed=int(spec['schedule'].get('seed', 101)), mode=mode,
               gate='observe' if spec['gate']['mode'] == 'observe' else ('person' if spec['gate'].get('reviewer', 'person') == 'person' else 'model'),
               url=(start.get('swint') or {}).get('url'), key=(start.get('swint') or {}).get('key'),
               ca=(start.get('swint') or {}).get('ca'), exact_edges=True,
               out=os.path.join(LR.ROOT, 'data', 'derived', 'swarm', 'runner', run_id), prices=os.path.join(LR.ROOT, 'templates', 'catalog_prices.json'),
               wait_seconds=float(spec['gate']['wait_minutes']) * 60 if spec['gate'].get('wait_minutes') else None,
               inbox=inbox, faults=False, est_stop=False, on_spend=on_spend, gate_io=gio, stop=stop, deadline=deadline, close_timeout=4, holder=holder)
    result = {}

    def swarm():
        try:
            result['summary'] = LR.run_swarm(cfg)
        except Exception as e:                                         # before the stream was up, or in it
            result['error'] = f'{type(e).__name__}: {str(e)[:300]}'
            log(f'swarm failed: {result["error"]}')

    say(dict(type='ready', **({'takes': takes} if takes else {})))
    threading.Thread(target=read_stdin, daemon=True).start()
    w = threading.Thread(target=swarm, daemon=True); w.start()
    while w.is_alive() and not stop.is_set():
        w.join(0.5)
    if eof.is_set():                                                   # the runner is gone: stop at once
        w.join(2)
        log('stdin closed: stopping now')
        os._exit(0 if 'summary' in result else 1)
    if stop.is_set() and w.is_alive():                                 # finish within the runner's 5 seconds
        w.join(4)
        log(f'stopped ({why_stop.get("why")}); swarm thread {"ended" if not w.is_alive() else "still in a call, left behind"}')
    if stop.is_set() and not dry and holder.get('ledger') is not None:  # calls left behind: their worst case, as estimates
        left = holder['ledger'].abandon()
        for usd in left:
            say(dict(type='spend', usd=round(float(usd), 8), estimate=True))
        if left:
            log(f'{len(left)} call(s) abandoned under way; reported at their upper estimate, ${sum(left):.6f}')
    if inbox:                                                          # one answer per agent of every message, before done
        inbox.close('the run was stopped first' if stop.is_set() else 'the run ended first')
    s = result.get('summary') or {}
    log(json.dumps({k: s.get(k) for k in ('run_id', 'status', 'reason', 'rounds_done', 'agent_rounds', 'spent_usd', 'stream')}))
    say(dict(type='done'))
    PROTO.close()
    os._exit(0 if (s.get('status') in ('finished', 'stopped') or stop.is_set()) else 1)


if __name__ == '__main__':
    main()
