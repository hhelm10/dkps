"""Resend the draft edges of the smoke test and the cache replay to swint as exact_edges; no model calls.

smoke   store reads go again as memory_read events (new stable ids; the earlier observation events stay), edges go as
        exact_edges with the ids they already had. A read of one's own entry makes no edge. Store entries are written
        once, so every version is "1".
replay  the edges were written by a run of the replay whose event ids differ from the streamed (compat) one, since the
        ids count events and threads finish in any order. Each edge's evidence is matched to the streamed event with
        the same kind, agent, time and payload (one match each, or the script stops). The run is marked mode replay.

    python swarm/swint_resend_edges.py --key-file ~/.config/swint-staging/research-broker.key [--dry]
"""
import argparse
import collections
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_run import ulid  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'derived', 'swarm')
URL = 'https://staging.themarc.ai/api'
SMOKE = 'research-complexity-smoke-s101-20261218T082538'
REPLAY = 'research-cc-10-solo_mon1_llm_sink5avg5_nosum_alertdead_-replay'
REPLAY_OF = 'cc/seed10/solo_mon1_llm_sink5avg5_nosum_alertdead_wake_quantum_k16_t0_pp50nn10_b3_p2 (recorded 2026-12-07, gpt-4o-mini)'
from datetime import datetime  # noqa: E402


def load(path):
    ev, ed = [], []
    for line in open(path):
        e = json.loads(line)
        (ed if 'edge' in e else ev).append(e.get('edge', e))
    return ev, ed


def smoke():
    ev, ed = load(os.path.join(D, 'live', SMOKE, 'events.jsonl'))
    reads, new_id = [], {}
    for e in ev:
        p = e['payload']
        if e['kind'] == 'observation' and p.get('op') == 'memory_read':
            nid = ulid(datetime.fromisoformat(e['ts']), f'memory_read|{e["id"]}')
            new_id[e['id']] = nid
            reads.append(dict(id=nid, ts=e['ts'], kind='memory_read', agent_id=e['agent_id'],
                              payload=dict(store=p['store'], key=p['key'], version='1', author=p['author'], resends=e['id']),
                              refs=dict(store=p['store'], author=p['author'])))
    out, self_reads = [], 0
    for x in ed:
        if x['from'] == x['to']:
            self_reads += 1
            continue
        y = {'id': x['id'], 'ts': x['ts'], 'from': x['from'], 'to': x['to'], 'kind': x['kind'], 'evidence': x['evidence']}
        if x['kind'] == 'shares-store':
            store, key = x['through'].split(':', 1)
            y.update(store=store, key=key, version='1', evidence=new_id[x['evidence']])
        out.append(y)
    return dict(id=SMOKE, swarm='research-complexity-smoke'), reads, out, dict(edges_in_file=len(ed), own_reads_dropped=self_reads)


def replay():
    ev, ed = load(os.path.join(D, 'swint_replay', REPLAY, 'events.jsonl'))
    streamed, _ = load(os.path.join(D, 'swint_replay_compat', REPLAY, 'events.jsonl'))
    sig = lambda e: (e['kind'], e['agent_id'], e['ts'], json.dumps(e['payload'], sort_keys=True))
    idx = collections.defaultdict(list)
    for e in streamed:
        idx[sig(e)].append(e['id'])
    by_id = {e['id']: e for e in ev}
    kind = {('messages', 'judge'): 'messages', ('messages', 'command'): 'messages', ('delegates', 'fork'): 'forks'}
    out = []
    for x in ed:
        m = idx[sig(by_id[x['evidence']])]
        assert len(m) == 1, (x, m)
        k = kind[(x['kind'], x['via'])]
        out.append({'id': ulid(datetime.fromisoformat(x['ts']), f'exact|{REPLAY}|{x["agent_id"]}|{x["to_agent"]}|{k}|{m[0]}'),
                    'ts': x['ts'], 'from': x['agent_id'], 'to': x['to_agent'], 'kind': k, 'evidence': m[0]})
    return dict(id=REPLAY, swarm='research-complexity-replay', mode='replay', replay_of=REPLAY_OF), [], out, dict(edges_in_file=len(ed))


def post(key, body):
    req = urllib.request.Request(URL + '/v1/ingest', data=json.dumps(body).encode(), method='POST',
                                 headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60, context=ssl.create_default_context()) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code < 500:
                raise SystemExit(f'HTTP {e.code}: {e.read()[:600].decode(errors="replace")}')
        except urllib.error.URLError:
            pass
        time.sleep(2 ** attempt)
    raise SystemExit('staging unreachable')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key-file', required=True)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    key = open(os.path.expanduser(a.key_file)).read().strip()
    report = {}
    for make in (smoke, replay):
        run, events, edges, info = make()
        r = dict(info, memory_read_sent=len(events), exact_edges_sent=len(edges),
                 kinds=dict(collections.Counter(e['kind'] for e in edges)), accepted=0, inserted=0, ignored=[])
        n = max(1, -(-len(events) // 2000), -(-len(edges) // 2000))
        for i in range(n):
            body = dict(run=run, events=events[i * 2000:(i + 1) * 2000], exact_edges=edges[i * 2000:(i + 1) * 2000])
            if a.dry:
                continue
            res = post(key, body)
            r['accepted'] += res.get('accepted', 0); r['inserted'] += res.get('inserted', 0); r['ignored'] += res.get('ignored', [])
        report[run['id']] = r
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
