"""Send only the position events of a cache-only replay (positions.jsonl, written by swint_replay.py) into its run on
swint. The run's other fields (mode, replay_of, name) are left as they are; ids are stable, so a resend inserts nothing.

    python swarm/swint_send_positions.py DIR --swarm research-complexity-replay --key-file KEY [--dry]
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swint_resend_edges import post  # noqa: E402  (staging URL only, key never printed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--swarm', required=True)
    ap.add_argument('--key-file', required=True)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    run_id = os.path.basename(os.path.normpath(a.dir))
    ev = [json.loads(line) for line in open(os.path.join(a.dir, 'positions.jsonl'))]
    assert all(e['kind'] == 'observation' and e['payload'].get('feature') == 'position' for e in ev), 'not only position events'
    assert len({e['id'] for e in ev}) == len(ev), 'duplicate ids'
    key = open(os.path.expanduser(a.key_file)).read().strip()
    res, failed = collections.Counter(), []
    for n in range(0, len(ev), 1000):
        body = dict(run=dict(id=run_id, swarm=a.swarm), events=ev[n:n + 1000])
        if a.dry:
            res['would_send'] += len(body['events'])
            continue
        try:
            r = post(key, body)
            res['batches'] += 1; res['accepted'] += r.get('accepted', 0); res['inserted'] += r.get('inserted', 0)
            if r.get('ignored'):
                failed.append(dict(batch=n // 1000, ignored=r['ignored']))
        except SystemExit as e:
            failed.append(dict(batch=n // 1000, error=str(e)[:300]))
    print(json.dumps(dict(run=run_id, events=len(ev), **res, failed=failed), indent=1))


if __name__ == '__main__':
    main()
