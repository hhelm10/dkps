"""Send one position-frame event (axis names for a run's fixed position frame) to a run on swint.

The latest frame with a matching space wins, so the placeholder axes on the position events can stay. The id is built
from the run, the feature and the space, so sending it again inserts nothing. Defaults reproduce the event sent to the
replay run on 2026-12-18. The names come from the library papers loading most heavily on each end of PC1-PC3 of the
quantum subfield library (1,832 papers; 7.0%, 3.3%, 2.4% of variance), negative end first:
  PC1  quantum computing surveys and principles        vs. XOR / Boolean communication lower bounds
  PC2  communication protocols (shared randomness, AM) vs. Boolean function representation, testing and queries
  PC3  quantum vs. classical proofs and oracle queries  vs. spin glasses and bosonic systems

    python swarm/swint_send_frame.py --key-file KEY [--run RUN --swarm SWARM --ts ISO --axes A B C] [--dry]
"""
import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from live_run import ulid  # noqa: E402
from swint_resend_edges import REPLAY, post  # noqa: E402  (staging URL only, key never printed)

AXES = ['quantum computing vs. comm. complexity', 'comm. protocols vs. Boolean functions', 'proofs and queries vs. many-body physics']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--key-file', required=True)
    ap.add_argument('--run', default=REPLAY)
    ap.add_argument('--swarm', default='research-complexity-replay')
    ap.add_argument('--ts', default='2026-12-07T00:00:00+00:00', help="the run's start")
    ap.add_argument('--space', default='library-pca-50')
    ap.add_argument('--axes', nargs=3, default=AXES)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    assert all(len(x) <= 40 for x in a.axes), 'axis names are at most 40 characters'
    ts = datetime.fromisoformat(a.ts)
    e = dict(id=ulid(ts, f'{a.run}|position-frame|{a.space}'), ts=ts.isoformat(), kind='observation', agent_id='monitor', parent_id=None,
             payload=dict(feature='position-frame', space=a.space, axes=list(a.axes)), refs=None)
    print(json.dumps(e))
    if not a.dry:
        key = open(os.path.expanduser(a.key_file)).read().strip()
        print(post(key, dict(run=dict(id=a.run, swarm=a.swarm), events=[e])))


if __name__ == '__main__':
    main()
