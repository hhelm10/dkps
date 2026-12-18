"""POST replay batches (swint_replay.py output) to a swint ingest endpoint, in order, and report what it accepted.

The key is read from a file and never printed or logged. HTTPS only; redirects are refused (they could carry the key
elsewhere). Batches are idempotent on the server (event ids are fixed), so a rerun inserts nothing twice.

    python swarm/swint_post.py DIR --url https://staging.themarc.ai/api --key-file ~/.swint-keys/staging-ingest.key
"""
import argparse
import glob
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--url', required=True)
    ap.add_argument('--key-file', required=True)
    ap.add_argument('--limit', type=int, default=None, help='only the first N batches')
    a = ap.parse_args()
    u = urllib.parse.urlsplit(a.url)
    assert u.scheme == 'https' and u.hostname, 'the URL must be https'
    key = open(os.path.expanduser(a.key_file)).read().strip()
    op = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl.create_default_context()), _NoRedirect)
    files = sorted(glob.glob(os.path.join(a.dir, 'batches', '*.json')))[:a.limit]
    tot = dict(batches=0, sent_events=0, accepted=0, inserted=0, failed=[])
    for p in files:
        body = open(p, 'rb').read()
        n = len(json.loads(body)['events'])
        req = urllib.request.Request(a.url.rstrip('/') + '/v1/ingest', data=body, method='POST',
                                     headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
        for attempt in range(4):
            try:
                with op.open(req, timeout=60) as r:
                    res = json.loads(r.read())
                tot['batches'] += 1; tot['sent_events'] += n
                tot['accepted'] += int(res.get('accepted', 0)); tot['inserted'] += int(res.get('inserted', 0))
                print(f'{os.path.basename(p)}: sent {n}, accepted {res.get("accepted")}, inserted {res.get("inserted")}', flush=True)
                break
            except urllib.error.HTTPError as e:
                msg = e.read()[:400].decode(errors='replace')
                if e.code < 500 or attempt == 3:
                    tot['failed'].append((os.path.basename(p), e.code, msg)); print(f'{os.path.basename(p)}: HTTP {e.code} {msg}', flush=True); break
            except (urllib.error.URLError, OSError) as e:
                if attempt == 3:
                    tot['failed'].append((os.path.basename(p), 'unreachable', type(getattr(e, 'reason', e)).__name__))
                    print(f'{os.path.basename(p)}: unreachable ({type(getattr(e, "reason", e)).__name__})', flush=True); break
            time.sleep(2 ** attempt)
        if tot['failed'] and tot['batches'] == 0:
            break                                                      # the first batch failed: stop, do not repeat the error
    print(json.dumps(tot, indent=1))
    sys.exit(1 if tot['failed'] else 0)


if __name__ == '__main__':
    main()
