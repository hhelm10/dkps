"""Monitor for the P vs NP swarm: dead-end and redundancy alerts in the perspective space.

Position of agent i at round t: its answers to the eight probe questions (pnp_run.PROBES), each embedded
(text-embedding-3-small) and taken relative to the mean answer to that question over everything observed so
far (the conditional mean given the question), concatenated and scaled to unit length. Distances are cosine
distances. The sensitivity x is a percentile: "close" means within the x-th percentile of the pairwise
distances between the round-1 positions (every agent on a different angle), recomputed each round with the
current centring.

Alerts at round t, for each live agent:
  dead end   the referee ruled its attempt a dead end this round, or its position is close to the position
             at which any attempt was ruled a dead end (its own earlier ones included)
  redundant  it is in a group of live agents all close to one another (complete linkage cut at the threshold);
             one member per group is kept (best referee verdict, then the one that moved least this round, i.e.
             was there first, then the lowest index) and the others are flagged
  sink       (a kind of dead end) it has not moved: its positions over the last `window` rounds (since it last
             changed line of work) are all within the threshold of one another, i.e. it is redundant with its own
             recent past. A sink the gatekeeper does not let continue is recorded as a dead end, so other agents
             that come close to it are alerted too.
             With sink_x set (averaged sinks): positions are first averaged over windows of `window` rounds, which
             cancels the round-to-round rewording of the answers; the agent's drift is the cosine distance between
             its mean position over the last `window` rounds and over the `window` rounds before, and it is a sink if
             that drift is below the sink_x-th percentile of all drifts observed so far (every agent, every round).
An alert the gatekeeper let continue is not raised again for the same agent and the same dead ends / keeper.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

RANK = {'promising lead': 0, 'needs work': 1, 'dead end': 2}


def positions(raw):
    """raw: {(t, i): (P, D) array of unit answer embeddings}. Returns {(t, i): unit vector}."""
    keys = sorted(raw)
    X = np.stack([raw[k] for k in keys])                               # n x P x D
    X = X - X.mean(0)                                                  # relative to the mean answer per question
    X = X.reshape(len(keys), -1)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return dict(zip(keys, X))


def detect(raw, t, alive, dead, verdicts, x, approved, window=None, since=None, sink_x=None, given=None):
    """raw: answer embeddings for every observed (round, agent) up to round t; alive: live agents at round t;
    dead: [(round, agent, id)] dead ends recorded so far (this round's included); verdicts: {agent: verdict} at t;
    approved: set of keys already let through. Returns (alerts, threshold)."""
    if given is not None:                                              # positions and threshold set from outside
        pos, thr, allD = given['pos'], given['thr'], given['ref']     # (e.g. the library's PCA space; see pnp_run)
        keys = sorted(pos)
    else:
        pos = positions(raw)
        keys = sorted(pos)
        F = np.stack([pos[k] for k in keys])
        D = 1 - F @ F.T
        r1 = np.array([k[0] == 0 for k in keys])
        allD = D[np.ix_(r1, r1)][np.triu_indices(int(r1.sum()), 1)]   # round 1: every agent on a different angle
        thr = float(np.percentile(allD, x))
    pct = lambda d: float(np.mean(allD < d) * 100)
    alerts = {}
    for i in alive:
        v = pos[(t, i)]
        hits = []
        for (t0, i0, did) in dead:
            if (t0, i0) == (t, i):
                hits.append(dict(id=did, dist=0.0, pct=0.0, own=True))
            elif did.startswith('K') and i0 == i:                       # its own sink: it was moved off it already
                continue
            elif (t0, i0) in pos and (t0 < t or i0 != i):
                d = float(1 - v @ pos[(t0, i0)])
                if d < thr:
                    hits.append(dict(id=did, dist=d, pct=pct(d), own=False))
        key = (i, 'dead end', tuple(sorted(h['id'] for h in hits)))
        if hits and key not in approved:
            alerts.setdefault(i, []).append(dict(kind='dead end', dead=sorted(hits, key=lambda h: h['dist']), key=key))
    if window and sink_x is not None:
        since = since or {}
        agents = sorted({k[1] for k in keys})
        unit = lambda v: v / np.linalg.norm(v)
        mean = lambda i, a, b: unit(np.mean([pos[(s_, i)] for s_ in range(a, b + 1)], 0))
        full = lambda i, a, b: all((s_, i) in pos for s_ in range(a, b + 1))
        pool = [float(1 - mean(i, u - window + 1, u) @ mean(i, u - 2 * window + 1, u - window))
                for u in range(2 * window - 1, t + 1) for i in agents if full(i, u - 2 * window + 1, u)]
        if pool:
            sthr = float(np.percentile(pool, sink_x))
            for i in alive:
                a = t - 2 * window + 1
                if a < since.get(i, 0) or not full(i, a, t):
                    continue
                d = float(1 - mean(i, t - window + 1, t) @ mean(i, a, t - window))
                key = (i, 'sink', t)
                if d < sthr and key not in approved:
                    alerts.setdefault(i, []).append(dict(kind='sink', dist=d, pct=float(np.mean(np.array(pool) < d) * 100),
                                                         window=window, key=key, avg=True))
    elif window:
        since = since or {}
        for i in alive:
            ts = list(range(t - window, t + 1))
            if ts[0] < since.get(i, 0) or any((s_, i) not in pos for s_ in ts):
                continue
            W = np.stack([pos[(s_, i)] for s_ in ts])
            d = float((1 - W @ W.T).max())                            # farthest apart over the window
            key = (i, 'sink', t)
            if d < thr and key not in approved:
                alerts.setdefault(i, []).append(dict(kind='sink', dist=d, pct=pct(d), window=window, key=key))
    if len(alive) >= 2:
        A = np.stack([pos[(t, i)] for i in alive])
        lab = fcluster(linkage(A, 'complete', metric='cosine'), thr, 'distance')
        for c in np.unique(lab):
            grp = [alive[k] for k in np.flatnonzero(lab == c)]
            if len(grp) < 2:
                continue
            step = {i: float(1 - pos[(t, i)] @ pos[(t - 1, i)]) if (t - 1, i) in pos else 0.0 for i in grp}
            keep = min(grp, key=lambda i: (RANK[verdicts[i]], step[i], i))
            for i in grp:
                if i == keep:
                    continue
                d = max(float(1 - pos[(t, i)] @ pos[(t, j)]) for j in grp if j != i)
                key = (i, 'redundant', keep)
                if key not in approved:
                    alerts.setdefault(i, []).append(dict(kind='redundant', keep=keep, group=grp, dist=d, pct=pct(d),
                                                         key=key))
    return alerts, thr, pos
