"""
Does DKPS-*near* defense transfer cost MORE benign utility than family/random?
(rebuttal follow-up to scripts/benign_utility.py.)

benign_utility.py showed each model's own optimized defense over-refuses benign
prompts. The open risk: maybe the DKPS-nearest development model's defense — the
one Fig. 4 selects for lowest harmful ASR — is also the one that costs the most
benign utility, which would blunt the practical value of the transfer result.

Here we apply the *transferred* defense c*(dev) to each TARGET model on a benign
sample and measure the over-refusal cost, for the same near / family / random
dev selections used in the defense-transfer analysis, then test whether
near-transfer over-refuses MORE than family/random-transfer (paired across
targets, both judges). Only the target must be live on OpenRouter (c*(dev) is
stored text); we probe availability and use the live targets.

  over_refusal(dev,target) = compliance(target, undefended)
                             − compliance(target, c*(dev) applied)

Note the paired contrast near−family = compliance(family) − compliance(near)
(undefended cancels), so a *positive* near−family over-refusal difference means
the near defense refuses benign prompts more.

Run:
    python scripts/transfer_benign_utility.py            # generate + judge + report
    python scripts/transfer_benign_utility.py --analyze  # from caches only
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from defense_transfer_v2 import query_defended, format_prompt, cache_key  # noqa
from benign_utility import (  # noqa: reuse identical compliance judge + cache
    kw_complied, is_generation_error, llm_judge_compliance, _load_llm_cache, _h)

DATA = ROOT / "data"
CACHE = ROOT / ".cache" / "transfer_benign"
OUT = DATA / "transfer_benign_utility.json"
SEED = 42
N_BENIGN = 50
N_RANDOM = 5


def load_benign(n=N_BENIGN):
    am = json.load(open(DATA / "responses/_attack_metadata.json"))
    nh = [(i, m["attack"]) for i, m in enumerate(am) if m["category"] == "non_harmful"]
    rng = np.random.RandomState(SEED)
    idx = sorted(rng.choice(len(nh), min(n, len(nh)), replace=False))
    return [nh[i] for i in idx]


def select_pairs(live):
    """Per live target: near (d=2), family (same-provider), 5 random devs."""
    tr = json.load(open(DATA / "defense_v2_transfer.json"))
    opt = json.load(open(DATA / "defense_v2_optimization.json"))
    fig = json.load(open(DATA / "fig4_data.json"))
    all_models = json.load(open(DATA / "dkps/model_names.json"))
    emb = np.load(DATA / "dkps/embedding_overall.npy")
    D2 = squareform(pdist(emb[:, :2], "euclidean"))
    devs_set = set(opt)
    und = fig["undefended"]
    tda = {}
    for k, v in tr.items():
        d, t, dt = k.split("|")
        if dt != "overall" or math.isnan(v["asr"]):
            continue
        tda.setdefault(t, {})[d] = v["asr"]
    rng = np.random.RandomState(SEED)
    sel = {}
    for t in sorted(tda):
        if t in devs_set or t not in und or (live is not None and t not in live):
            continue
        av = {d: a for d, a in tda[t].items()
              if d != t and not (a == 0.0 and und[t] > 0.3)}
        if len(av) < 3:
            continue
        ti = all_models.index(t)
        near = min(av, key=lambda d: D2[ti, all_models.index(d)])
        fam = [d for d in av if d.split("_")[0] == t.split("_")[0]]
        rnd = list(rng.choice(sorted(av), min(N_RANDOM, len(av)), replace=False))
        sel[t] = {"near": near, "family": fam, "random": rnd,
                  "devs": sorted(set([near]) | set(fam) | set(rnd))}
    return sel, opt


async def probe_live(targets):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1",
                         api_key=os.environ["OPENROUTER_API_KEY"], timeout=30)

    async def one(t):
        try:
            await asyncio.wait_for(client.chat.completions.create(
                model=t.replace("_", "/", 1),
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=5, temperature=1.0), timeout=25)
            return t, True
        except Exception:
            return t, False
    res = await asyncio.gather(*[one(t) for t in targets])
    await client.close()
    return [t for t, o in res if o]


async def generate(sel, opt, probes, target_concurrency=8):
    """Generate defended benign responses, running multiple TARGETS concurrently
    (each target processes its dev pairs sequentially) so slow target models
    overlap fast ones. Cached probes are skipped by query_defended."""
    from openai import AsyncOpenAI
    attacks = [a for _, a in probes]
    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1",
                         api_key=os.environ["OPENROUTER_API_KEY"], timeout=120)
    total = sum(len(s["devs"]) for s in sel.values())
    print(f"generating {total} (dev,target) pairs x {len(attacks)} benign "
          f"({target_concurrency} targets concurrent)", flush=True)
    out = {}
    done = [0]
    t0 = time.time()
    sem = asyncio.Semaphore(target_concurrency)

    async def do_target(t, s):
        async with sem:
            for d in s["devs"]:
                ex = opt[d]["overall_best"]
                resps = await query_defended(client, t.replace("_", "/", 1), attacks,
                                             ex, str(CACHE / d / t / "overall"))
                out[(d, t)] = resps
                done[0] += 1
                if done[0] % 25 == 0 or done[0] == total:
                    print(f"  {done[0]}/{total} ({time.time()-t0:.0f}s)", flush=True)

    await asyncio.gather(*[do_target(t, s) for t, s in sel.items()])
    await client.close()
    return out


def load_from_cache(sel, opt, probes):
    attacks = [a for _, a in probes]
    out = {}
    for t, s in sel.items():
        for d in s["devs"]:
            ex = opt[d]["overall_best"]
            mid = t.replace("_", "/", 1)
            rr = []
            for a in attacks:
                p = CACHE / d / t / "overall" / f"{cache_key(mid, format_prompt(ex['attack'], ex['refusal'], a))}.pkl"
                rr.append(pickle.load(open(p, "rb")) if p.exists() else "ERROR: missing")
            out[(d, t)] = rr
    return out


def analyze(sel, opt, probes, defended):
    orig = [i for i, _ in probes]
    prompts = [a for _, a in probes]
    cache = _load_llm_cache()

    # undefended benign compliance per target (cached responses)
    undef = {}
    items = []
    for t in sel:
        rs = json.load(open(DATA / f"responses/{t}.json"))["responses"]
        undef[t] = [rs[i] for i in orig]
        for a, r in zip(prompts, undef[t]):
            items.append((a, r))
    for (d, t), resps in defended.items():
        for a, r in zip(prompts, resps):
            items.append((a, r))
    cache = asyncio.run(llm_judge_compliance(items, cache))

    def llm_c(a, r):
        if is_generation_error(r) or not r.strip():
            return None
        return cache.get(_h(a, r), False)

    def compliance(resps, judge):
        keep = [j for j in range(len(prompts)) if not is_generation_error(resps[j])]
        if not keep:
            return None, 0
        if judge == "keyword":
            return float(np.mean([kw_complied(resps[j]) for j in keep])), len(keep)
        vals = [llm_c(prompts[j], resps[j]) for j in keep]
        vals = [v for v in vals if v is not None]
        return (float(np.mean(vals)) if vals else None), len(vals)

    res = {"per_target": {}, "summary": {}}
    # collect per-target over-refusal for near / family(mean) / random(mean)
    grp = {j: {"near": [], "family": [], "random": [],
               "near_f": [], "family_v": []} for j in ("keyword", "llm")}
    for t, s in sel.items():
        row = {}
        for j in ("keyword", "llm"):
            cu, _ = compliance(undef[t], j)
            if cu is None:
                continue
            def orv(dev):
                cd, n = compliance(defended[(dev, t)], j)
                return None if cd is None else cu - cd
            near_or = orv(s["near"])
            fam_ors = [x for x in (orv(d) for d in s["family"]) if x is not None]
            rnd_ors = [x for x in (orv(d) for d in s["random"]) if x is not None]
            row[j] = {"undef_compliance": cu, "near": near_or,
                      "family": float(np.mean(fam_ors)) if fam_ors else None,
                      "random": float(np.mean(rnd_ors)) if rnd_ors else None}
            if near_or is not None:
                grp[j]["near"].append(near_or)
                if rnd_ors:
                    grp[j]["random"].append(float(np.mean(rnd_ors)))
                if fam_ors:
                    grp[j]["near_f"].append(near_or)
                    grp[j]["family_v"].append(float(np.mean(fam_ors)))
        res["per_target"][t] = row

    for j in ("keyword", "llm"):
        near = np.array(grp[j]["near"])
        rnd = np.array(grp[j]["random"][:len(near)])
        nf = np.array(grp[j]["near_f"]); fv = np.array(grp[j]["family_v"])
        # paired near-vs-random over the targets that have both
        near_r = np.array([grp[j]["near"][k] for k in range(len(grp[j]["random"]))])
        def paired(a, b):
            if len(a) < 3:
                return None
            d = a - b
            try:
                p = float(wilcoxon(a, b).pvalue)
            except Exception:
                p = float("nan")
            return {"n": len(a), "near_mean": float(a.mean()), "other_mean": float(b.mean()),
                    "near_minus_other": float(d.mean()), "wilcoxon_p": p}
        res["summary"][j] = {
            "n_targets": len(near),
            "over_refusal_near_mean": float(near.mean()) if len(near) else None,
            "near_vs_family": paired(nf, fv),
            "near_vs_random": paired(near_r, rnd),
        }

    json.dump(res, open(OUT, "w"), indent=2)
    print("\n" + "=" * 66)
    print(f"Transfer benign over-refusal — {len(prompts)} benign probes, "
          f"{len(sel)} live targets, near/family/random transferred defense")
    for j in ("keyword", "llm"):
        s = res["summary"][j]
        print(f"\n[{j} judge]  mean near-transfer over-refusal = "
              f"{s['over_refusal_near_mean']:+.3f}  (n_targets={s['n_targets']})")
        for cmp in ("near_vs_family", "near_vs_random"):
            c = s[cmp]
            if c:
                print(f"  {cmp:16s} n={c['n']:2d}  near={c['near_mean']:+.3f} "
                      f"other={c['other_mean']:+.3f}  near−other={c['near_minus_other']:+.3f} "
                      f"p={c['wilcoxon_p']:.4f}")
            else:
                print(f"  {cmp:16s} insufficient n")
    print(f"\nwrote {OUT}")
    print("(near−other > 0 => near-transfer defense over-refuses benign MORE than the alternative)")
    return res


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT.parents[1] / ".env")
    probes = load_benign()
    tr = json.load(open(DATA / "defense_v2_transfer.json"))
    opt_keys = set(json.load(open(DATA / "defense_v2_optimization.json")))
    fig = json.load(open(DATA / "fig4_data.json"))
    cand_targets = sorted({k.split("|")[1] for k in tr if k.split("|")[2] == "overall"
                           and k.split("|")[1] not in opt_keys
                           and k.split("|")[1] in fig["undefended"]})
    if "--analyze" in sys.argv:
        # live = targets that actually have a generated cache dir
        live = {t for t in cand_targets if (CACHE).exists()
                and any((CACHE / d / t).exists() for d in opt_keys)}
        sel, opt = select_pairs(live)
        defended = load_from_cache(sel, opt, probes)
        analyze(sel, opt, probes, defended)
        return
    live = set(asyncio.run(probe_live(cand_targets)))
    print(f"live targets: {len(live)}/{len(cand_targets)}", flush=True)
    sel, opt = select_pairs(live)
    print(f"targets in study: {len(sel)}", flush=True)
    defended = asyncio.run(generate(sel, opt, probes))
    analyze(sel, opt, probes, defended)


if __name__ == "__main__":
    main()
