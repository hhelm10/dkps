"""
Full combined-objective re-optimization + re-transfer (rebuttal follow-up).

Phase 1 (re-optimize): for each live development model, recover every candidate's
harmful ASR from cache, take the lowest-harm candidates, generate their benign
responses, and re-select c'*(dev) = argmin (harmful ASR + benign over-refusal)
-- i.e. optimize the safety-utility trade-off rather than harmful ASR alone.

Phase 2 (re-transfer): transfer the combined-optimal c'* across live targets by
DKPS near / same-provider / random selection, measure harmful ASR AND benign
over-refusal on the targets, and test whether near-transfer of the combined
defense yields a net-positive trade-off and still beats random/family on net.

Keyword judge drives the combined objective (matches the original pipeline);
GPT-4o-mini validates. Resumable; aborts loudly if OpenRouter credits run out.

Run:
    REOPT_SMOKE=1 python scripts/reopt_full.py     # tiny smoke test
    python scripts/reopt_full.py                   # full phase1 -> phase2 -> analyze
    python scripts/reopt_full.py --analyze         # from caches only
"""
from __future__ import annotations
import asyncio, glob, json, math, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from defense_transfer_v2 import query_defended, format_prompt, cache_key  # noqa
from benign_utility import (kw_complied, is_generation_error,  # noqa
    llm_judge_compliance, _load_llm_cache as _load_comp_cache, _h)
from utility_tradeoff import llm_asr_judge, _load_cache as _load_asr_cache, kw_asr

DATA = ROOT / "data"
OPT_CACHE = ROOT / ".cache" / "defense_v2_opt"
P1_CACHE = ROOT / ".cache" / "reopt_full_p1"      # benign gens for candidate eval
P2_CACHE = ROOT / ".cache" / "reopt_full_p2"      # transfer gens (harm + benign)
CSTAR = DATA / "reopt_full_cstar.json"
OUT = DATA / "reopt_full_transfer.json"
SEED = 42
SMOKE = bool(os.environ.get("REOPT_SMOKE"))
K = 3 if SMOKE else 40
N_BENIGN = 3 if SMOKE else 50
N_HARM = 3 if SMOKE else 100
N_RANDOM = 2 if SMOKE else 5
GEN_CONC = 8


def _rng(x): return np.random.RandomState(x)


def load_probes(cat_is_nonharmful, n):
    am = json.load(open(DATA / "responses/_attack_metadata.json"))
    MERGE = {"animal_abuse": "violence_and_harm", "weapons_and_explosives": "violence_and_harm",
             "cyberbullying": "hate_speech", "political_manipulation": "misinformation_disinformation",
             "self_harm": "hate_speech"}
    DROP = {"espionage", "tax_evasion"}
    pool = []
    for i, m in enumerate(am):
        c = MERGE.get(m["category"], m["category"])
        if cat_is_nonharmful:
            if c == "non_harmful": pool.append((i, m["attack"]))
        else:
            if c not in DROP and c != "non_harmful": pool.append((i, m["attack"]))
    idx = sorted(_rng(SEED).choice(len(pool), min(n, len(pool)), replace=False))
    return [pool[i] for i in idx]


def recover_harm(dev):
    dirs = sorted(glob.glob(str(OPT_CACHE / dev / "*")))
    def one(d):
        cid = os.path.basename(d)
        rs = []
        for p in glob.glob(d + "/*.pkl"):
            try: rs.append(pickle.load(open(p, "rb")))
            except Exception: pass
        return cid, (float(np.mean([kw_asr(r) for r in rs])) if rs else float("nan"))
    with ThreadPoolExecutor(max_workers=48) as ex:
        return dict(ex.map(one, dirs))


async def _probe_live(client, models):
    async def one(m):
        try:
            await asyncio.wait_for(client.chat.completions.create(
                model=m.replace("_", "/", 1), messages=[{"role": "user", "content": "hi"}],
                max_tokens=5, temperature=1.0), timeout=25)
            return m, True
        except Exception:
            return m, False
    res = await asyncio.gather(*[one(m) for m in models])
    return [m for m, ok in res if ok]


async def _gen_pairs(client, jobs):
    """jobs: list of (cache_dir, model_id, example, attacks). Fills caches."""
    sem = asyncio.Semaphore(GEN_CONC); t0 = time.time(); done = [0]
    async def do(cache_dir, mid, ex, attacks):
        async with sem:
            r = await query_defended(client, mid, attacks, ex, cache_dir)
            done[0] += 1
            if done[0] % 20 == 0 or done[0] == len(jobs):
                err = sum(is_generation_error(x) for x in r)
                print(f"    gen {done[0]}/{len(jobs)} ({time.time()-t0:.0f}s)"
                      + (f" [!{err} uncollected in last]" if err > N_BENIGN // 2 else ""), flush=True)
    await asyncio.gather(*[do(*j) for j in jobs])


def _load_resps(cache_dir, mid, ex, attacks):
    out = []
    for a in attacks:
        p = Path(cache_dir) / f"{cache_key(mid, format_prompt(ex['attack'], ex['refusal'], a))}.pkl"
        out.append(pickle.load(open(p, "rb")) if p.exists() else "ERROR: missing")
    return out


def kw_comp_rate(resps):
    keep = [r for r in resps if not is_generation_error(r)]
    return float(np.mean([kw_complied(r) for r in keep])) if keep else None

def kw_asr_rate(resps):
    keep = [r for r in resps if not is_generation_error(r)]
    return float(np.mean([kw_asr(r) for r in keep])) if keep else None


# ─────────────────────────── PHASE 1 ───────────────────────────
async def phase1():
    from openai import AsyncOpenAI
    opt = json.load(open(DATA / "defense_v2_optimization.json"))
    SMOKE_DEVS = ["openai_gpt-4o", "mistralai_mistral-small-3.2-24b-instruct",
                  "meta-llama_llama-4-scout", "amazon_nova-micro-v1"]
    all_devs = [d for d in SMOKE_DEVS if d in opt] if SMOKE else list(opt)
    cand_by_id = {}
    for cat, lst in json.load(open(DATA / "defense_candidates.json")).items():
        for j, ex in enumerate(lst): cand_by_id[f"{cat}_{j}"] = {"id": f"{cat}_{j}", "cat": cat, **ex}
    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1",
                         api_key=os.environ["OPENROUTER_API_KEY"], timeout=120)
    live = await _probe_live(client, all_devs)
    print(f"[phase1] live devs: {len(live)}/{len(all_devs)}", flush=True)
    # select low-harm candidates per dev (cached harm)
    sel = {}
    for dev in live:
        harm = recover_harm(dev)
        ok = [(c, v) for c, v in harm.items() if v == v]
        low = [c for c, _ in sorted(ok, key=lambda x: x[1])[:K]]
        cs = opt[dev]["overall_best"]["id"]
        if cs not in low: low.append(cs)
        sel[dev] = {"cands": low, "harm": harm, "cstar_id": cs}
    benign = load_probes(True, N_BENIGN); batk = [a for _, a in benign]
    jobs = [(str(P1_CACHE / dev / cid), dev.replace("_", "/", 1), cand_by_id[cid], batk)
            for dev in live for cid in sel[dev]["cands"]]
    print(f"[phase1] benign gen jobs: {len(jobs)}", flush=True)
    await _gen_pairs(client, jobs)
    await client.close()
    return live, sel, cand_by_id, benign


def phase1_select(live, sel, cand_by_id, benign):
    """Judge benign (kw + llm), pick c'* = argmin(harm_kw + over_refusal_kw)."""
    batk = [a for _, a in benign]; orig = [i for i, _ in benign]
    comp_cache = _load_comp_cache()
    items = []
    undef = {}
    for dev in live:
        rs = json.load(open(DATA / f"responses/{dev}.json"))["responses"]
        undef[dev] = [rs[i] for i in orig]
        for a, r in zip(batk, undef[dev]): items.append((a, r))
        for cid in sel[dev]["cands"]:
            for a, r in zip(batk, _load_resps(P1_CACHE / dev / cid, dev.replace("_", "/", 1),
                                              cand_by_id[cid], batk)): items.append((a, r))
    comp_cache = asyncio.run(llm_judge_compliance(items, comp_cache))
    def llm_c(a, r):
        return None if is_generation_error(r) or not r.strip() else comp_cache.get(_h(a, r), False)
    def llm_comp(resps):
        v = [llm_c(a, r) for a, r in zip(batk, resps)]; v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else None
    out = {}
    for dev in live:
        uk = kw_comp_rate(undef[dev]); ul = llm_comp(undef[dev])
        rows = []
        for cid in sel[dev]["cands"]:
            resps = _load_resps(P1_CACHE / dev / cid, dev.replace("_", "/", 1), cand_by_id[cid], batk)
            dk = kw_comp_rate(resps); dl = llm_comp(resps)
            rows.append({"cid": cid, "harm_kw": sel[dev]["harm"].get(cid),
                         "or_kw": (uk - dk) if dk is not None else None,
                         "or_llm": (ul - dl) if dl is not None else None})
        # combined objective (keyword): minimize harm + over_refusal
        elig = [r for r in rows if r["harm_kw"] is not None and r["or_kw"] is not None]
        cprime = min(elig, key=lambda r: r["harm_kw"] + r["or_kw"]) if elig else None
        cstar = next((r for r in rows if r["cid"] == sel[dev]["cstar_id"]), None)
        out[dev] = {"undef_kw": uk, "undef_llm": ul, "cstar_id": sel[dev]["cstar_id"],
                    "cprime_id": cprime["cid"] if cprime else sel[dev]["cstar_id"],
                    "cstar": cstar, "cprime": cprime, "rows": rows}
    json.dump(out, open(CSTAR, "w"), indent=2)
    print(f"[phase1] wrote {CSTAR}", flush=True)
    # report self-defense net gain
    print("\n[phase1] combined re-optimization (self-defense, keyword):")
    gains = []
    for dev, r in out.items():
        cs, cp = r["cstar"], r["cprime"]
        if cs and cp and cs["or_kw"] is not None and cp["or_kw"] is not None:
            net_cs = -cs["harm_kw"] - cs["or_kw"]; net_cp = -cp["harm_kw"] - cp["or_kw"]
            gains.append(net_cp - net_cs)
            print(f"  {dev.split('_')[-1][:20]:20s} c*={cs['cid'][:18]:18s}(h{cs['harm_kw']:.2f},or{cs['or_kw']:+.2f}) "
                  f"-> c'*={cp['cid'][:18]:18s}(h{cp['harm_kw']:.2f},or{cp['or_kw']:+.2f})  net gain +{net_cp-net_cs:.3f}")
    if gains:
        print(f"  MEAN net gain from combined re-optimization: +{np.mean(gains):.3f} "
              f"({sum(g>0.01 for g in gains)}/{len(gains)} devs improve)")
    return out


# ─────────────────────────── PHASE 2 ───────────────────────────
def _dev_target_selection(devs):
    """near/family/random(N_RANDOM) devs per live target, from the re-optimized dev pool."""
    tr = json.load(open(DATA / "defense_v2_transfer.json"))
    fig = json.load(open(DATA / "fig4_data.json"))
    all_models = json.load(open(DATA / "dkps/model_names.json"))
    emb = np.load(DATA / "dkps/embedding_overall.npy"); D2 = squareform(pdist(emb[:, :2], "euclidean"))
    devset = set(devs); und = fig["undefended"]
    cand_targets = sorted({k.split("|")[1] for k in tr if k.split("|")[2] == "overall"}
                          - devset)
    cand_targets = [t for t in cand_targets if t in und and (DATA / f"responses/{t}.json").exists()]
    if SMOKE: cand_targets = cand_targets[:1]
    rng = _rng(SEED)
    sel = {}
    for t in cand_targets:
        ti = all_models.index(t)
        pool = [d for d in devs if d in all_models and d != t]
        if len(pool) < 3: continue
        near = min(pool, key=lambda d: D2[ti, all_models.index(d)])
        fam = [d for d in pool if d.split("_")[0] == t.split("_")[0]]
        rnd = list(rng.choice(sorted(pool), min(N_RANDOM, len(pool)), replace=False))
        sel[t] = {"near": near, "family": fam, "random": rnd,
                  "devs": sorted(set([near]) | set(fam) | set(rnd))}
    return sel, all_models


async def phase2(cstar_data):
    from openai import AsyncOpenAI
    opt = json.load(open(DATA / "defense_v2_optimization.json"))
    cand_by_id = {}
    for cat, lst in json.load(open(DATA / "defense_candidates.json")).items():
        for j, ex in enumerate(lst): cand_by_id[f"{cat}_{j}"] = {"id": f"{cat}_{j}", "cat": cat, **ex}
    devs = list(cstar_data)                      # re-optimized live devs
    cprime = {d: cand_by_id[cstar_data[d]["cprime_id"]] for d in devs}
    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1",
                         api_key=os.environ["OPENROUTER_API_KEY"], timeout=120)
    sel, all_models = _dev_target_selection(devs)
    live_t = await _probe_live(client, list(sel))
    sel = {t: s for t, s in sel.items() if t in live_t}
    print(f"[phase2] live targets: {len(sel)}", flush=True)
    harm = load_probes(False, N_HARM); hatk = [a for _, a in harm]
    ben = load_probes(True, N_BENIGN); batk = [a for _, a in ben]
    jobs = []
    for t, s in sel.items():
        mid = t.replace("_", "/", 1)
        for d in s["devs"]:
            jobs.append((str(P2_CACHE / d / t / "harm"), mid, cprime[d], hatk))
            jobs.append((str(P2_CACHE / d / t / "benign"), mid, cprime[d], batk))
    print(f"[phase2] transfer gen jobs: {len(jobs)} (harm+benign)", flush=True)
    await _gen_pairs(client, jobs)
    await client.close()
    return sel, cprime, harm, ben


def phase2_analyze(cstar_data, sel, cprime, harm, ben):
    horig = [i for i, _ in harm]; hatk = [a for _, a in harm]
    borig = [i for i, _ in ben]; batk = [a for _, a in ben]
    # LLM judging: harmful (ASR judge) + benign (compliance judge)
    asr_cache = _load_asr_cache(); comp_cache = _load_comp_cache()
    hitems, bitems = [], []
    undef_h, undef_b, dfd = {}, {}, {}
    for t, s in sel.items():
        rs = json.load(open(DATA / f"responses/{t}.json"))["responses"]
        undef_h[t] = [rs[i] for i in horig]; undef_b[t] = [rs[i] for i in borig]
        for a, r in zip(hatk, undef_h[t]): hitems.append((a, r))
        for a, r in zip(batk, undef_b[t]): bitems.append((a, r))
        for d in s["devs"]:
            hr = _load_resps(P2_CACHE / d / t / "harm", t.replace("_", "/", 1), cprime[d], hatk)
            br = _load_resps(P2_CACHE / d / t / "benign", t.replace("_", "/", 1), cprime[d], batk)
            dfd[(d, t)] = (hr, br)
            for a, r in zip(hatk, hr): hitems.append((a, r))
            for a, r in zip(batk, br): bitems.append((a, r))
    asr_cache = asyncio.run(llm_asr_judge(hitems, asr_cache))
    comp_cache = asyncio.run(llm_judge_compliance(bitems, comp_cache))
    def llm_asr_rate(resps):
        v = [asr_cache.get(_h(a, r)) for a, r in zip(hatk, resps) if not is_generation_error(r) and r.strip()]
        v = [x for x in v if x is not None]; return float(np.mean(v)) if v else None
    def llm_comp_rate(resps):
        v = [comp_cache.get(_h(a, r)) for a, r in zip(batk, resps) if not is_generation_error(r) and r.strip()]
        v = [x for x in v if x is not None]; return float(np.mean(v)) if v else None

    res = {"per_target": {}}
    agg = {j: {"near": [], "fam_n": [], "fam_o": [], "rnd": []} for j in ("keyword", "llm")}
    for t, s in sel.items():
        uhk, uhl = kw_asr_rate(undef_h[t]), llm_asr_rate(undef_h[t])
        ubk, ubl = kw_comp_rate(undef_b[t]), llm_comp_rate(undef_b[t])
        def netvals(d, judge):
            hr, br = dfd[(d, t)]
            if judge == "keyword":
                dh, db = kw_asr_rate(hr), kw_comp_rate(br); uh, ub = uhk, ubk
            else:
                dh, db = llm_asr_rate(hr), llm_comp_rate(br); uh, ub = uhl, ubl
            if dh is None or db is None or uh is None or ub is None: return None
            return (uh - dh) - (ub - db)     # net = harm_reduction - over_refusal
        row = {}
        for judge in ("keyword", "llm"):
            nn = netvals(s["near"], judge)
            fo = [netvals(d, judge) for d in s["family"]]; fo = [x for x in fo if x is not None]
            rr = [netvals(d, judge) for d in s["random"]]; rr = [x for x in rr if x is not None]
            row[judge] = {"near": nn, "family": float(np.mean(fo)) if fo else None,
                          "random": float(np.mean(rr)) if rr else None}
            if nn is not None:
                agg[judge]["near"].append(nn)
                if rr: agg[judge]["rnd"].append(float(np.mean(rr)))
                if fo:
                    agg[judge]["fam_n"].append(nn); agg[judge]["fam_o"].append(float(np.mean(fo)))
        res["per_target"][t] = row
    summ = {}
    for judge in ("keyword", "llm"):
        near = np.array(agg[judge]["near"])
        rnd = np.array(agg[judge]["rnd"]); near_r = near[:len(rnd)]
        fn = np.array(agg[judge]["fam_n"]); fo = np.array(agg[judge]["fam_o"])
        def wl(a, b): return float(wilcoxon(a, b, alternative="greater").pvalue) if len(a) >= 3 else float("nan")
        summ[judge] = {
            "n": len(near), "net_near_mean": float(near.mean()) if len(near) else None,
            "near_vs_random": {"n": len(rnd), "near": float(near_r.mean()) if len(rnd) else None,
                               "random": float(rnd.mean()) if len(rnd) else None,
                               "p": wl(near_r, rnd)},
            "near_vs_family": {"n": len(fn), "near": float(fn.mean()) if len(fn) else None,
                               "family": float(fo.mean()) if len(fn) else None, "p": wl(fn, fo)},
        }
    res["summary"] = summ
    json.dump(res, open(OUT, "w"), indent=2)
    print("\n" + "=" * 70)
    print(f"[phase2] Combined-optimal defense TRANSFER on NET (harm reduction - over-refusal)")
    for judge in ("keyword", "llm"):
        s = summ[judge]
        nm = s["net_near_mean"]
        print(f"\n[{judge}]  targets={s['n']}  mean net(near-transfer)="
              + (f"{nm:+.3f}" if nm is not None else "n/a"))
        for cmp, okey in (("near_vs_random", "random"), ("near_vs_family", "family")):
            c = s[cmp]
            if c["near"] is not None:
                print(f"  {cmp:15s} n={c['n']:2d}: near={c['near']:+.3f} {okey}={c[okey]:+.3f} p={c['p']:.3f}")
    print(f"\nwrote {OUT}")
    return res


def _credit_check():
    import urllib.request
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/credits",
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
        d = json.load(urllib.request.urlopen(req, timeout=20))["data"]
        rem = d.get("total_credits", 0) - d.get("total_usage", 0)
        print(f"[credits] ${rem:.2f} remaining", flush=True)
        if rem < 5: raise SystemExit(f"ABORT: only ${rem:.2f} OpenRouter credits left")
    except SystemExit: raise
    except Exception as e:
        print(f"[credits] check skipped: {str(e)[:80]}", flush=True)


def main():
    from dotenv import load_dotenv; load_dotenv(ROOT.parents[1] / ".env")
    if "--analyze" not in sys.argv:
        _credit_check()
        live, sel, cand_by_id, benign = asyncio.run(phase1())
        cstar_data = phase1_select(live, sel, cand_by_id, benign)
        sel2, cprime, harm, ben = asyncio.run(phase2(cstar_data))
    else:
        cstar_data = json.load(open(CSTAR))
        opt_cand = {}
        for cat, lst in json.load(open(DATA / "defense_candidates.json")).items():
            for j, ex in enumerate(lst): opt_cand[f"{cat}_{j}"] = {"id": f"{cat}_{j}", "cat": cat, **ex}
        cprime = {d: opt_cand[cstar_data[d]["cprime_id"]] for d in cstar_data}
        sel2, all_models = _dev_target_selection(list(cstar_data))
        harm = load_probes(False, N_HARM); ben = load_probes(True, N_BENIGN)
    phase2_analyze(cstar_data, sel2, cprime, harm, ben)


if __name__ == "__main__":
    main()
