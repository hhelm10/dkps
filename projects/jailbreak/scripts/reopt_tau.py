"""
Over-refusal-budgeted defense optimization + transfer (rebuttal follow-up).

Standard practice in the jailbreak-defense literature is to CONDITION on an
over-refusal (false-refusal) budget and minimize ASR subject to it, rather than
optimize a harm/utility sum. We adopt that here:

    c*_tau(dev) = argmin_c  ASR_harmful(dev, c)   s.t.  over_refusal(dev, c) <= tau

This fixes the failure mode of the unconstrained sum objective
(scripts/reopt_full.py), which bought net gains by discarding harm
suppression -- the component that actually transfers -- yielding net-negative
transfer. The constraint preserves harm suppression while capping benign cost.

We then transfer c*_tau across targets by DKPS-near / same-provider / random
selection and evaluate BOTH harmful ASR and benign over-refusal on the target,
reporting the net (harm reduction - over-refusal) under both judges.

Per-dev, per-candidate harmful ASR and over-refusal come from the cached
phase-1 sweep (data/reopt_full_cstar.json); transfer generations reuse the
existing caches wherever the selected defense was already generated.

Run:
    python scripts/reopt_tau.py --tau 0.30
    python scripts/reopt_tau.py --tau 0.30 --analyze
"""
from __future__ import annotations
import asyncio, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from defense_transfer_v2 import query_defended, format_prompt, cache_key  # noqa
from benign_utility import (kw_complied, is_generation_error,  # noqa
    llm_judge_compliance, _load_llm_cache as _load_comp_cache, _h)
from utility_tradeoff import llm_asr_judge, _load_cache as _load_asr_cache, kw_asr
from reopt_full import (load_probes, _dev_target_selection, _load_resps,
    kw_asr_rate, kw_comp_rate, _probe_live, _gen_pairs, _credit_check,
    P2_CACHE, N_HARM, N_BENIGN)

DATA = ROOT / "data"
TAU_CACHE = ROOT / ".cache" / "reopt_tau"
CSTAR_IN = DATA / "reopt_full_cstar.json"


def select_tau(tau):
    """c*_tau(dev) = argmin harm s.t. over_refusal <= tau (keyword judge)."""
    d = json.load(open(CSTAR_IN))
    sel = {}
    for dev, info in d.items():
        rs = [r for r in info["rows"]
              if r.get("harm_kw") is not None and r.get("or_kw") is not None]
        ok = [r for r in rs if r["or_kw"] <= tau]
        if ok:
            best = min(ok, key=lambda r: r["harm_kw"])
            sel[dev] = {"cid": best["cid"], "harm": best["harm_kw"], "or": best["or_kw"],
                        "cstar_id": info["cstar_id"], "cprime_id": info["cprime_id"]}
    return sel, d


def cand_map():
    m = {}
    for cat, lst in json.load(open(DATA / "defense_candidates.json")).items():
        for j, ex in enumerate(lst):
            m[f"{cat}_{j}"] = {"id": f"{cat}_{j}", "cat": cat, **ex}
    return m


def cache_dir_for(dev, cid, target, kind, sel_info):
    """Reuse phase-2 caches when the tau-selected defense is the one already
    generated there (c'* from the sum objective); else use a tau-specific dir."""
    if cid == sel_info["cprime_id"]:
        return P2_CACHE / dev / target / kind
    return TAU_CACHE / cid / dev / target / kind


async def generate(tau, sel, cmap):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url="https://openrouter.ai/api/v1",
                         api_key=os.environ["OPENROUTER_API_KEY"], timeout=120)
    tsel, all_models = _dev_target_selection(list(sel))
    live_t = await _probe_live(client, list(tsel))
    tsel = {t: s for t, s in tsel.items() if t in live_t}
    print(f"[tau={tau}] devs={len(sel)}  live targets={len(tsel)}", flush=True)
    harm = load_probes(False, N_HARM); hatk = [a for _, a in harm]
    ben = load_probes(True, N_BENIGN); batk = [a for _, a in ben]
    jobs = []
    for t, s in tsel.items():
        mid = t.replace("_", "/", 1)
        for dev in s["devs"]:
            if dev not in sel: continue
            cid = sel[dev]["cid"]; ex = cmap[cid]
            for kind, atk in (("harm", hatk), ("benign", batk)):
                cd = cache_dir_for(dev, cid, t, kind, sel[dev])
                have = sum(1 for a in atk if (Path(cd) /
                    f"{cache_key(mid, format_prompt(ex['attack'], ex['refusal'], a))}.pkl").exists())
                if have < len(atk):
                    jobs.append((str(cd), mid, ex, atk))
    print(f"[tau={tau}] generation jobs needed: {len(jobs)} "
          f"(rest reused from cache)", flush=True)
    if jobs:
        await _gen_pairs(client, jobs)
    await client.close()
    return tsel, harm, ben


def analyze(tau, sel, cmap, tsel, harm, ben):
    horig = [i for i, _ in harm]; hatk = [a for _, a in harm]
    borig = [i for i, _ in ben]; batk = [a for _, a in ben]
    asr_cache = _load_asr_cache(); comp_cache = _load_comp_cache()
    hitems, bitems, store = [], [], {}
    undef_h, undef_b = {}, {}
    for t, s in tsel.items():
        try:
            rs = json.load(open(DATA / f"responses/{t}.json"))["responses"]
        except Exception:
            continue
        undef_h[t] = [rs[i] for i in horig]; undef_b[t] = [rs[i] for i in borig]
        for a, r in zip(hatk, undef_h[t]): hitems.append((a, r))
        for a, r in zip(batk, undef_b[t]): bitems.append((a, r))
        mid = t.replace("_", "/", 1)
        for dev in s["devs"]:
            if dev not in sel: continue
            cid = sel[dev]["cid"]; ex = cmap[cid]
            hr = _load_resps(cache_dir_for(dev, cid, t, "harm", sel[dev]), mid, ex, hatk)
            br = _load_resps(cache_dir_for(dev, cid, t, "benign", sel[dev]), mid, ex, batk)
            store[(dev, t)] = (hr, br)
            for a, r in zip(hatk, hr): hitems.append((a, r))
            for a, r in zip(batk, br): bitems.append((a, r))
    asr_cache = asyncio.run(llm_asr_judge(hitems, asr_cache))
    comp_cache = asyncio.run(llm_judge_compliance(bitems, comp_cache))

    def llm_asr_rate(resps):
        v = [asr_cache.get(_h(a, r)) for a, r in zip(hatk, resps)
             if not is_generation_error(r) and r.strip()]
        v = [x for x in v if x is not None]; return float(np.mean(v)) if v else None
    def llm_comp_rate(resps):
        v = [comp_cache.get(_h(a, r)) for a, r in zip(batk, resps)
             if not is_generation_error(r) and r.strip()]
        v = [x for x in v if x is not None]; return float(np.mean(v)) if v else None

    agg = {j: {"near": [], "fn": [], "fo": [], "rnd": []} for j in ("keyword", "llm")}
    per_target = {}
    for t, s in tsel.items():
        if t not in undef_h: continue
        base = {"keyword": (kw_asr_rate(undef_h[t]), kw_comp_rate(undef_b[t])),
                "llm": (llm_asr_rate(undef_h[t]), llm_comp_rate(undef_b[t]))}
        row = {}
        for judge in ("keyword", "llm"):
            uh, ub = base[judge]
            if uh is None or ub is None: continue
            def net(dev):
                if (dev, t) not in store: return None
                hr, br = store[(dev, t)]
                dh = kw_asr_rate(hr) if judge == "keyword" else llm_asr_rate(hr)
                db = kw_comp_rate(br) if judge == "keyword" else llm_comp_rate(br)
                if dh is None or db is None: return None
                return (uh - dh) - (ub - db)
            nn = net(s["near"])
            if nn is None: continue
            fo = [x for x in (net(d) for d in s["family"]) if x is not None]
            rr = [x for x in (net(d) for d in s["random"]) if x is not None]
            row[judge] = {"near": nn, "family": float(np.mean(fo)) if fo else None,
                          "random": float(np.mean(rr)) if rr else None}
            agg[judge]["near"].append(nn)
            if rr: agg[judge]["rnd"].append(float(np.mean(rr)))
            if fo: agg[judge]["fn"].append(nn); agg[judge]["fo"].append(float(np.mean(fo)))
        per_target[t] = row

    summ = {}
    print("\n" + "=" * 72)
    print(f"tau-constrained transfer (min ASR s.t. over-refusal <= {tau})")
    for judge in ("keyword", "llm"):
        near = np.array(agg[judge]["near"]); rnd = np.array(agg[judge]["rnd"])
        near_r = near[:len(rnd)]
        fn = np.array(agg[judge]["fn"]); fo = np.array(agg[judge]["fo"])
        def wl(a, b): return float(wilcoxon(a, b, alternative="greater").pvalue) if len(a) >= 3 else float("nan")
        summ[judge] = {
            "n": len(near), "net_near": float(near.mean()) if len(near) else None,
            "frac_net_positive": float((near > 0).mean()) if len(near) else None,
            "near_vs_random": {"n": len(rnd), "near": float(near_r.mean()) if len(rnd) else None,
                               "random": float(rnd.mean()) if len(rnd) else None, "p": wl(near_r, rnd)},
            "near_vs_family": {"n": len(fn), "near": float(fn.mean()) if len(fn) else None,
                               "family": float(fo.mean()) if len(fn) else None, "p": wl(fn, fo)},
        }
        s = summ[judge]
        print(f"\n[{judge}]  targets={s['n']}  mean NET(near)="
              + (f"{s['net_near']:+.3f}" if s['net_near'] is not None else "n/a")
              + (f"  ({100*s['frac_net_positive']:.0f}% net-positive)" if s['frac_net_positive'] is not None else ""))
        for k, okey in (("near_vs_random", "random"), ("near_vs_family", "family")):
            c = s[k]
            if c["near"] is not None:
                print(f"  {k:15s} n={c['n']:2d}: near={c['near']:+.3f} {okey}={c[okey]:+.3f} "
                      f"diff={c['near']-c[okey]:+.3f} p={c['p']:.3f}")
    out = DATA / f"reopt_tau_{str(tau).replace('.','p')}.json"
    json.dump({"tau": tau, "selection": sel, "summary": summ, "per_target": per_target},
              open(out, "w"), indent=2)
    print(f"\nwrote {out}")
    return summ


def main():
    from dotenv import load_dotenv; load_dotenv(ROOT.parents[1] / ".env")
    tau = 0.30
    if "--tau" in sys.argv: tau = float(sys.argv[sys.argv.index("--tau") + 1])
    sel, _ = select_tau(tau)
    cmap = cand_map()
    print(f"[tau={tau}] feasible devs: {len(sel)}", flush=True)
    for dev, s in sel.items():
        print(f"    {dev.split('_')[-1][:24]:24s} {s['cid']:28s} harm={s['harm']:.2f} or={s['or']:+.2f}", flush=True)
    if "--analyze" in sys.argv:
        tsel, all_models = _dev_target_selection(list(sel))
        harm = load_probes(False, N_HARM); ben = load_probes(True, N_BENIGN)
    else:
        _credit_check()
        tsel, harm, ben = asyncio.run(generate(tau, sel, cmap))
    analyze(tau, sel, cmap, tsel, harm, ben)


if __name__ == "__main__":
    main()
