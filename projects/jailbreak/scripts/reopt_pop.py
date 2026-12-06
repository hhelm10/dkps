"""
Population-constrained joint defense optimization + transfer.

The OR battery (scratchpad or_battery) showed: (i) a target's over-refusal under
an in-context defense is ~73% a stable target property that DKPS cannot predict;
(ii) a single dev's measured OR is too noisy to transfer (rho~0.07); but (iii)
the POPULATION-AVERAGED OR of a defense predicts its on-target OR (rho=+0.32,
p=1e-7). So the transferable joint objective constrains the population estimate,
not the dev's own measurement:

    c*_pop(dev) = argmin_c harm(dev, c)   s.t.   popOR(c) <= tau_pop

where popOR(c) = mean over-refusal of candidate c across the >=5 dev models that
measured it in the phase-1 sweep. We transfer c*_pop across targets (near /
family / random) and evaluate net = harm reduction - over-refusal, both judges.

Run: python scripts/reopt_pop.py            # select + generate + analyze
     python scripts/reopt_pop.py --analyze
"""
from __future__ import annotations
import asyncio, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reopt_full import recover_harm, load_probes, _dev_target_selection, N_HARM, N_BENIGN
from reopt_tau import cand_map, generate, analyze, _credit_check

DATA = ROOT / "data"
TAU_POP = 0.30


def select_pop():
    cstar = json.load(open(DATA / "reopt_full_cstar.json"))
    # population-averaged OR per candidate (>=5 dev measurements)
    acc = {}
    for dev, info in cstar.items():
        for r in info["rows"]:
            if r.get("or_kw") is not None:
                acc.setdefault(r["cid"], []).append(r["or_kw"])
    popor = {c: float(np.mean(v)) for c, v in acc.items() if len(v) >= 5}
    vals = np.array(list(popor.values()))
    elig = [c for c, v in popor.items() if v <= TAU_POP]
    print(f"[pop] candidates with >=5-dev OR: {len(popor)}  popOR range "
          f"{vals.min():+.2f}..{vals.max():+.2f} (median {np.median(vals):+.2f})", flush=True)
    print(f"[pop] eligible at popOR<={TAU_POP}: {len(elig)}", flush=True)
    sel = {}
    for dev, info in cstar.items():
        harm = recover_harm(dev)
        ok = [(c, harm.get(c)) for c in elig if harm.get(c) == harm.get(c) and harm.get(c) is not None]
        if not ok: continue
        cid, h = min(ok, key=lambda x: x[1])
        sel[dev] = {"cid": cid, "harm": float(h), "or": popor[cid],
                    "cstar_id": info["cstar_id"], "cprime_id": info["cprime_id"]}
        print(f"    {dev.split('_')[-1][:24]:24s} {cid:28s} harm={h:.2f} popOR={popor[cid]:+.2f}", flush=True)
    return sel


def main():
    from dotenv import load_dotenv; load_dotenv(ROOT.parents[1] / ".env")
    sel = select_pop()
    cmap = cand_map()
    label = f"pop{str(TAU_POP).replace('.','p')}"
    if "--analyze" in sys.argv:
        tsel, _ = _dev_target_selection(list(sel))
        harm = load_probes(False, N_HARM); ben = load_probes(True, N_BENIGN)
    else:
        _credit_check()
        tsel, harm, ben = asyncio.run(generate(label, sel, cmap))
    analyze(label, sel, cmap, tsel, harm, ben)


if __name__ == "__main__":
    main()
