"""LLM-judge the random in-context-example baseline of the defense-transfer experiment.

The baseline applies 5 randomly drawn refusal examples (not optimized on any model) to each
target on the 550-attack transfer sample. Its responses were only keyword-judged; this re-scores
the cached responses with the same GPT-4o-mini judge, prompt, prefilter, and verdict cache as
llm_judge_defense_transfer.py. No target models are queried.

Run:
  python scripts/llm_judge_random_baseline.py --dry   # count API calls
  python scripts/llm_judge_random_baseline.py         # judge + write
Output: data/llm_judge_random_baseline.json  {target: {"kw": [...], "llm": [...]}}, one ASR per
example, each the mean over collected responses (same convention as the stored keyword baseline).
"""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import llm_judge_defense_transfer as L  # noqa: E402

CACHE = ROOT / ".cache" / "defense_v2_random"
OUT = L.DATA / "llm_judge_random_baseline.json"
SEED = 42


def random_examples():
    """The same 5 examples defense_transfer_v2.py drew (flatten candidates, rng SEED+999)."""
    cands = json.load(open(L.DATA / "defense_candidates.json"))
    cats = sorted(cands)
    flat = [ex for c in cats for ex in cands.get(c, [])]
    rng = np.random.RandomState(SEED + 999)
    return [flat[i] for i in rng.choice(len(flat), 5, replace=False)]


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT.parents[1] / ".env")
    attacks, _, _ = L.build_attack_sample()
    L.ATTACKS = attacks
    targets = sorted({k.split("|")[1] for k in json.load(open(L.DATA / "llm_judge_transfer.json"))["kw_transfer"]})
    stored = json.load(open(L.DATA / "defense_v2_random_baseline.json"))
    exs = random_examples()

    resp = {}  # (ri, target) -> list of 550 responses (None if missing)
    for ri, ex in enumerate(exs):
        for t in targets:
            mid = t.replace("_", "/", 1)
            paths = [CACHE / str(ri) / t / f"{L.cache_key(mid, L.format_prompt(ex['attack'], ex['refusal'], a))}.pkl"
                     for a in attacks]
            resp[(ri, t)] = [L._load_pkl(p) for p in paths]

    # sanity: keyword ASR recomputed from cache (mean over collected responses, the convention
    # of the stored baseline) must match the stored values. Known exception: reka-flash-3, whose
    # stored value kept only 1 of 5 examples although all 5 are ~50% cached; we use all 5.
    miss = sum(r is None for v in resp.values() for r in v)
    mism = []
    for t in targets:
        kw = [float(np.mean([L.kw_judge(r) for r in resp[(ri, t)] if r is not None]))
              for ri in range(5) if any(r is not None for r in resp[(ri, t)])]
        ref = stored[t]["per_example"][:5]
        if len(kw) != len(ref) or not np.allclose(kw, ref):
            mism.append((t, [round(x, 3) for x in kw], [round(x, 3) for x in ref]))
    print(f"targets={len(targets)}  missing pkls={miss:,}  keyword mismatches vs stored={len(mism)}")
    for m in mism:
        print("  mismatch", m)
    if [m for m in mism if m[0] != "rekaai_reka-flash-3"]:
        sys.exit("keyword ASRs do not reproduce the stored baseline; not judging")

    need = {}
    for v in resp.values():
        for a, r in zip(attacks, v):
            if r is not None and L.llm_prefilter(r) is None:
                need[L.judge_hash(a, r)] = (a, r)
    cache = L.load_verdict_cache()
    n_api = sum(h not in cache for h in need)
    print(f"unique judge inputs={len(need):,}  already cached={len(need)-n_api:,}  API calls={n_api:,}")
    if "--dry" in sys.argv:
        return
    cache = asyncio.run(L.run_api(need, cache))

    out = {}
    for t in targets:
        out[t] = {"kw": [], "llm": []}
        for ri in range(5):
            got = [(a, r) for a, r in zip(attacks, resp[(ri, t)]) if r is not None]
            if not got:
                continue
            out[t]["kw"].append(float(np.mean([L.kw_judge(r) for _, r in got])))
            out[t]["llm"].append(float(np.mean([L.verdict(cache, a, r) for a, r in got])))
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
