"""Defense-transfer sensitivity to the space used for nearest-dev lookup (both judges).
Offline: reads data/llm_judge_transfer.json (correctly-paired responses). Camera-ready appendix table.
Run: python scripts/transfer_dim_sweep.py
"""
import json, numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import wilcoxon
from graspologic.embed import ClassicalMDS
D='data/'
res=json.load(open(D+'llm_judge_transfer.json'))
names=json.load(open(D+'dkps/model_names.json'))
emb=np.load(D+'dkps/embedding_overall.npy'); Dfull=np.load(D+'dkps/distance_overall.npy')
tr={j:{} for j in ('kw','llm')}
for j in tr:
    for k,v in res[f'{j}_transfer'].items():
        d,t=k.split('|'); tr[j].setdefault(t,{})[d]=v
und={j:res[f'{j}_undefended'] for j in tr}
def run(Dsel, j, filt):
    rn_f=[];rf_f=[];rn_r=[];rr_r=[]
    for t,avail in tr[j].items():
        if t not in und[j]: continue
        fj = j if filt=='per-judge' else 'kw'
        av={d:a for d,a in avail.items() if not (tr[fj][t][d]==0.0 and und[fj][t]>0.3)}
        if len(av)<3: continue
        ti=names.index(t); near=min(av,key=lambda d:Dsel[ti,names.index(d)])
        nr=und[j][t]-av[near]; rn_r.append(nr); rr_r.append(und[j][t]-np.mean(list(av.values())))
        fam=[d for d in av if d.split('_')[0]==t.split('_')[0]]
        if fam: rn_f.append(nr); rf_f.append(und[j][t]-np.mean([av[d] for d in fam]))
    a=lambda x:np.array(x)
    pf=wilcoxon(a(rn_f),a(rf_f),alternative='greater').pvalue; pr=wilcoxon(a(rn_r),a(rr_r),alternative='greater').pvalue
    return len(rn_f),np.mean(a(rn_f)-a(rf_f)),pf,len(rn_r),np.mean(a(rn_r)-a(rr_r)),pr
Ds={'2(emb[:, :2])':squareform(pdist(emb[:,:2]))}
for d in (1,2,3,4,8,16):
    Ds[str(d)]=squareform(pdist(ClassicalMDS(n_components=d,dissimilarity='precomputed').fit_transform(Dfull)))
Ds['full D']=Dfull
for filt in ('per-judge','shared(kw)'):
    print(f'\n== content-filter rule: {filt} ==')
    print(f"{'d':>14} | judge | n_fam  near-fam     p     | n_all near-rand    p")
    for dn,Dsel in Ds.items():
        for j in ('kw','llm'):
            nf,df,pf,nr,dr,pr=run(Dsel,j,filt)
            print(f"{dn:>14} | {j:>5} | {nf:3d}   {df:+.3f}   {pf:.4f}  | {nr:3d}  {dr:+.3f}   {pr:.4f}")
