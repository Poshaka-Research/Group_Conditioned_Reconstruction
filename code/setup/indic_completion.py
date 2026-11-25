"""Frozen, family-disjoint IndicRecipeNutri ingredient-completion experiment."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from linear_bases import ease_B, ease_region_shrunk_B

def ease_B_weighted(X, w, lam):
    gram=(X*w[:,None]).T@X
    gram=(gram+gram.T)/2
    gram.diagonal().add_(float(lam))
    inv=torch.linalg.inv(gram)
    B=-inv/inv.diagonal()[None,:]
    B.fill_diagonal_(0)
    return B

GROUPS = ['Kerala','Tamil','Bengali','Andhra','Gujarati','Maharashtrian',
          'Punjabi','Goan','Karnataka','Rajasthani']
LAMS = [1,5,15,50,150,500]
MUS = [0,1,10,100,1000,10000,1000000]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def bucket(key, seed):
    v = int.from_bytes(hashlib.sha256(f'{seed}|{key}'.encode()).digest()[:8], 'big') / 2**64
    return 0 if v < .6 else 1 if v < .8 else 2

def families(rows, ingredients):
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i,r in enumerate(rows):
        keys = [('signature', tuple(ingredients[i]))]
        if r['dup_family_id'] is not None: keys.append(('family', str(r['dup_family_id'])))
        for k in keys:
            if k in seen: parent[root(i)] = root(seen[k])
            else: seen[k] = i
    ids = defaultdict(list)
    for i,r in enumerate(rows): ids[root(i)].append(str(r['recipe_id']))
    stable = {k:min(v) for k,v in ids.items()}
    return np.array([stable[root(i)] for i in range(len(rows))])

def load_data(base):
    corpus = base/'data/corpus/recipes_structured.parquet'
    kg = base/'data/kg/kg_edges.parquet'
    cols = ['recipe_id','Cuisine_orig','SourceSite','is_recipe','is_reference_derived',
            'region_inferred','ingredient_src','dup_family_id']
    table = pq.read_table(corpus, columns=cols)
    allrows = table.to_pylist()
    if len({str(r['recipe_id']) for r in allrows}) != len(allrows):
        raise ValueError('recipe_id is not unique')
    audit = {'rows':len(allrows), 'columns':len(pq.read_schema(corpus)),
             'grain':'one recipe record', 'input_sha256':{str(p):sha(p) for p in (corpus,kg)},
             'profile':{c:{'nulls':sum(r[c] is None for r in allrows),
                            'distinct':len({str(r[c]) for r in allrows})} for c in cols},
             'flow':{'all':len(allrows)}}
    rows = allrows
    filters = [('original_cuisine',lambda r:r['Cuisine_orig'] in GROUPS),
               ('recipe',lambda r:r['is_recipe'] is True),
               ('not_reference',lambda r:r['is_reference_derived'] is not True),
               ('not_inferred_region',lambda r:r['region_inferred'] is not True),
               ('not_title_ingredients',lambda r:r['ingredient_src'] != 'title_evidence')]
    for name,keep in filters:
        rows = [r for r in rows if keep(r)]
        audit['flow'][name] = len(rows)
    wanted = {'recipe::'+str(r['recipe_id']) for r in rows}
    ing = defaultdict(set)
    edges = pq.read_table(kg, columns=['head','tail'], filters=[('rel','=','has_ingredient')])
    for h,t in zip(edges['head'].to_pylist(),edges['tail'].to_pylist()):
        if h in wanted: ing[h].add(t)
    rows = [r for r in rows if len(ing['recipe::'+str(r['recipe_id'])])>=4]
    items = [sorted(ing['recipe::'+str(r['recipe_id'])]) for r in rows]
    fam = families(rows,items)
    audit['flow']['four_ingredients'] = len(rows)
    audit['families'] = len(set(fam))
    audit['group_counts'] = dict(Counter(r['Cuisine_orig'] for r in rows))
    audit['group_source_counts'] = {g:dict(Counter(r['SourceSite'] for r in rows if r['Cuisine_orig']==g)) for g in GROUPS}
    lens = np.array(list(map(len,items)))
    audit['ingredients_per_recipe'] = {'mean':float(lens.mean()),'quantiles':np.quantile(lens,[0,.25,.5,.75,.95,1]).tolist()}
    return rows, items, fam, audit

def queries(X, seed):
    rng=np.random.default_rng(seed)
    q=np.zeros_like(X)
    for i,row in enumerate(X):
        ids=np.flatnonzero(row)
        keep=rng.permutation(ids)[:len(ids)//2]
        q[i,keep]=1
    return q, X-q

def metrics(scores, query, target):
    scores=np.array(scores,copy=True)
    scores[query>0]=-np.inf
    # Stable ties by canonical ingredient order, identical for every model.
    rank=np.argsort(-scores,axis=1,kind='stable')[:,:20]
    hits=np.take_along_axis(target,rank,axis=1)
    relevant=target.sum(1)
    if np.any(relevant<=0): raise ValueError('empty target')
    out={}
    for k in (5,10,20):
        kk=min(k,scores.shape[1]); w=1/np.log2(np.arange(2,kk+2))
        ideal=np.cumsum(w)[np.minimum(relevant.astype(int),kk)-1]
        out[f'ndcg@{k}']=(hits[:,:kk]*w).sum(1)/ideal
        out[f'recall@{k}']=hits[:,:kk].sum(1)/relevant
    return out

def macro(v,g):
    return float(np.mean([v[g==r].mean() for r in np.unique(g)]))

def run(rows, items, fam, seed):
    started=time.time()
    split=np.array([bucket(f,seed) for f in fam])
    supports=Counter(i for j,it in enumerate(items) if split[j]==0 for i in it)
    vocab=sorted(i for i,n in supports.items() if n>=5)
    vi={v:i for i,v in enumerate(vocab)}
    X=np.zeros((len(rows),len(vocab)),dtype=np.float64)
    for j,it in enumerate(items):
        X[j,[vi[i] for i in it if i in vi]]=1
    eligible=X.sum(1)>=2
    labels=np.array([GROUPS.index(r['Cuisine_orig']) for r in rows])
    masks=[(split==s)&eligible for s in range(3)]
    groups=[labels[m] for m in masks]
    if any(any(np.sum(g==r)<30 for r in range(len(GROUPS))) for g in groups):
        raise ValueError('A prespecified group has <30 eligible rows in a split')
    fs=[set(fam[m]) for m in masks]
    overlaps=[len(fs[i]&fs[j]) for i,j in ((0,1),(0,2),(1,2))]
    assert overlaps==[0,0,0]
    train=torch.from_numpy(X[masks[0]])
    valq,valt=queries(X[masks[1]],seed+1000)
    testq,testt=queries(X[masks[2]],seed+2000)
    gt,gv,ge=groups
    def val(B,ids=None):
        ids=np.arange(len(valq)) if ids is None else ids
        return metrics(valq[ids]@B.numpy(),valq[ids],valt[ids])['ndcg@20']
    predictions={}
    choices={}
    curves={'pooled':{},'balanced':{},'groups':{}}
    best=-np.inf
    for lam in LAMS:
        B=ease_B(train,lam); v=macro(val(B),gv)
        curves['pooled'][str(lam)]=v
        if v>best: best=v; pool=B; poollam=lam
    predictions['pooled']=testq@pool.numpy(); choices['pooled_lambda']=poollam
    counts=np.bincount(gt,minlength=len(GROUPS))
    w=torch.from_numpy(1/counts[gt]).double(); w*=len(w)/w.sum()
    best=-np.inf
    for lam in LAMS:
        B=ease_B_weighted(train,w,lam); v=macro(val(B),gv)
        curves['balanced'][str(lam)]=v
        if v>best: best=v; balanced=B; choices['balanced_lambda']=lam
    predictions['balanced']=testq@balanced.numpy()
    predictions['global_popularity']=np.broadcast_to(train.sum(0).numpy(),testq.shape).copy()
    for key in ('group_popularity','local','shrunk','shuffled_local'):
        predictions[key]=np.zeros_like(testq)
    rng=np.random.default_rng(seed+3000)
    shuffled=[rng.permutation(g) for g in groups]
    choices['groups']={}
    for r,name in enumerate(GROUPS):
        curves['groups'][name]={'local':{},'shrinkage':{},'shuffled':{}}
        curve=curves['groups'][name]
        tr=train[gt==r]; iv=np.flatnonzero(gv==r); ie=np.flatnonzero(ge==r)
        predictions['group_popularity'][ie]=tr.sum(0).numpy()
        best=-np.inf
        for lam in LAMS:
            B=ease_B(tr,lam); score=val(B,iv).mean()
            curve['local'][str(lam)]=float(score)
            if score>best: best=score; local=B; ll=lam
        predictions['local'][ie]=testq[ie]@local.numpy()
        best=val(pool,iv).mean(); selected=pool; mu_choice=None
        curve['shrinkage']['pooled']=float(best)
        for mu in MUS:
            B=ease_region_shrunk_B(tr,pool,poollam,mu); score=val(B,iv).mean()
            curve['shrinkage'][str(mu)]=float(score)
            if score>best: best=score; selected=B; mu_choice=mu
        predictions['shrunk'][ie]=testq[ie]@selected.numpy()
        st,sv,se=shuffled; siv=np.flatnonzero(sv==r); sie=np.flatnonzero(se==r)
        best=-np.inf
        for lam in LAMS:
            B=ease_B(train[st==r],lam); score=val(B,siv).mean()
            curve['shuffled'][str(lam)]=float(score)
            if score>best: best=score; sb=B; sl=lam
        predictions['shuffled_local'][sie]=testq[sie]@sb.numpy()
        choices['groups'][name]={'local_lambda':ll,'shrinkage':mu_choice,'shuffled_lambda':sl}
    per={model:metrics(s,testq,testt) for model,s in predictions.items()}
    summary={model:{metric:{'macro':macro(v,ge),'micro':float(v.mean()),
                          'groups':{name:float(v[ge==r].mean()) for r,name in enumerate(GROUPS)}}
                    for metric,v in met.items()} for model,met in per.items()}
    cov={str(s):float(X[split==s].sum()/sum(len(items[j]) for j in np.flatnonzero(split==s))) for s in (1,2)}
    rec={'seed':seed,'seconds':time.time()-started,'vocabulary':len(vocab),
         'split_counts':[int(m.sum()) for m in masks], 'family_overlap':overlaps,
         'excluded_under_two':int((~eligible).sum()),'coverage':cov,
         'selections':choices,'models':summary,
         'validation_curves':curves,
         'split_hash':hashlib.sha256(split.astype('int8').tobytes()).hexdigest()}
    arrays={f'{model}|{metric}':v for model,m in per.items() for metric,v in m.items()}
    arrays.update(family=fam[masks[2]],group=ge)
    if seed==42:
        rng=np.random.default_rng(9042)
        unique,inv=np.unique(arrays['family'],return_inverse=True)
        counts=np.zeros((len(unique),len(GROUPS)))
        np.add.at(counts,(inv,ge),1)
        rec['conditional_family_bootstrap']={}
        for comparator in ('pooled','group_popularity','balanced'):
            d=per['local']['ndcg@20']-per[comparator]['ndcg@20']
            sums=np.zeros_like(counts); np.add.at(sums,(inv,ge),d)
            draws=[]
            for _ in range(2000):
                ids=rng.integers(0,len(unique),len(unique)); den=counts[ids].sum(0)
                if np.any(den==0): continue
                draws.append(float(np.mean(sums[ids].sum(0)/den)))
            rec['conditional_family_bootstrap'][f'local_minus_{comparator}']={
                'delta':macro(d,ge),'ci95':np.quantile(draws,[.025,.975]).tolist(),
                'draws':len(draws),'scope':'conditional on seed42 split and fitted models'}
    return rec,arrays

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,default=Path('datasets/IndicRecipeNutri-dataset'))
    ap.add_argument('--out',type=Path,default=ROOT/'logs/conference/indic_completion')
    ap.add_argument('--seeds',type=int,nargs='+',default=list(range(42,47)))
    ap.add_argument('--profile-only',action='store_true')
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
    rows,items,fam,audit=load_data(args.dataset)
    audit['code_sha256']=sha(__file__)
    audit['protocol_sha256']=sha(ROOT/'docs/INDIC_EXPERIMENT_PROTOCOL_2026-09-08.md')
    (args.out/'profile.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('PROFILE',audit['flow'],'families',audit['families'],flush=True)
    if args.profile_only: return
    runs=[]
    for seed in args.seeds:
        rec,arrays=run(rows,items,fam,seed); runs.append(rec)
        (args.out/f'seed{seed}.json').write_text(json.dumps(rec,indent=2),encoding='utf-8')
        np.savez_compressed(args.out/f'seed{seed}.npz',**arrays)
        print(seed,rec['seconds'],{m:round(v['ndcg@20']['macro'],5) for m,v in rec['models'].items()},flush=True)
    result={'protocol':'indic-completion-v1','audit':audit,'runs':runs}
    (args.out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__': main()
