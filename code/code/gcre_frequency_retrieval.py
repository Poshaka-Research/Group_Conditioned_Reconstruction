"""Frequency-aware candidate generation from fit-only cuisine frequencies."""
from __future__ import annotations
import numpy as np
from learned_recipe_fusion import inputs, rerank_scores

GAMMAS=(0., .25, .5, .75, 1.)


def make_pack(scores: list, query: np.ndarray, group: np.ndarray, train: np.ndarray,
              train_group: np.ndarray, gamma: float) -> dict:
    """Build full-catalogue ranks, select 100 candidates, gather their 31 features."""
    if gamma not in GAMMAS: raise ValueError('gamma outside fixed grid')
    p=inputs(scores,query,group,train,train_group)
    p['candidate_features'][:,:,21:31]=0
    # The exact old generator and feature path is the gamma=0 reference.
    if gamma == 0:
        p['gamma']=gamma
        return p
    eligible=query==0
    group_freq=np.stack([np.log1p(train[train_group==g].sum(0))/np.log1p(max(1,(train_group==g).sum())) for g in range(10)])
    group_scores=group_freq[group]
    order=np.argsort(-np.where(eligible,group_scores,-np.inf),axis=1,kind='stable')
    rank=np.empty_like(order)
    np.put_along_axis(rank,order,np.broadcast_to(np.arange(1,query.shape[1]+1),query.shape),axis=1)
    freq_rr=np.where(eligible,1/(60+rank),0).astype(np.float32)
    base=p['rr']@np.array([.5,.25,.25],dtype=np.float32)
    generator=(1-gamma)*base+gamma*freq_rr
    ids=np.argsort(-np.where(eligible,generator,-np.inf),axis=1,kind='stable')[:,:100]
    n=len(query); rows=np.arange(n)[:,None]; zs=[]
    for score in scores:
        count=eligible.sum(1,keepdims=True)
        mean=np.where(eligible,score,0).sum(1,keepdims=True)/count
        std=np.sqrt(np.where(eligible,(score-mean)**2,0).sum(1,keepdims=True)/count)
        zs.append(np.where(eligible,(score-mean)/np.maximum(std,1e-8),0))
    zs=np.stack(zs,axis=2).astype(np.float32)
    pop=np.log1p(train.sum(0))/np.log1p(len(train))
    qf=p['qf']
    cf=np.concatenate([p['rr'][rows,ids,:]*60,zs[rows,ids,:],
        np.broadcast_to(qf[:,None,:],(n,100,qf.shape[1])),
        np.broadcast_to(pop,(n,len(pop)))[rows,ids,None],group_freq[group[:,None],ids,None],
        np.zeros((n,100,10))],axis=2).astype(np.float32)
    p.update(candidate_ids=ids,candidate_features=cf,generator=generator,gamma=gamma)
    return p


def score_candidates(model, pack: dict, eta: float) -> np.ndarray:
    """Preserve generator ranking outside top 100 and blend ranks inside it."""
    if pack['gamma']==0:
        return rerank_scores(model,pack,eta)
    if not 0<=eta<=1: raise ValueError('Invalid blend')
    ids=pack['candidate_ids']; n=len(ids)
    prob=model.predict_proba(pack['candidate_features'].reshape(n*100,-1))[:,1].reshape(n,100)
    order=np.argsort(-prob,axis=1,kind='stable');rank=np.empty_like(order)
    np.put_along_axis(rank,order,np.broadcast_to(np.arange(1,101),rank.shape),axis=1)
    inside=(1-eta)/(60+np.arange(1,101)[None,:])+eta/(60+rank)
    out=pack['generator'].astype(np.float64)-1
    np.put_along_axis(out,ids,inside,axis=1)
    return out
