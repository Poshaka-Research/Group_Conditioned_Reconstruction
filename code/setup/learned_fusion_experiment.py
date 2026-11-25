"""Fresh-partition out-of-fold fusion/reranking with one frozen test evaluation."""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import joblib
import numpy as np
import torch
import masked_ranking_screen as screen
from masked_set_ranker import MaskedSetRanker,masked_loss
from learned_recipe_fusion import WEIGHTS,inputs,fit_gate,gate_scores,fit_reranker,rerank_scores

ROOT=screen.ROOT; OUT=ROOT/'logs/learned_fusion_20260912'; SEED=20260912
DEVICE=screen.DEVICE


def save(path,value): path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def hash_fraction(key,salt):
    return int.from_bytes(hashlib.sha256(f'{salt}|{key}'.encode()).digest()[:8],'big')/2**64


def prepare():
    rows,items,fam,audit=screen.base.load_data(Path('datasets/IndicRecipeNutri-dataset'))
    split=np.array([screen.base.bucket(f,SEED) for f in fam])
    counts=Counter(i for j,row in enumerate(items) if split[j]==0 for i in row)
    vocab=sorted(i for i,n in counts.items() if n>=5); index={v:i for i,v in enumerate(vocab)}
    x=np.zeros((len(rows),len(vocab)),np.float32)
    for j,row in enumerate(items): x[j,[index[i] for i in row if i in index]]=1
    keep=x.sum(1)>=2; x=x[keep]; fam=fam[keep]; split=split[keep]
    group=np.array([screen.base.GROUPS.index(r['Cuisine_orig']) for r in rows])[keep]
    parts=[np.flatnonzero(split==s) for s in range(3)]
    assert all(not set(fam[parts[a]])&set(fam[parts[b]]) for a,b in ((0,1),(0,2),(1,2)))
    return x,group,fam,parts,vocab,audit


def fit_neural(x,g,val,vg,arm,init,salt,stem):
    torch.manual_seed(init); model=MaskedSetRanker(x.shape[1],10,arm).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    tx=torch.as_tensor(x,device=DEVICE); tg=torch.as_tensor(g,device=DEVICE)
    gen=torch.Generator(device=DEVICE).manual_seed(salt*10000+init)
    best=-np.inf; stale=0; curve=[]; state=None; started=time.perf_counter()
    for epoch in range(300):
        model.train(); order=torch.randperm(len(x),device=DEVICE,generator=gen)
        for ids in order.split(256):
            full=tx[ids]; rand=torch.rand(full.shape,device=DEVICE,generator=gen).masked_fill(full==0,2)
            rank=rand.argsort(1).argsort(1); q=full*(rank<(full.sum(1)//2)[:,None])
            loss=masked_loss(model(q,tg[ids]),q,full-q)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        score=screen.base.macro(screen.base.metrics(screen.predict(model,*[val[0],vg]),*val)['ndcg@20'],vg)
        curve.append(score)
        if score>best:
            best=score; stale=0; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale+=1
        if (epoch+1)%50==0: print('EPOCH',stem,epoch+1,round(best,6),flush=True)
        if epoch>=49 and stale>=25: break
    model.load_state_dict(state)
    np.savez_compressed(OUT/f'{stem}.npz',**{k:v.numpy() for k,v in state.items()})
    info=dict(arm=arm,init=init,epochs=len(curve),best_epoch=int(np.argmax(curve)+1),validation_curve=curve,seconds=time.perf_counter()-started,checkpoint_sha=screen.base.sha(OUT/f'{stem}.npz'))
    save(OUT/f'{stem}.json',info)
    print('FIT DONE',stem,info['best_epoch'],flush=True)
    return model


def fit_ease(x,g,val,vg,stem):
    tx=torch.from_numpy(x.astype(np.float64)); q,t=val
    candidates=[]; matrices=[]
    for lam in screen.base.LAMS:
        b=screen.base.ease_B(tx,lam).numpy(); matrices.append(b)
        candidates.append(screen.base.macro(screen.base.metrics(q@b,q,t)['ndcg@20'],vg))
    idx=int(np.argmax(candidates)); lam=screen.base.LAMS[idx]; pool=matrices[idx]
    group_matrices=[]; choices=[]
    for j in range(10):
        vm=vg==j; best=pool; best_score=screen.base.metrics(q[vm]@pool,q[vm],t[vm])['ndcg@20'].mean(); chosen=None; curve=[]
        for mu in screen.base.MUS:
            b=screen.base.ease_region_shrunk_B(tx[g==j],torch.from_numpy(pool),lam,mu).numpy()
            score=float(screen.base.metrics(q[vm]@b,q[vm],t[vm])['ndcg@20'].mean()); curve.append(dict(mu=mu,score=score))
            if score>best_score: best=b; best_score=score; chosen=mu
        group_matrices.append(best); choices.append(dict(mu=chosen,score=best_score,curve=curve))
    save(OUT/f'{stem}_ease.json',dict(pooled_lambda=lam,pooled_curve=candidates,groups=choices))
    np.savez_compressed(OUT/f'{stem}_ease.npz',pool=pool,groups=np.stack(group_matrices))
    return group_matrices


def ease_predict(matrices,q,g):
    result=np.zeros(q.shape,np.float64)
    for j,b in enumerate(matrices): result[g==j]=q[g==j]@b
    return result


def fit_base(x,g,fam,fitids,valids,maskseed,stem):
    assert not set(fam[fitids])&set(fam[valids])
    val=screen.base.queries(x[valids],maskseed)
    matrices=fit_ease(x[fitids],g[fitids],val,g[valids],stem)
    models={arm:[fit_neural(x[fitids],g[fitids],val,g[valids],arm,init,maskseed,f'{stem}_{arm}_{init}') for init in (901,902)] for arm in ('bias','conditioned')}
    return matrices,models


def predict_pack(base,x,g,fitids,q,querygroup):
    matrices,models=base
    scores=[ease_predict(matrices,q,querygroup)]
    scores += [np.mean([screen.predict(m,q,querygroup) for m in models[arm]],axis=0) for arm in ('bias','conditioned')]
    return inputs(scores,q,querygroup,x[fitids],g[fitids])


def bootstrap(delta,group,family):
    names,inv=np.unique(family,return_inverse=True)
    num=np.column_stack([np.bincount(inv,weights=delta*(group==g),minlength=len(names)) for g in range(10)])
    den=np.column_stack([np.bincount(inv,weights=(group==g).astype(float),minlength=len(names)) for g in range(10)])
    rng=np.random.default_rng(12093029); draws=[]
    for _ in range(2000):
        ix=rng.integers(0,len(names),len(names)); d=den[ix].sum(0)
        if (d>0).all(): draws.append((num[ix].sum(0)/d).mean())
    return dict(delta=screen.base.macro(delta,group),ci99=np.quantile(draws,[.005,.995]).tolist(),draws=len(draws),group_delta={name:float(delta[group==j].mean()) for j,name in enumerate(screen.base.GROUPS)})


def main():
    if OUT.exists(): raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True); (OUT/'.gitignore').write_text('*.joblib\n',encoding='utf-8')
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); started=time.perf_counter()
    sources=['setup/learned_fusion_experiment.py','code/learned_recipe_fusion.py','code/masked_set_ranker.py','setup/masked_ranking_screen.py','setup/indic_completion.py','code/linear_bases.py','docs/LEARNED_FUSION_PROTOCOL_2026-09-12.md']
    receipt=dict(status='running',phase='out-of-fold training',source_hashes={p:screen.base.sha(ROOT/p) for p in sources},seed=SEED,gpu=torch.cuda.get_device_name(0),torch=torch.__version__)
    save(OUT/'receipt.json',receipt)
    x,g,fam,parts,vocab,audit=prepare(); train,val,test=parts
    save(OUT/'data_audit.json',audit)
    fold=np.array([int(hash_fraction(f,12093000)*3) for f in fam[train]])
    packs=[]; targets=[]; oofids=[]; manifests=[]
    for j in range(3):
        held=train[fold==j]; remaining=train[fold!=j]
        internal=np.array([hash_fraction(fam[i],12095000+j)<.1 for i in remaining])
        fitids=remaining[~internal]; valids=remaining[internal]
        assert not set(fam[held])&(set(fam[fitids])|set(fam[valids]))
        manifests.append(dict(fold=j,fit=fitids.tolist(),validation=valids.tolist(),heldout=held.tolist()))
        print('FOLD',j,'fit/validation/held',len(fitids),len(valids),len(held),flush=True)
        base=fit_base(x,g,fam,fitids,valids,12094000+j,f'fold{j}')
        q,t=screen.base.queries(x[held],12093000+j)
        pack=predict_pack(base,x,g,fitids,q,g[held]); packs.append(pack); targets.append(t); oofids.append(held)
        del base
    oof={k:np.concatenate([p[k] for p in packs]) for k in packs[0]}; target=np.concatenate(targets); orderedids=np.concatenate(oofids)
    assert np.array_equal(np.sort(orderedids),train)
    np.savez_compressed(OUT/'split_manifest.npz',family=fam,group=g,train=train,validation=val,test=test,oof_ids=orderedids,**{f'fold{j}_{k}':np.array(m[k]) for j,m in enumerate(manifests) for k in ('fit','validation','heldout')})
    save(OUT/'split_counts.json',dict(train=len(train),validation=len(val),test=len(test),vocab=len(vocab),folds=[{k:len(v) for k,v in m.items() if k!='fold'} for m in manifests]))
    receipt['phase']='full base training'; save(OUT/'receipt.json',receipt)
    base=fit_base(x,g,fam,train,val,SEED+1000,'full')
    vq,vt=screen.base.queries(x[val],SEED+1000); vp=predict_pack(base,x,g,train,vq,g[val])
    metric=lambda s,p,t:screen.base.metrics(s,p['query'],t)
    value=lambda s:screen.base.macro(metric(s,vp,vt)['ndcg@20'],g[val])
    # All two-way quarter-grid controls are vertices/edges of this simplex.
    constant_curve=[dict(weights=w.tolist(),score=value(vp['rr']@w)) for w in WEIGHTS]
    constant=max(constant_curve,key=lambda c:c['score']); constant_weights=np.array(constant['weights'])
    selections={'constant':dict(selected=constant,curves=constant_curve)}; fitted={}
    utilities=np.column_stack([metric(oof['rr']@w,oof,target)['ndcg@20'] for w in WEIGHTS])
    np.savez_compressed(OUT/'oof_training.npz',qf=oof['qf'],group=oof['group'],utilities=utilities,ids=orderedids)
    receipt['phase']='learned fusion validation'; save(OUT/'receipt.json',receipt)
    for kind in ('ridge','tree'):
        for cuisine in (False,True):
            name=f'{kind}_'+('cuisine' if cuisine else 'query'); curve=[]; best=None; bestscore=-np.inf
            for strength in ((1,10,100) if kind=='ridge' else (7,15)):
                model=fit_gate(oof,utilities,kind,cuisine,strength)
                score=value(gate_scores(model,vp)[0]); c=dict(strength=strength,score=score); curve.append(c)
                if score>bestscore: best=model; bestscore=score; choice=c
            fitted[name]=best; selections[name]=dict(selected=choice,curves=curve)
            joblib.dump(best,OUT/f'{name}.joblib')
            print('SELECT',name,choice,flush=True)
    curve=[]; bestscore=-np.inf
    for leaves in (15,31):
        for iterations in (100,200):
            model=fit_reranker(oof,target,leaves,iterations)
            for eta in (0,.25,.5,.75,1):
                score=value(rerank_scores(model,vp,eta)); c=dict(leaves=leaves,iterations=iterations,eta=eta,score=score); curve.append(c)
                if score>bestscore: best=model; bestscore=score; choice=c
            print('RERANK FIT',leaves,iterations,flush=True)
    fitted['reranker']=best; selections['reranker']=dict(selected=choice,curves=curve); joblib.dump(best,OUT/'reranker.joblib')
    winner=max(selections,key=lambda name:selections[name]['selected']['score'])
    save(OUT/'selections.json',dict(models=selections,winner=winner))
    receipt.update(phase='all selections frozen; test',selection_sha=screen.base.sha(OUT/'selections.json'),checkpoint_hashes={p.name:screen.base.sha(p) for p in list(OUT.glob('*.npz'))+list(OUT.glob('*.joblib'))})
    save(OUT/'receipt.json',receipt)
    print('FROZEN WINNER',winner,flush=True)
    tq,tt=screen.base.queries(x[test],SEED+2000); tp=predict_pack(base,x,g,train,tq,g[test])
    scores={'constant':tp['rr']@constant_weights}
    choices_test={}
    for name,model in fitted.items():
        if name=='reranker': scores[name]=rerank_scores(model,tp,selections[name]['selected']['eta'])
        else: scores[name],choices_test[name]=gate_scores(model,tp)
    arrays=dict(family=fam[test],group=g[test]); reports={}; contrasts={}
    for name,s in scores.items():
        met=metric(s,tp,tt); reports[name]=screen.summarize(met,g[test])
        for k,v in met.items(): arrays[name+'|'+k]=v
    for name in fitted: contrasts[name]=bootstrap(arrays[name+'|ndcg@20']-arrays['constant|ndcg@20'],g[test],fam[test])
    ids=tp['candidate_ids']; hits=np.take_along_axis(tt,ids,axis=1).sum(1); total=tt.sum(1)
    discount=1/np.log2(np.arange(2,22)); cs=np.r_[0,np.cumsum(discount)]
    coverage=hits/total; ceiling=cs[np.minimum(hits,20).astype(int)]/cs[np.minimum(total,20).astype(int)]
    arrays.update(candidate_recall100=coverage,candidate_ndcg20_ceiling=ceiling,**{name+'_choice':v for name,v in choices_test.items()})
    np.savez_compressed(OUT/'test_arrays.npz',**arrays)
    result=dict(models=reports,contrasts=contrasts,winner=winner,candidate_recall100=screen.base.macro(coverage,g[test]),candidate_ndcg20_ceiling=screen.base.macro(ceiling,g[test]),gate_usage={n:np.bincount(v,minlength=15).tolist() for n,v in choices_test.items()})
    save(OUT/'results.json',result)
    for p,h in receipt['source_hashes'].items(): assert screen.base.sha(ROOT/p)==h
    receipt.update(status='complete',phase='complete',seconds=time.perf_counter()-started)
    save(OUT/'receipt.json',receipt)
    print('RESULT',json.dumps(result),flush=True)


if __name__=='__main__': main()
