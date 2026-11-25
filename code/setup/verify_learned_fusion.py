"""Verify fold isolation, selections, score replay and uncertainty independently."""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import torch
import learned_fusion_experiment as run
from learned_recipe_fusion import gate_scores,rerank_scores

ROOT=run.ROOT; OUT=run.OUT


def main():
    read=lambda p:json.loads(p.read_text()); checks=[]
    def check(name,condition):
        if not condition: raise AssertionError(name)
        checks.append(name)
    receipt=read(OUT/'receipt.json'); selections=read(OUT/'selections.json'); result=read(OUT/'results.json')
    check('complete',receipt['status']=='complete')
    for p,h in receipt['source_hashes'].items(): check('source '+p,run.screen.base.sha(ROOT/p)==h)
    for p,h in receipt['checkpoint_hashes'].items(): check('checkpoint '+p,run.screen.base.sha(OUT/p)==h)
    check('selections hash',run.screen.base.sha(OUT/'selections.json')==receipt['selection_sha'])
    audit=read(OUT/'data_audit.json')
    for p,h in audit['input_sha256'].items(): check('data '+p,run.screen.base.sha(p)==h)
    with np.load(OUT/'split_manifest.npz',allow_pickle=False) as z: manifest=dict(z)
    family=manifest['family']; train=manifest['train']; val=manifest['validation']; test=manifest['test']
    for a,b in ((train,val),(train,test),(val,test)):
        check('outer family isolation',not set(family[a])&set(family[b]))
    check('oof exactly once',np.array_equal(np.sort(manifest['oof_ids']),train))
    held=[]
    for f in range(3):
        fit=manifest[f'fold{f}_fit']; valid=manifest[f'fold{f}_validation']; hold=manifest[f'fold{f}_heldout']
        for a,b in ((fit,valid),(fit,hold),(valid,hold)):
            check(f'fold {f} family isolation',not set(family[a])&set(family[b]))
        check(f'fold {f} train partition',np.array_equal(np.sort(np.r_[fit,valid,hold]),train))
        expected=np.array([int(run.hash_fraction(family[i],12093000)*3) for i in hold])
        check(f'fold {f} fixed hash',np.all(expected==f)); held.extend(hold)
    check('heldout partition',np.array_equal(np.sort(held),train))
    fits=list(OUT.glob('*_bias_*.json'))+list(OUT.glob('*_conditioned_*.json'))
    check('sixteen base fits',len(fits)==16)
    epochs=[]
    for path in fits:
        r=read(path); curve=r['validation_curve']; epochs.append(r['best_epoch'])
        check(path.stem+' epoch',r['best_epoch']==int(np.argmax(curve)+1))
        check(path.stem+' checkpoint hash',run.screen.base.sha(path.with_suffix('.npz'))==r['checkpoint_sha'])
        check(path.stem+' budget',50<=len(curve)<=300)
    for name,c in selections['models'].items():
        check(name+' max validation',c['selected']==max(c['curves'],key=lambda x:x['score']))
    winner=max(selections['models'],key=lambda n:selections['models'][n]['selected']['score'])
    check('validation winner',winner==selections['winner']==result['winner'])
    torch.set_num_threads(4)
    x,g,fam,parts,vocab,replayed_audit=run.prepare()
    check('data preparation family replay',np.array_equal(fam,family))
    for name,ids in zip(('train','validation','test'),parts): check(name+' replay',np.array_equal(ids,manifest[name]))
    with np.load(OUT/'full_ease.npz',allow_pickle=False) as z: matrices=list(z['groups'])
    models={}
    for arm in ('bias','conditioned'):
        models[arm]=[]
        for init in (901,902):
            model=run.MaskedSetRanker(len(vocab),10,arm).to(run.DEVICE)
            with np.load(OUT/f'full_{arm}_{init}.npz',allow_pickle=False) as z: model.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files})
            models[arm].append(model)
    q,target=run.screen.base.queries(x[test],run.SEED+2000)
    pack=run.predict_pack((matrices,models),x,g,train,q,g[test])
    weights=np.array(selections['models']['constant']['selected']['weights'])
    scores={'constant':pack['rr']@weights}
    for name in selections['models']:
        if name=='constant': continue
        model=joblib.load(OUT/f'{name}.joblib')
        scores[name]=rerank_scores(model,pack,selections['models'][name]['selected']['eta']) if name=='reranker' else gate_scores(model,pack)[0]
    with np.load(OUT/'test_arrays.npz',allow_pickle=False) as z: arrays=dict(z)
    group=g[test]; macro=lambda v:float(np.mean([v[group==i].mean() for i in range(10)]))
    check('test family alignment',np.array_equal(fam[test],arrays['family']))
    check('test group alignment',np.array_equal(group,arrays['group']))
    for name,s in scores.items():
        ranked=np.argsort(-np.where(q==0,s,-np.inf),axis=1,kind='stable')
        hits=np.take_along_axis(target,ranked[:,:20],axis=1); total=target.sum(1)
        for k in (5,10,20):
            discount=1/np.log2(np.arange(2,k+2)); ideal=np.array([discount[:min(k,int(n))].sum() for n in total])
            values={'recall@'+str(k):hits[:,:k].sum(1)/total,'ndcg@'+str(k):(hits[:,:k]*discount).sum(1)/ideal}
            for metric,v in values.items():
                report=result['models'][name][metric]
                check(name+'/'+metric+'/score replay',np.allclose(v,arrays[name+'|'+metric],rtol=0,atol=1e-7))
                check(name+'/'+metric+'/macro',abs(macro(v)-report['macro'])<1e-7)
                check(name+'/'+metric+'/micro',abs(v.mean()-report['micro'])<1e-7)
                for i,label in enumerate(run.screen.base.GROUPS): check(name+'/'+metric+'/'+label,abs(v[group==i].mean()-report['groups'][label])<1e-7)
    ids=pack['candidate_ids']; h=np.take_along_axis(target,ids,axis=1).sum(1); total=target.sum(1)
    disc=1/np.log2(np.arange(2,22)); ceiling=np.array([disc[:min(20,int(a))].sum()/disc[:min(20,int(b))].sum() for a,b in zip(h,total)])
    check('candidate recall replay',np.allclose(h/total,arrays['candidate_recall100']))
    check('oracle ceiling replay',np.allclose(ceiling,arrays['candidate_ndcg20_ceiling']))
    check('reranker below ceiling',np.all(arrays['reranker|ndcg@20']<=ceiling+1e-7))
    advance={}
    for name,c in result['contrasts'].items():
        delta=arrays[name+'|ndcg@20']-arrays['constant|ndcg@20']; unique,inv=np.unique(arrays['family'],return_inverse=True)
        num=np.zeros((len(unique),10)); den=np.zeros_like(num)
        np.add.at(num,(inv,group),delta); np.add.at(den,(inv,group),1)
        rng=np.random.default_rng(12093029); draws=[]
        for _ in range(2000):
            ix=rng.integers(0,len(unique),len(unique)); count=den[ix].sum(0)
            if (count>0).all(): draws.append((num[ix].sum(0)/count).mean())
        ci=np.quantile(draws,[.005,.995]); worst=min(delta[group==i].mean() for i in range(10))
        check(name+' bootstrap',np.allclose(ci,c['ci99'],atol=1e-12,rtol=0))
        check(name+' contrast',abs(macro(delta)-c['delta'])<1e-12)
        for i,label in enumerate(run.screen.base.GROUPS): check(name+' group contrast '+label,abs(delta[group==i].mean()-c['group_delta'][label])<1e-12)
        advance[name]=dict(delta=macro(delta),ci99=ci.tolist(),worst_group_delta=float(worst),passes=bool(macro(delta)>=.003 and worst>=-.005 and ci[0]>0))
    verification=dict(status='passed',checks=len(checks),winner=winner,base_epoch_range=[min(epochs),max(epochs)],advancement=advance)
    save=run.save; save(OUT/'verification.json',verification)
    print(json.dumps(verification,indent=2))


if __name__=='__main__': main()
