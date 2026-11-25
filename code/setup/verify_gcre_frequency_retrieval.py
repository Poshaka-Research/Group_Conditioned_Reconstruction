"""Independent frequency-retrieval control replay, without retraining or selection."""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]

def reference_pack(scores, query, group, train, train_group, gamma):
    """Reconstruct rank/features from full expert scores, independently of new core."""
    eligible=query==0; n,m=query.shape; rows=np.arange(n)[:,None]
    reciprocal=[]; standardized=[]; tops=[]; descriptors=[np.log1p(query.sum(1))]
    for score in scores:
        order=np.argsort(-np.where(eligible,score,-np.inf),axis=1,kind='stable')
        rank=np.argsort(order,axis=1,kind='stable')+1
        reciprocal.append(np.where(eligible,1/(60+rank),0))
        count=eligible.sum(1,keepdims=True)
        mean=np.where(eligible,score,0).sum(1,keepdims=True)/count
        std=np.sqrt(np.where(eligible,(score-mean)**2,0).sum(1,keepdims=True)/count)
        z=np.where(eligible,(score-mean)/np.maximum(std,1e-8),0); standardized.append(z)
        top=order[:,:20]; tops.append(top); topz=np.take_along_axis(z,top,axis=1)
        prob=np.exp(topz-topz.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
        descriptors.extend([topz[:,0]-topz[:,1],topz[:,0]-topz[:,-1],-(prob*np.log(np.maximum(prob,1e-30))).sum(1)])
    for left,right in ((0,1),(0,2),(1,2)):
        descriptors.append((tops[left][:,:,None]==tops[right][:,None,:]).any(2).mean(1))
    rr=np.stack(reciprocal,axis=2).astype(np.float32)
    zs=np.stack(standardized,axis=2).astype(np.float32)
    qf=np.stack(descriptors,axis=1).astype(np.float32)
    pop=np.log1p(train.sum(0))/np.log1p(len(train))
    gp=np.stack([np.log1p(train[train_group==j].sum(0))/np.log1p(max(1,int((train_group==j).sum()))) for j in range(10)])
    order=np.argsort(-np.where(eligible,gp[group],-np.inf),axis=1,kind='stable')
    ranks=np.argsort(order,axis=1,kind='stable')+1
    frequency_rr=np.where(eligible,1/(60+ranks),0).astype(np.float32)
    baseline=rr@np.array([.5,.25,.25],dtype=np.float32)
    generator=(1-gamma)*baseline+gamma*frequency_rr
    ids=np.argsort(-np.where(eligible,generator,-np.inf),axis=1,kind='stable')[:,:100]
    features=np.concatenate([rr[rows,ids]*60,zs[rows,ids],np.broadcast_to(qf[:,None,:],(n,100,13)),
            np.broadcast_to(pop,(n,m))[rows,ids,None],gp[group[:,None],ids,None],np.zeros((n,100,10))],axis=2).astype(np.float32)
    # Legacy gamma0 uses float64 weights for the negative background only.
    background=rr@np.array([.5,.25,.25]) if gamma==0 else generator.astype(np.float64)
    return {'candidate_ids':ids,'candidate_features':features,'rr':rr,'qf':qf,'generator':generator,'background':background,'query':query}

def reference_scores(model, pack, eta):
    ids=pack['candidate_ids'];n=len(ids)
    probabilities=model.predict_proba(pack['candidate_features'].reshape(n*100,31))[:,1].reshape(n,100)
    order=np.argsort(-probabilities,axis=1,kind='stable');rank=np.argsort(order,axis=1,kind='stable')+1
    inside=(1-eta)/(60+np.arange(1,101)[None,:])+eta/(60+rank)
    score=pack['background']-1
    np.put_along_axis(score,ids,inside,axis=1)
    return score

def reference_metrics(scores, query, target):
    order=np.argsort(-np.where(query==0,scores,-np.inf),axis=1,kind='stable')[:,:20]
    hits=np.take_along_axis(target,order,axis=1); total=target.sum(1); values={}
    for k in (5,10,20):
        discount=1/np.log2(np.arange(2,k+2)); ideal=np.array([discount[:min(k,int(n))].sum() for n in total])
        values[f'ndcg@{k}']=(hits[:,:k]*discount).sum(1)/ideal
        values[f'recall@{k}']=hits[:,:k].sum(1)/total
    return values

def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study',choices=['original','additional'],required=True)
    args=ap.parse_args()
    import gcre_frequency_retrieval_experiment as experiment
    from gcre_frequency_control import frequency_inputs
    from learned_recipe_fusion import rerank_scores as legacy_rerank
    data=experiment.original if args.study=='original' else experiment.additional
    out=ROOT/'output/gcre_frequency_retrieval_20261030'/args.study;dest=out/'verification.json'
    if dest.exists(): raise SystemExit('Refusing verification overwrite')
    read=lambda p:json.loads(p.read_text(encoding='utf-8'));sha=experiment.sha;checks=[]
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks.append(name)
    receipt=read(out/'receipt.json');check('completed',receipt['status']=='complete' and receipt['study']==args.study)
    for rel,h in receipt['source_hashes'].items():check('source '+rel,sha(ROOT/rel)==h)
    for name,key in [('selection.json','selection_sha256'),('reranker.joblib','model_sha256'),('results.json','results_sha256'),('test_arrays.npz','test_arrays_sha256')]:
        check('artifact '+name,sha(out/name)==receipt[key])
    source=ROOT/('output/gcre_source_20261029' if args.study=='original' else 'output/gcre_additional_source_20261029')
    parents={a:source/a for a in ('blind','conditioned')}
    for arm,parent in parents.items():
        bound=receipt['parents'][arm];pr=read(parent/'receipt.json')
        check(arm+' completed',pr['status']=='complete')
        for name,key in [('receipt.json','receipt'),('source_verification.json','verification'),('learned/receipt.json','learned_receipt')]:check(arm+' '+name,sha(parent/name)==bound[key])
        for rel,h in pr['source_hashes'].items():check(arm+' source '+rel,sha(ROOT/rel)==h)
        for path,h in pr['input_hashes'].items():check(arm+' input '+path,sha(path)==h)
        for rel,h in bound['verified_artifacts'].items():check(arm+' artifact '+rel,sha(parent/rel)==h)
        for name,h in bound['checkpoints'].items():check(arm+' checkpoint '+name,sha(parent/'learned'/name)==h)
    selection=read(out/'selection.json');result=read(out/'results.json');choice=selection['selected']
    expected=[(ga,l,it,e) for ga in (0.,.25,.5,.75,1.) for l in (15,31) for it in (100,200) for e in (0,.25,.5,.75,1)]
    check('exact100settinggrid',[(r['gamma'],r['leaves'],r['iterations'],r['eta']) for r in selection['curve']]==expected)
    check('first maximum',choice==max(selection['curve'],key=lambda r:r['score']))
    check('result selection binding',result['selected']==choice)
    check('model selection binding',selection['model_sha256']==sha(out/'reranker.joblib'))
    old=ROOT/'output/gcre_frequency_20261029'
    if args.study=='original':
        for name,h in receipt['previous_frequency'].items():check('previous frequency '+name,sha(old/name)==h)
        oldver=read(old/'verification.json');oldsel=read(old/'selection.json')
        check('previous frequency verified',oldver['status']=='passed')
        for name,h in oldver['output_hashes'].items():check('previous verified '+name,sha(old/name)==h)
        for current,previous in zip(selection['curve'][:20],oldsel['curve']):
            check('gamma0 validation parity '+str((current['leaves'],current['iterations'],current['eta'])),
                  all(current[k]==previous[k] for k in ('leaves','iterations','eta')) and abs(current['score']-previous['score'])<1e-7)
    torch.set_num_threads(2)
    x,g,family,parts,vocab,audit=data.prepare();train,val,test=parts;src=parents['blind']/'learned'
    check('parent preflight',audit==read(parents['blind']/'preflight.json')==read(parents['conditioned']/'preflight.json'))
    with np.load(src/'split_manifest.npz',allow_pickle=False) as z:manifest=dict(z)
    for key,value in [('family',family),('group',g),('train',train),('validation',val),('test',test)]:check('manifest '+key,np.array_equal(manifest[key],value))
    def inspect_packs(stem,fit,query,qgroup,targets=None,validation=False):
        scores=experiment.base_scores(src,stem,x,g,fit,query,qgroup);refs={}
        for gamma in (0.,.25,.5,.75,1.):
            p=experiment.make_pack(scores,query,qgroup,x[fit],g[fit],gamma)
            ref=reference_pack(scores,query,qgroup,x[fit],g[fit],gamma);refs[gamma]=ref
            tag=stem+'/'+str(gamma)
            check(tag+' candidate rank order',np.array_equal(p['candidate_ids'],ref['candidate_ids']))
            check(tag+' features',np.allclose(p['candidate_features'],ref['candidate_features'],rtol=0,atol=3e-7))
            check(tag+' rr',np.array_equal(p['rr'],ref['rr']))
            check(tag+' zero onehot',np.all(p['candidate_features'][:,:,21:31]==0))
            check(tag+' eligible',np.all(np.take_along_axis(query,p['candidate_ids'],axis=1)==0))
            if gamma>0:check(tag+' generator',np.array_equal(p['generator'],ref['generator']))
            else:
                legacy=frequency_inputs(scores,query,qgroup,x[fit],g[fit])
                check(tag+' exact legacy feature parity',np.array_equal(p['candidate_features'],legacy['candidate_features']))
                check(tag+' exact legacy candidate parity',np.array_equal(p['candidate_ids'],legacy['candidate_ids']))
            if validation:
                hits=np.take_along_axis(targets,ref['candidate_ids'],axis=1).sum(1);total=targets.sum(1);discount=1/np.log2(np.arange(2,22))
                cover=hits/total;ceil=np.array([discount[:min(20,int(h))].sum()/discount[:min(20,int(t))].sum() for h,t in zip(hits,total)])
                diag=selection['validation_candidate_diagnostics'][str(gamma)]
                for key,value in [('candidate_recall100',cover),('candidate_ndcg20_ceiling',ceil)]:check(tag+'/'+key,abs(np.mean([value[qgroup==j].mean() for j in range(10)])-diag[key])<1e-7)
        return scores,refs
    held_all=[]
    for fold in range(3):
        fit=manifest[f'fold{fold}_fit'];valid=manifest[f'fold{fold}_validation'];held=manifest[f'fold{fold}_heldout'];held_all.extend(held.tolist())
        check(f'fold{fold} isolation',not(set(family[fit])&set(family[valid]) or set(family[fit])&set(family[held]) or set(family[valid])&set(family[held])))
        q,t=experiment.run.screen.base.queries(x[held],12093000+fold)
        inspect_packs(f'fold{fold}',fit,q,g[held])
    check('OOF coverage',np.array_equal(np.array(held_all),manifest['oof_ids']) and np.array_equal(np.sort(held_all),train) and len(held_all)==selection['oof_rows'])
    model=joblib.load(out/'reranker.joblib');eta=choice['eta'];gamma=choice['gamma']
    vq,vt=experiment.run.screen.base.queries(x[val],data.SEED+1000)
    vs,vrefs=inspect_packs('full',train,vq,g[val],vt,True)
    vm=reference_metrics(reference_scores(model,vrefs[gamma],eta),vq,vt)['ndcg@20']
    check('selected validation score',abs(np.mean([vm[g[val]==j].mean() for j in range(10)])-choice['score'])<1e-7)
    tq,tt=experiment.run.screen.base.queries(x[test],data.SEED+2000)
    # Only selected-gamma test performance is evaluated; gamma0 below replays an
    # already published control, and unselected test candidates are not screened.
    ts=experiment.base_scores(src,'full',x,g,train,tq,g[test])
    tp=experiment.make_pack(ts,tq,g[test],x[train],g[train],gamma)
    ref=reference_pack(ts,tq,g[test],x[train],g[train],gamma)
    check('test selected candidates',np.array_equal(tp['candidate_ids'],ref['candidate_ids']))
    check('test selected features',np.allclose(tp['candidate_features'],ref['candidate_features'],rtol=0,atol=3e-7))
    score=reference_scores(model,ref,eta)
    check('selected score blend and background',np.array_equal(score,experiment.score_candidates(model,tp,eta)))
    with np.load(out/'test_arrays.npz',allow_pickle=False) as z:arrays=dict(z)
    group=g[test];macro=lambda v:float(np.mean([v[group==j].mean() for j in range(10)]))
    check('test alignment',np.array_equal(arrays['family'],family[test]) and np.array_equal(arrays['group'],group))
    for key,values in reference_metrics(score,tq,tt).items():
        saved=result['retrieval'][key]
        check(key+' replay',np.allclose(values,arrays['retrieval|'+key],rtol=0,atol=1e-7))
        check(key+' macro',abs(macro(values)-saved['macro'])<1e-7)
        check(key+' micro',abs(values.mean()-saved['micro'])<1e-7)
        for j,name in enumerate(experiment.run.screen.base.GROUPS):check(key+'/'+name,abs(values[group==j].mean()-saved['groups'][name])<1e-7)
    hits=np.take_along_axis(tt,ref['candidate_ids'],axis=1).sum(1);total=tt.sum(1);disc=1/np.log2(np.arange(2,22))
    coverage=hits/total;ceiling=np.array([disc[:min(20,int(h))].sum()/disc[:min(20,int(t))].sum() for h,t in zip(hits,total)])
    check('candidate coverage',abs(macro(coverage)-result['candidate_diagnostics']['candidate_recall100'])<1e-7)
    check('candidate ceiling',abs(macro(ceiling)-result['candidate_diagnostics']['candidate_ndcg20_ceiling'])<1e-7)
    check('within candidate ceiling',np.all(arrays['retrieval|ndcg@20']<=ceiling+1e-7))
    with np.load(parents['conditioned']/'learned/test_arrays.npz',allow_pickle=False) as z:check('conditioned comparator binding',np.array_equal(z['reranker|ndcg@20'],arrays['conditioned|ndcg@20']))
    if args.study=='original':
        oldmodel=joblib.load(old/'reranker.joblib');oldeta=oldsel['selected']['eta']
        zero=experiment.make_pack(ts,tq,group,x[train],g[train],0.)
        legacy=frequency_inputs(ts,tq,group,x[train],g[train])
        check('gamma0 exact old model score parity',np.array_equal(experiment.score_candidates(oldmodel,zero,oldeta),legacy_rerank(oldmodel,legacy,oldeta)))
        replay=reference_metrics(reference_scores(oldmodel,reference_pack(ts,tq,group,x[train],g[train],0.),oldeta),tq,tt)['ndcg@20']
        with np.load(old/'test_arrays.npz',allow_pickle=False) as z:
            check('prior frequency comparator binding',np.array_equal(z['frequency_only|ndcg@20'],arrays['previous_frequency|ndcg@20']))
            check('gamma0 prior test replay',np.allclose(replay,z['frequency_only|ndcg@20'],rtol=0,atol=1e-7))
    unique,inv=np.unique(family[test],return_inverse=True);counts=np.zeros((len(unique),10));np.add.at(counts,(inv,group),1)
    pairs=[('primary_conditioned_minus_retrieval','conditioned','retrieval')]
    if args.study=='original':pairs.append(('secondary_retrieval_minus_previous_descriptive','retrieval','previous_frequency'))
    for name,left,right in pairs:
        delta=arrays[left+'|ndcg@20']-arrays[right+'|ndcg@20'];sums=np.zeros_like(counts);np.add.at(sums,(inv,group),delta);draws=[];rng=np.random.default_rng(12093029)
        for _ in range(2000):
            ids=rng.integers(0,len(unique),len(unique));den=counts[ids].sum(0)
            if (den>0).all():draws.append(np.mean(sums[ids].sum(0)/den))
        saved=result['contrasts'][name]
        check(name+' mean',abs(macro(delta)-saved['delta'])<1e-12)
        check(name+' CI',np.allclose(np.quantile(draws,[.005,.995]),saved['ci99'],rtol=0,atol=1e-12))
        check(name+' draws',len(draws)==saved['draws'])
        for j,label in enumerate(experiment.run.screen.base.GROUPS):check(name+'/'+label,abs(delta[group==j].mean()-saved['group_delta'][label])<1e-12)
    record={'status':'passed','study':args.study,'check_count':len(checks),'checks':checks,'verifier_sha256':sha(Path(__file__).resolve()),
            'output_hashes':{p:sha(out/p) for p in ('receipt.json','selection.json','results.json','test_arrays.npz','reranker.joblib')},
            'scope':'Independent generator/feature/score/metric/bootstrap and lineage replay; no refit; no unselected test screening',
            'limits':'100-setting frequency search vs20-setting original; conditional exploratory panel contrasts, not global confirmation or causal mechanism attribution'}
    dest.write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'status':'passed','study':args.study,'checks':len(checks)}))

if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
