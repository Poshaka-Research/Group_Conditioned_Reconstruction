"""Joint frequency-retrieval/reranking search; fixed held-out-source evaluation."""
from __future__ import annotations
import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import gcre_source_data as original
import gcre_additional_source_preflight as additional
import learned_fusion_experiment as run
from gcre_frequency_control import load_base
from gcre_frequency_retrieval import make_pack, score_candidates, GAMMAS
from learned_recipe_fusion import fit_reranker

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'docs/GCRE_FREQUENCY_RETRIEVAL_2026-10-30/PROTOCOL.md'
sha=run.screen.base.sha


def base_scores(src,stem,x,g,fit,q,qg):
    matrices,models=load_base(src,stem,x.shape[1])
    scores=[run.ease_predict(matrices,q,qg)]
    scores += [np.mean([run.screen.predict(m,q,qg) for m in models[arm]],axis=0) for arm in ('bias','conditioned')]
    return scores


def diagnostics(pack,target,group):
    hits=np.take_along_axis(target,pack['candidate_ids'],axis=1).sum(1)
    total=target.sum(1)
    disc=1/np.log2(np.arange(2,22)); cs=np.r_[0,np.cumsum(disc)]
    return {'candidate_recall100':run.screen.base.macro(hits/total,group),
            'candidate_ndcg20_ceiling':run.screen.base.macro(cs[np.minimum(hits,20).astype(int)]/cs[np.minimum(total,20).astype(int)],group)}


def parent_bind(parent,arm):
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    r=read(parent/'receipt.json'); v=read(parent/'source_verification.json'); lr=read(parent/'learned/receipt.json')
    if r['status']!='complete' or v['status']!='passed' or r['arm']!=arm: raise ValueError('Unverified parent')
    for rel,h in r['source_hashes'].items():
        if sha(ROOT/rel)!=h: raise ValueError('Parent source mismatch '+rel)
    for path,h in r['input_hashes'].items():
        if sha(path)!=h: raise ValueError('Parent input mismatch '+path)
    for rel,h in v['artifact_hashes'].items():
        if sha(parent/rel)!=h: raise ValueError('Parent verification mismatch '+rel)
    for name,h in lr['checkpoint_hashes'].items():
        if sha(parent/'learned'/name)!=h: raise ValueError('Parent checkpoint mismatch '+name)
    return {'receipt':sha(parent/'receipt.json'),'verification':sha(parent/'source_verification.json'),
            'learned_receipt':sha(parent/'learned/receipt.json'),'verified_artifacts':v['artifact_hashes'],
            'checkpoints':lr['checkpoint_hashes']}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study',choices=['original','additional'],required=True)
    args=ap.parse_args();data=original if args.study=='original' else additional
    source=ROOT/('output/gcre_source_20261029' if args.study=='original' else 'output/gcre_additional_source_20261029')
    out=ROOT/'output/gcre_frequency_retrieval_20261030'/args.study
    if not PROTOCOL.is_file(): raise SystemExit('Frozen protocol required before fitting')
    if out.exists(): raise SystemExit('Refusing overwrite')
    out.mkdir(parents=True); started=time.perf_counter()
    own=['setup/gcre_frequency_retrieval_experiment.py','code/gcre_frequency_retrieval.py',
         'setup/gcre_frequency_control.py','docs/GCRE_FREQUENCY_RETRIEVAL_2026-10-30/PROTOCOL.md']
    receipt={'status':'running','phase':'lineage','study':args.study,
        'source_hashes':{p:sha(ROOT/p) for p in own},'environment':{'python':sys.version,'platform':platform.platform(),
        'torch':torch.__version__,'numpy':np.__version__,'device':str(run.DEVICE)},
        'search':{'gammas':GAMMAS,'leaves':[15,31],'iterations':[100,200],'eta':[0,.25,.5,.75,1], 'threads':2}}
    def save(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    def write():save(out/'receipt.json',receipt)
    write()
    try:
        parents={a:source/a for a in ('blind','conditioned')}
        binding={a:parent_bind(p,a) for a,p in parents.items()};receipt['parents']=binding
        old=ROOT/'output/gcre_frequency_20261029'
        if args.study=='original':
            old_receipt=json.loads((old/'receipt.json').read_text()); old_verify=json.loads((old/'verification.json').read_text())
            if old_receipt['status']!='complete' or old_verify['status']!='passed':raise ValueError('Prior frequency result not verified')
            for name,h in old_verify['output_hashes'].items():
                if sha(old/name)!=h: raise ValueError('Prior verified output mismatch '+name)
            receipt['previous_frequency']={name:sha(old/name) for name in ('receipt.json','verification.json','test_arrays.npz')}
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
        x,g,fam,parts,vocab,audit=data.prepare();train,val,test=parts;src=parents['blind']/'learned'
        with np.load(src/'split_manifest.npz',allow_pickle=False) as z:
            for key,expected in [('family',fam),('group',g),('train',train),('validation',val),('test',test)]:
                if not np.array_equal(z[key],expected):raise ValueError('Manifest mismatch '+key)
            ids=z['oof_ids'].copy();folds=[(z[f'fold{j}_fit'].copy(),z[f'fold{j}_validation'].copy(),z[f'fold{j}_heldout'].copy()) for j in range(3)]
        cached=[];helds=[]
        for j,(fit,valid,held) in enumerate(folds):
            if set(fam[fit])&(set(fam[valid])|set(fam[held])) or set(fam[valid])&set(fam[held]):raise ValueError('Family overlap')
            q,t=run.screen.base.queries(x[held],12093000+j)
            cached.append((base_scores(src,f'fold{j}',x,g,fit,q,g[held]),q,t,fit,held));helds.append(held)
        if not np.array_equal(np.concatenate(helds),ids):raise ValueError('OOF order mismatch')
        vq,vt=run.screen.base.queries(x[val],data.SEED+1000)
        vs=base_scores(src,'full',x,g,train,vq,g[val])
        receipt['phase']='validation joint grid';write()
        curve=[];diag={};bestscore=-np.inf;best=None;choice=None
        with threadpool_limits(limits=2):
            for gamma in GAMMAS:
                packs=[make_pack(sc,q,g[held],x[fit],g[fit],gamma) for sc,q,t,fit,held in cached]
                oof={k:np.concatenate([p[k] for p in packs]) for k in ('rr','qf','candidate_features','candidate_ids','group','query')}
                targets=np.concatenate([item[2] for item in cached])
                vp=make_pack(vs,vq,g[val],x[train],g[train],gamma);diag[str(gamma)]=diagnostics(vp,vt,g[val])
                for leaves in (15,31):
                    for iters in (100,200):
                        model=fit_reranker(oof,targets,leaves,iters)
                        for eta in (0,.25,.5,.75,1):
                            value=run.screen.base.macro(run.screen.base.metrics(score_candidates(model,vp,eta),vq,vt)['ndcg@20'],g[val])
                            row={'gamma':gamma,'leaves':leaves,'iterations':iters,'eta':eta,'score':value};curve.append(row)
                            if value>bestscore:bestscore=value;best=model;choice=row
                del packs,oof,vp,targets;gc.collect()
                print('VALIDATION GAMMA',gamma,flush=True)
        joblib.dump(best,out/'reranker.joblib')
        save(out/'selection.json',{'selected':choice,'curve':curve,'validation_candidate_diagnostics':diag,
             'selection_rule':'first maximum in gamma, leaves, iterations, eta loop order',
             'model_sha256':sha(out/'reranker.joblib'),'oof_rows':len(ids)})
        receipt.update(phase='selection frozen; test',selection_sha256=sha(out/'selection.json'),model_sha256=sha(out/'reranker.joblib'));write()
        tq,tt=run.screen.base.queries(x[test],data.SEED+2000)
        ts=base_scores(src,'full',x,g,train,tq,g[test]);tp=make_pack(ts,tq,g[test],x[train],g[train],choice['gamma'])
        metric=run.screen.base.metrics(score_candidates(best,tp,choice['eta']),tq,tt)
        arrays={'family':fam[test],'group':g[test]}
        for k,v in metric.items():arrays['retrieval|'+k]=v
        with np.load(parents['conditioned']/'learned/test_arrays.npz',allow_pickle=False) as z:
            if not np.array_equal(z['family'],fam[test]) or not np.array_equal(z['group'],g[test]):raise ValueError('Comparator alignment mismatch')
            arrays['conditioned|ndcg@20']=z['reranker|ndcg@20'].copy()
        contrasts={'primary_conditioned_minus_retrieval':run.bootstrap(arrays['conditioned|ndcg@20']-arrays['retrieval|ndcg@20'],g[test],fam[test])}
        if args.study=='original':
            with np.load(old/'test_arrays.npz',allow_pickle=False) as z:
                if not np.array_equal(z['family'],fam[test]) or not np.array_equal(z['group'],g[test]):raise ValueError('Prior frequency alignment mismatch')
                arrays['previous_frequency|ndcg@20']=z['frequency_only|ndcg@20'].copy()
            contrasts['secondary_retrieval_minus_previous_descriptive']=run.bootstrap(arrays['retrieval|ndcg@20']-arrays['previous_frequency|ndcg@20'],g[test],fam[test])
        np.savez_compressed(out/'test_arrays.npz',**arrays)
        save(out/'results.json',{'study':args.study,'selected':choice,'retrieval':run.screen.summarize(metric,g[test]),
             'candidate_diagnostics':diagnostics(tp,tt,g[test]),'contrasts':contrasts,'test_rows':len(test),
             'test_arrays_sha256':sha(out/'test_arrays.npz')})
        for rel,h in receipt['source_hashes'].items():
            if sha(ROOT/rel)!=h:raise ValueError('Source changed '+rel)
        for p,h in audit['input_sha256'].items():
            if sha(p)!=h:raise ValueError('Input changed '+p)
        for a,p in parents.items():
            if parent_bind(p,a)!=binding[a]:raise ValueError('Parent changed '+a)
        if args.study=='original':
            for name,h in receipt['previous_frequency'].items():
                if sha(old/name)!=h:raise ValueError('Previous frequency changed '+name)
        if sha(out/'selection.json')!=receipt['selection_sha256'] or sha(out/'reranker.joblib')!=receipt['model_sha256']:raise ValueError('Frozen selection changed')
        receipt.update(status='complete',phase='complete',results_sha256=sha(out/'results.json'),test_arrays_sha256=sha(out/'test_arrays.npz'))
    except BaseException as exc:
        receipt.update(status='failed',error=repr(exc));raise
    finally:
        receipt['seconds']=time.perf_counter()-started;write()

if __name__=='__main__':main()
