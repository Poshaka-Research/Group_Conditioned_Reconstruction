"""Frequency-only control reusing verified blind bases; validation selection, one test evaluation."""
from __future__ import annotations
import json
import platform
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import gcre_source_data as data
import learned_fusion_experiment as run
from gcre_source_control import BlindMaskedSetRanker, blind_inputs
from learned_recipe_fusion import inputs, fit_reranker, rerank_scores

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/gcre_frequency_20261029'
SOURCE=ROOT/'output/gcre_source_20261029'
PROTOCOL=ROOT/'docs/GCRE_FREQUENCY_2026-10-29/PROTOCOL.md'
sha=run.screen.base.sha


def frequency_inputs(scores, query, group, train, train_group):
    pack=inputs(scores,query,group,train,train_group)
    pack['candidate_features'][:,:,21:31]=0
    return pack


def load_base(src,stem,items):
    with np.load(src/f'{stem}_ease.npz',allow_pickle=False) as z:
        pool=z['pool']; matrices=list(z['groups'])
        if not all(np.array_equal(m,pool) for m in matrices): raise ValueError('Blind linear matrices differ')
    models={}
    for arm in ('bias','conditioned'):
        models[arm]=[]
        for init in (901,902):
            model=BlindMaskedSetRanker(items,10,arm).to(run.DEVICE)
            with np.load(src/f'{stem}_{arm}_{init}.npz',allow_pickle=False) as z:
                model.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files})
            model.eval(); models[arm].append(model)
    return matrices,models


def make_pack(src,stem,x,g,fit,q,qg):
    matrices,models=load_base(src,stem,x.shape[1])
    scores=[run.ease_predict(matrices,q,qg)]
    scores += [np.mean([run.screen.predict(m,q,qg) for m in models[arm]],axis=0) for arm in ('bias','conditioned')]
    freq=frequency_inputs(scores,q,qg,x[fit],g[fit])
    blind=blind_inputs(scores,q,qg,x[fit],g[fit])
    if not np.array_equal(freq['candidate_ids'],blind['candidate_ids']): raise ValueError('Candidate mismatch')
    if not np.array_equal(freq['rr'],blind['rr']): raise ValueError('Scores differ')
    if np.any(freq['candidate_features'][:,:,21:31]): raise ValueError('One-hot not zero')
    return freq


def main():
    if OUT.exists(): raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True); started=time.perf_counter()
    files=['setup/gcre_frequency_control.py','docs/GCRE_FREQUENCY_2026-10-29/PROTOCOL.md',
           'setup/gcre_source_data.py','code/gcre_source_control.py','code/learned_recipe_fusion.py',
           'setup/learned_fusion_experiment.py','setup/masked_ranking_screen.py','setup/indic_completion.py']
    receipt={'status':'running','phase':'lineage','source_hashes':{p:sha(ROOT/p) for p in files},
             'environment':{'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,
                            'numpy':np.__version__,'device':str(run.DEVICE)},'protocol_sha256':sha(PROTOCOL)}
    def save(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    def write(): save(OUT/'receipt.json',receipt)
    write()
    try:
        parents={}; parent_hash={}
        for arm in ('blind','conditioned'):
            p=SOURCE/arm
            parent=json.loads((p/'receipt.json').read_text()); ver=json.loads((p/'source_verification.json').read_text())
            if parent['status']!='complete' or ver['status']!='passed' or ver['arm']!=arm: raise ValueError('Unverified parent '+arm)
            for rel,h in parent['source_hashes'].items():
                if sha(ROOT/rel)!=h: raise ValueError('Parent source changed: '+rel)
            for path,h in parent['input_hashes'].items():
                if sha(path)!=h: raise ValueError('Parent input changed: '+path)
            for rel,h in ver['artifact_hashes'].items():
                if sha(p/rel)!=h: raise ValueError('Verified artifact changed: '+rel)
            lr=json.loads((p/'learned/receipt.json').read_text())
            for name,h in lr['checkpoint_hashes'].items():
                if sha(p/'learned'/name)!=h: raise ValueError('Checkpoint changed: '+name)
            parents[arm]=p; parent_hash[arm]={'receipt':sha(p/'receipt.json'), 'verification':sha(p/'source_verification.json'),
                'learned_receipt':sha(p/'learned/receipt.json'), 'checkpoints':lr['checkpoint_hashes'], 'verified_artifacts':ver['artifact_hashes']}
        receipt['parents']=parent_hash; receipt['phase']='reconstruct OOF';write()
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
        x,g,fam,parts,vocab,audit=data.prepare(); train,val,test=parts
        src=parents['blind']/'learned'
        with np.load(src/'split_manifest.npz',allow_pickle=False) as z:
            if not np.array_equal(z['family'],fam) or not np.array_equal(z['group'],g): raise ValueError('Manifest data mismatch')
            if not np.array_equal(z['train'],train) or not np.array_equal(z['validation'],val) or not np.array_equal(z['test'],test): raise ValueError('Split mismatch')
            oofids=z['oof_ids'].copy()
            folds=[(z[f'fold{j}_fit'].copy(),z[f'fold{j}_validation'].copy(),z[f'fold{j}_heldout'].copy()) for j in range(3)]
        packs=[]; targets=[]; helds=[]
        for j,(fit,valid,held) in enumerate(folds):
            if set(fam[fit])&(set(fam[valid])|set(fam[held])) or set(fam[valid])&set(fam[held]): raise ValueError('OOF family overlap')
            q,t=run.screen.base.queries(x[held],12093000+j)
            packs.append(make_pack(src,f'fold{j}',x,g,fit,q,g[held])); targets.append(t); helds.append(held)
        if not np.array_equal(np.concatenate(helds),oofids): raise ValueError('OOF order mismatch')
        oof={k:np.concatenate([p[k] for p in packs]) for k in packs[0]}; target=np.concatenate(targets)
        vq,vt=run.screen.base.queries(x[val],data.SEED+1000)
        vp=make_pack(src,'full',x,g,train,vq,g[val])
        score=lambda s:run.screen.base.macro(run.screen.base.metrics(s,vq,vt)['ndcg@20'],g[val])
        curve=[]; bestscore=-np.inf; best=None
        receipt['phase']='validation selection';write()
        with threadpool_limits(limits=2):
            for leaves in (15,31):
                for iters in (100,200):
                    model=fit_reranker(oof,target,leaves,iters)
                    for eta in (0,.25,.5,.75,1):
                        value=score(rerank_scores(model,vp,eta)); c={'leaves':leaves,'iterations':iters,'eta':eta,'score':value};curve.append(c)
                        if value>bestscore: bestscore=value; best=model; choice=c
        joblib.dump(best,OUT/'reranker.joblib')
        save(OUT/'selection.json',{'selected':choice,'curve':curve,'model_sha256':sha(OUT/'reranker.joblib'), 'oof_rows':len(oofids)})
        receipt.update(phase='selection frozen; test',selection_sha256=sha(OUT/'selection.json'),model_sha256=sha(OUT/'reranker.joblib'));write()
        # No test targets or scores have been generated above this line.
        tq,tt=run.screen.base.queries(x[test],data.SEED+2000)
        tp=make_pack(src,'full',x,g,train,tq,g[test])
        freqscore=rerank_scores(best,tp,choice['eta'])
        pop=x[train].sum(0); group_pop=np.stack([x[train][g[train]==j].sum(0) for j in range(10)])
        score_arrays={'frequency_only':freqscore,'global_popularity':np.broadcast_to(pop,tq.shape),'group_popularity':group_pop[g[test]]}
        metrics={name:run.screen.base.metrics(s,tq,tt) for name,s in score_arrays.items()}
        arrays={'family':fam[test], 'group':g[test]}
        for name,m in metrics.items():
            for k,v in m.items(): arrays[name+'|'+k]=v
        for arm in ('blind','conditioned'):
            with np.load(parents[arm]/'learned/test_arrays.npz',allow_pickle=False) as z:
                if not np.array_equal(z['family'],fam[test]) or not np.array_equal(z['group'],g[test]): raise ValueError('Parent test alignment mismatch')
                arrays[arm+'|ndcg@20']=z['reranker|ndcg@20'].copy()
        group=g[test]; family=fam[test]
        reports={name:run.screen.summarize(m,group) for name,m in metrics.items()}
        contrasts={'primary_conditioned_minus_frequency':run.bootstrap(arrays['conditioned|ndcg@20']-arrays['frequency_only|ndcg@20'],group,family),
                   'secondary_frequency_minus_blind_descriptive':run.bootstrap(arrays['frequency_only|ndcg@20']-arrays['blind|ndcg@20'],group,family)}
        np.savez_compressed(OUT/'test_arrays.npz',**arrays)
        save(OUT/'results.json',{'scope':'exploratory single-source held-out ingredient completion', 'selected':choice,
            'models':reports,'contrasts':contrasts, 'test_rows':len(test),'test_arrays_sha256':sha(OUT/'test_arrays.npz')})
        for rel,h in receipt['source_hashes'].items():
            if sha(ROOT/rel)!=h: raise ValueError('Source changed: '+rel)
        for p,h in audit['input_sha256'].items():
            if sha(p)!=h: raise ValueError('Input changed: '+p)
        for arm,p in parents.items():
            bind=parent_hash[arm]
            for rel,h in bind['verified_artifacts'].items():
                if sha(p/rel)!=h: raise ValueError('Parent artifact changed: '+rel)
            for name,h in bind['checkpoints'].items():
                if sha(p/'learned'/name)!=h: raise ValueError('Parent checkpoint changed: '+name)
            if sha(p/'receipt.json')!=bind['receipt'] or sha(p/'source_verification.json')!=bind['verification']: raise ValueError('Parent receipt changed')
        if sha(OUT/'selection.json')!=receipt['selection_sha256'] or sha(OUT/'reranker.joblib')!=receipt['model_sha256']: raise ValueError('Frozen selection changed')
        receipt.update(status='complete',phase='complete',results_sha256=sha(OUT/'results.json'),test_arrays_sha256=sha(OUT/'test_arrays.npz'))
    except BaseException as exc:
        receipt.update(status='failed',error=repr(exc));raise
    finally:
        receipt['seconds']=time.perf_counter()-started;write()

if __name__=='__main__': main()
