"""Additional publisher-panel saved-model verification; one arm per fresh process."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import torch
import gcre_additional_source_experiment as experiment
import gcre_additional_source_preflight as data

ROOT=Path(__file__).resolve().parents[1]

def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',choices=['conditioned','blind'],required=True)
    ap.add_argument('--out',type=Path,required=True,help='Parent arm directory containing learned/')
    args=ap.parse_args(); parent=args.out.resolve(); learned=parent/'learned'
    destination=parent/'source_verification.json'
    if destination.exists(): raise SystemExit('Refusing verification overwrite')
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    sha=experiment.run.screen.base.sha; checks=[]
    def check(name: str, condition: bool) -> None:
        if not condition: raise AssertionError(name)
        checks.append(name)
    receipt=read(parent/'receipt.json')
    check('parent completed',receipt['status']=='complete')
    check('arm identity',receipt['arm']==args.arm)
    for rel,h in receipt['source_hashes'].items(): check('source '+rel,sha(ROOT/rel)==h)
    for path,h in receipt['input_hashes'].items(): check('input '+path,sha(path)==h)
    preflight=read(parent/'preflight.json')
    declared=read(data.FOLDER/'PREFLIGHT.json')
    check('declared preflight data source hash',declared['source_sha256']==sha(ROOT/'setup/gcre_additional_source_preflight.py'))
    check('declared preflight binding',preflight=={k:v for k,v in declared.items() if k!='source_sha256'})
    check('receipt input binding',preflight['input_sha256']==receipt['input_hashes'])
    experiment.configure(args.arm,learned)
    run=experiment.run
    import verify_learned_fusion as original
    original.OUT=learned
    if (learned/'verification.json').exists(): raise SystemExit('Original verification already exists; preserve it')
    original.main()
    original_record=read(learned/'verification.json')
    check('original verifier passed',original_record['status']=='passed')
    x,g,family,parts,vocab,audit=run.prepare()
    check('preparation audit binding',audit==preflight)
    check('inner support binding',experiment.experiment.check_inner_support((x,g,family,parts,vocab,audit))==receipt['inner_support'])
    train,val,test=parts
    sources=np.array(audit['source_sites']); recipes=np.array(audit['recipe_ids'])
    check('recipe uniqueness',len(set(recipes))==len(recipes))
    check('test source isolation',np.all(np.isin(sources[test],audit['source_holdout'])) and set(sources[test])==set(audit['source_holdout']))
    check('training/validation source isolation',not np.isin(sources[np.r_[train,val]],audit['source_holdout']).any())
    check('quarantine absent',not set(recipes)&set(audit['purged_recipe_ids']))
    check('preflight family alignment',np.array_equal(family,np.array(audit['family_ids'])))
    split=np.array(audit['split_labels'])
    for s,ids in enumerate(parts): check(f'preflight partition {s}',np.array_equal(ids,np.flatnonzero(split==s)))
    with np.load(learned/'split_manifest.npz',allow_pickle=False) as z:
        check('manifest group alignment',np.array_equal(g,z['group']))
        check('manifest family alignment',np.array_equal(family,z['family']))
    with np.load(learned/'test_arrays.npz',allow_pickle=False) as z:
        check('test array group alignment',np.array_equal(g[test],z['group']))
        check('test array family alignment',np.array_equal(family[test],z['family']))
    if args.arm=='blind':
        with np.load(learned/'full_ease.npz',allow_pickle=False) as z:
            matrices=list(z['groups']); pool=z['pool']
        check('identical pooled group matrices',all(np.array_equal(m,pool) for m in matrices))
        q,target=run.screen.base.queries(x[test],run.SEED+2000)
        permuted=np.random.default_rng(2026102901).permutation(g[test])
        check('permutation changes labels',not np.array_equal(permuted,g[test]))
        models={}
        for arm in ('bias','conditioned'):
            models[arm]=[]
            for init in (901,902):
                model=run.MaskedSetRanker(len(vocab),10,arm).to(run.DEVICE)
                with np.load(learned/f'full_{arm}_{init}.npz',allow_pickle=False) as z:
                    model.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files})
                a=run.screen.predict(model,q,g[test]); b=run.screen.predict(model,q,permuted)
                check(f'{arm}/{init} prediction invariant',np.array_equal(a,b))
                models[arm].append(model)
        a=run.predict_pack((matrices,models),x,g,train,q,g[test])
        b=run.predict_pack((matrices,models),x,g,train,q,permuted)
        for key in ('rr','qf','candidate_ids','candidate_features'):
            check('pack invariant '+key,np.array_equal(a[key],b[key]))
        check('candidate group channels zero',np.all(a['candidate_features'][:,:,20:31]==0))
        check('candidate feature width',a['candidate_features'].shape[2]==31)
        selections=read(learned/'selections.json')['models']
        for name in selections:
            if name in ('constant','reranker'): continue
            gate=joblib.load(learned/f'{name}.joblib')
            check(name+' cuisine disabled',gate['cuisine'] is False)
            check(name+' score invariant',np.array_equal(run.gate_scores(gate,a)[0],run.gate_scores(gate,b)[0]))
        ranker=joblib.load(learned/'reranker.joblib'); eta=selections['reranker']['selected']['eta']
        check('reranker score invariant',np.array_equal(run.rerank_scores(ranker,a,eta),run.rerank_scores(ranker,b,eta)))
    artifacts=['receipt.json','preflight.json','learned/receipt.json','learned/selections.json',
               'learned/results.json','learned/test_arrays.npz','learned/split_manifest.npz','learned/verification.json']
    record=dict(status='passed',arm=args.arm,checks=checks,check_count=len(checks),
        original_check_count=original_record['checks'],
        original_advancement_ignored=True,
        scope='Independent saved-model replay and lineage verification; no refit; inherited advancement thresholds are not this study decision rule',
        verification_source_sha256=sha(Path(__file__).resolve()),
        artifact_hashes={p:sha(parent/p) for p in artifacts},test_recipe_ids=recipes[test].tolist())
    destination.write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'arm':args.arm,'checks':len(checks),'original_checks':original_record['checks'],'status':'passed'}))

if __name__=='__main__': main()
