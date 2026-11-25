"""Independent direct-array follow-up comparison review; no model fitting."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study',choices=['repeat','additional'],required=True)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); read=lambda p:json.loads(p.read_text(encoding='utf-8')); checks=[]
    if (args.out/'RESULT_REVIEW.json').exists() or (args.out/'RESULT_REVIEW.md').exists(): raise SystemExit('Refusing review overwrite')
    def check(name,condition):
        if not condition: raise AssertionError(name)
        checks.append(name)
    # Fail closed before reading outcomes from any pending study.
    for arm in ('conditioned','blind'):
        check(arm+' complete',read(args.run/arm/'receipt.json')['status']=='complete')
        verify=read(args.run/arm/'followup_verification.json')
        check(arm+' followup passed',verify['status']=='passed' and verify['study']==args.study)
    report=read(args.run/'comparison/comparison.json')
    check('comparison study',report['study']==args.study)
    check('comparison frozen source',sha(ROOT/'setup/gcre_followup_compare.py')==report['comparison_source_sha256'])
    arrays={}; pre={}
    for arm in ('conditioned','blind'):
        parent=args.run/arm; receipt=read(parent/'receipt.json'); verified=read(parent/'source_verification.json'); follow=read(parent/'followup_verification.json')
        check(arm+' source verification binding',sha(parent/'source_verification.json')==report['verification_hashes'][arm]==follow['source_verification_sha256'])
        check(arm+' followup verifier source',sha(ROOT/'setup/gcre_followup_verify.py')==follow['verifier_sha256'])
        verifier='gcre_source_verify.py' if args.study=='repeat' else 'gcre_additional_verify.py'
        check(arm+' saved-model verifier source',sha(ROOT/'setup'/verifier)==verified['verification_source_sha256'])
        for rel,h in verified['artifact_hashes'].items(): check(arm+' artifact '+rel,sha(parent/rel)==h)
        for rel,h in receipt['source_hashes'].items(): check(arm+' source '+rel,sha(ROOT/rel)==h)
        for path,h in receipt['input_hashes'].items(): check(arm+' input '+path,sha(Path(path))==h)
        expected=[1901,1902] if args.study=='repeat' else [901,902]
        check(arm+' declared neural IDs',receipt['neural_initialization_ids']==expected)
        fits=list((parent/'learned').glob('*_bias_*.json'))+list((parent/'learned').glob('*_conditioned_*.json'))
        check(arm+' 16 neural fits',len(fits)==16)
        for path in fits:
            slot=int(path.stem.rsplit('_',1)[1]); check(arm+'/'+path.stem+' actual ID',read(path)['init']==(slot+1000 if args.study=='repeat' else slot))
        pre[arm]=read(parent/'preflight.json')
        with np.load(parent/'learned/test_arrays.npz',allow_pickle=False) as z: arrays[arm]=dict(z)
    check('paired preflight',pre['conditioned']==pre['blind'])
    audit=pre['conditioned']; split=np.array(audit['split_labels']); sources=np.array(audit['source_sites']); declared=audit['source_holdout']
    declared=[declared] if isinstance(declared,str) else declared
    check('source holdout membership',set(sources[split==2])==set(declared) and not np.isin(sources[split!=2],declared).any())
    check('reported panel',set(report['held_sources'])==set(declared))
    c,b=arrays['conditioned'],arrays['blind']; group=c['group']; family=c['family']
    check('paired arrays',np.array_equal(group,b['group']) and np.array_equal(family,b['family']))
    macro=lambda v:float(np.mean([v[group==j].mean() for j in range(10)]))
    delta=c['reranker|ndcg@20']-b['reranker|ndcg@20']; primary=report['primary']
    for name,value in [('delta',macro(delta)),('conditioned_macro',macro(c['reranker|ndcg@20'])),('blind_macro',macro(b['reranker|ndcg@20']))]:
        check('primary '+name,abs(value-primary[name])<1e-14)
    for j,(name,v) in enumerate(primary['per_cuisine'].items()):
        check(name+' mean',abs(delta[group==j].mean()-v['delta'])<1e-14)
        check(name+' n',int((group==j).sum())==v['n'])
    for key,v in report['candidate_diagnostics'].items():
        check(key+' conditioned',abs(macro(c[key])-v['conditioned_macro'])<1e-14)
        check(key+' blind',abs(macro(b[key])-v['blind_macro'])<1e-14)
        check(key+' delta',abs(macro(c[key]-b[key])-v['delta'])<1e-14)
    unique,inv=np.unique(family,return_inverse=True); counts=np.zeros((len(unique),10)); sums=np.zeros_like(counts)
    np.add.at(counts,(inv,group),1); np.add.at(sums,(inv,group),delta); rng=np.random.default_rng(12093029); draws=[]
    for _ in range(2000):
        ids=rng.integers(0,len(unique),len(unique)); den=counts[ids].sum(0)
        if (den>0).all(): draws.append(float(np.mean(sums[ids].sum(0)/den)))
    check('bootstrap CI',np.allclose(np.quantile(draws,[.005,.995]),primary['ci99'],rtol=0,atol=1e-14))
    check('bootstrap valid count',len(draws)==primary['draws'])
    source_slices=report['source_slices_descriptive']; test_sources=sources[split==2]
    for source,v in source_slices.items():
        selected=test_sources==source; supported=sorted(set(group[selected].tolist()))
        check(source+' support',v['supported_groups']==supported and v['n']==int(selected.sum()))
        check(source+' macro',abs(np.mean([delta[selected&(group==j)].mean() for j in supported])-v['macro_over_supported_groups'])<1e-14)
    previous=None
    if args.study=='repeat':
        old=read(ROOT/'output/gcre_source_20261029/comparison/comparison.json')
        previous=old['primary']
        check('same original split audit',audit==read(ROOT/'output/gcre_source_20261029/conditioned/preflight.json'))
    record={'status':'passed','study':args.study,'check_count':len(checks),'checks':checks,'primary':primary,
            'previous_original_primary':previous,'candidate_diagnostics':report['candidate_diagnostics'],
            'comparison_sha256':sha(args.run/'comparison/comparison.json'),'reviewer_source_sha256':sha(Path(__file__).resolve()),
            'scope':'Independent direct paired-array/bootstrap and binding checks; no fitting or experimental output changes'}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'RESULT_REVIEW.json').write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
    lines=[f'# Independent {args.study} result review — 29 October 2026','',
           f"**{len(checks)} checks passed.** Verified frozen comparison/verifier/source/input hashes, output bindings, actual neural seed IDs, source separation, paired data alignment, candidate diagnostics and direct paired macro/2,000-draw family-bootstrap calculations. No models were fitted or experimental outputs changed.",'',
           f"Primary conditioned-minus-blind reranker difference: **{primary['delta']:+.9f} macro NDCG@20**, conditional 99% interval **[{primary['ci99'][0]:+.9f}, {primary['ci99'][1]:+.9f}]**. Positive cuisine point differences: {sum(v['delta']>0 for v in primary['per_cuisine'].values())}/10. This is not ten separate significance findings.",'']
    if previous is not None:
        lines+=['| Stochastic training realization | Paired macro difference | Conditional 99% interval |','|---|---:|---|',
          f"| Initial IDs 901/902 | {previous['delta']:+.9f} | [{previous['ci99'][0]:+.9f}, {previous['ci99'][1]:+.9f}] |",
          f"| Repeat IDs 1901/1902 | {primary['delta']:+.9f} | [{primary['ci99'][0]:+.9f}, {primary['ci99'][1]:+.9f}] |",'',
          'Both realizations use the same publisher, split, OOF catalog and evaluation masks. The repeat contains 32 fresh neural fits across both pipelines; initialization IDs also change training mask/minibatch RNG. These two observed realizations show descriptive stability only. They do not estimate refitting uncertainty, constitute independent data replications, or justify treating the same recipes twice as independent observations. Neither the better realization nor the global winning model family was substituted for the fixed reranker primary.','']
    else:
        lines+=['The panel was selected from source/cuisine metadata and evaluated after prior corpus study. Different panel composition, training data and vocabulary mean a difference from the first source result cannot be attributed solely to publisher identity. Source-specific slices are descriptive and average only supported cuisines; a small fixed panel cannot estimate source-population uncertainty.','']
    lines+=['Candidate sets differ between conditioned and blind pipelines, so the contrast concerns the full supplied-group information intervention, including retrieval and ordering. It does not establish reranker novelty, necessity of any individual group channel or cultural causality. Family intervals are conditional on these fitted models and held-out publisher panel; they omit source-population and refitting uncertainty. This remains exploratory recipe reconstruction, not personalized preference or dietary safety evidence.','',
            'Full check names and source bindings are in [RESULT_REVIEW.json](RESULT_REVIEW.json). AI tools assisted this internal verification; it is not external peer review.']
    (args.out/'RESULT_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'status':'passed','checks':len(checks),'delta':primary['delta']}))

if __name__=='__main__': main()
