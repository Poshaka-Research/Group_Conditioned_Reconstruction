"""Independent direct ranking/metric replay of the fixed-configuration diagnostic."""
from pathlib import Path
import json
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
run=ROOT/'output/gcre_refresh_20261028/same_effective_ridge'
summary=json.loads((run/'summary.json').read_text())
receipt=json.loads((run/'receipt.json').read_text())
checks=[]
def check(name,ok): checks.append({'name':name,'passed':bool(ok)})
check('receipt complete',receipt['status']=='complete')
for rel,digest in receipt['source_hashes'].items():
    check('source '+rel,hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest)
for result in summary['runs']:
    seed=result['seed']; data=np.load(run/f'seed{seed}_replay.npz',allow_pickle=False)
    group=data['group']; q=data['query']; target=data['target']; metrics=[]
    for key in ('score_target','score_zero'):
        score=data[key].copy(); score[q>0]=-np.inf
        order=np.argsort(-score,axis=1,kind='stable')[:,:20]
        discount=1/np.log2(np.arange(2,22))
        ideal=np.array([discount[:min(20,int(n))].sum() for n in target.sum(1)])
        metric=(np.take_along_axis(target,order,axis=1)*discount).sum(1)/ideal
        metrics.append(np.array([metric[group==g].mean() for g in range(10)]))
    diff=metrics[0]-metrics[1]
    check(f'{seed} delta',np.isclose(diff.mean(),result['delta_macro'],rtol=0,atol=1e-12))
    for gid,(name,values) in enumerate(result['groups'].items()):
        check(f'{seed}/{name} target',np.isclose(metrics[0][gid],values['target'],rtol=0,atol=1e-12))
        check(f'{seed}/{name} zero',np.isclose(metrics[1][gid],values['zero_target'],rtol=0,atol=1e-12))
        if values['mu'] in (None,0): check(f'{seed}/{name} null effect',abs(diff[gid])<1e-12)
check('summary mean',np.isclose(np.mean([r['delta_macro'] for r in summary['runs']]),summary['mean_delta_macro'],rtol=0,atol=1e-12))
out={'passed':all(c['passed'] for c in checks),'check_count':len(checks),'checks':checks,
     'scope':'independent saved-score metric replay, no independent refit',
     'artifact_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in run.iterdir() if p.is_file()}}
(ROOT/'docs/GCRE_REFRESH_2026-10-28/SHRINKAGE_VERIFICATION.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps({'passed':out['passed'],'checks':len(checks),'seed_deltas':{r['seed']:r['delta_macro'] for r in summary['runs']},'inapplicable':sum(not v['applicable'] for r in summary['runs'] for v in r['groups'].values())}))
if not out['passed']: raise SystemExit(1)
