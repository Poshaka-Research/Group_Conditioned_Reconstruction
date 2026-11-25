"""Blind ensemble vs pooled EASE on the five partitions, from saved per-query arrays (reviewer point; no fitting)."""
import json
from pathlib import Path
import numpy as np
import gcre_partition_data as pdata
from gcre_partition_compare import bootstrap, macro

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/GCRE_PARTITIONS_2026-11-15/ensemble_gain.json'
if OUT.exists():
    raise SystemExit('Refusing overwrite')
rows = []
for s in pdata.SEEDS:
    with np.load(ROOT / f'output/gcre_svdae_20261115/s{s}_arrays.npz') as z:
        pooled = z['pooled_ease|ndcg@20'].copy(); fam = z['family'].copy(); grp = z['group'].copy()
    with np.load(ROOT / f'output/gcre_partitions_20261115/s{s}/blind/learned/test_arrays.npz') as z:
        assert np.array_equal(z['family'], fam) and np.array_equal(z['group'], grp)
        bc = z['constant|ndcg@20'].copy(); br = z['reranker|ndcg@20'].copy()
    blind_sel = json.loads((ROOT / f'output/gcre_partitions_20261115/s{s}/blind/learned/selections.json').read_text())['models']['constant']['selected']['weights']
    rows.append(dict(seed=s, pooled=macro(pooled, grp), blind_constant=macro(bc, grp), blind_constant_weights=blind_sel,
                     blind_constant_minus_pooled=bootstrap(bc - pooled, grp, fam), blind_reranker_minus_pooled=bootstrap(br - pooled, grp, fam)))
summ = {}
for k in ('blind_constant_minus_pooled', 'blind_reranker_minus_pooled'):
    d = np.array([r[k]['delta'] for r in rows])
    summ[k] = dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()), intervals_above_zero=int(sum(r[k]['ci99'][0] > 0 for r in rows)))
OUT.write_text(json.dumps(dict(per_seed=rows, summary=summ,
                               note='Pooled EASE from output/gcre_svdae_20261115 (same lambda grid, same masks); blind arm from output/gcre_partitions_20261115'), indent=2), encoding='utf-8')
print(json.dumps(summ, indent=1)); print([(r['seed'], r['blind_constant_weights']) for r in rows])
