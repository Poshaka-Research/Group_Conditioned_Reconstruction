"""Replay verifier for the GCRE-2 partition study (docs/GCRE2_PARTITIONS_2026-11-16). CPU; saved arrays and scores only.

Fused scores are saved as float32. A re-scoring mismatch is accepted only for a query whose float32 scores hold a tie within its
top 21 (a storage artefact, see verify_confirm_culinarydb.py); every such query is listed and they must stay under 0.1% of queries.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import learned_fusion_experiment as run
from gcre_ridge_standardised import ndcg20

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'output/gcre2_partitions_20261116'
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
PAIRS = {'P3P4_gcre2m_minus_gcre2': ('gcre2m', 'gcre2'), 'P1_gcre2_minus_gcre': ('gcre2', 'gcre'), 'gcre2_minus_constant': ('gcre2', 'constant'),
         'gcre2m_minus_gcre': ('gcre2m', 'gcre'), 'P2_gcre2_minus_abl_ease': ('gcre2', 'abl_ease'), 'P2_gcre2_minus_abl_pooled': ('gcre2', 'abl_pooled'),
         'P2_gcre2_minus_abl_no_neural': ('gcre2', 'abl_no_neural'), 'P2_gcre2_minus_abl_no_linear': ('gcre2', 'abl_no_linear')}


def main():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0; fail = []; ties = []
    def c(name, ok):
        nonlocal n; n += 1
        if not ok:
            fail.append(name)
    c('receipt', read(OUT / 'receipt.json')['status'] == 'complete')
    for seed in (12093021, 12093022, 12093023, 12093024, 12093025):
        r = read(OUT / f'seed{seed}.json')
        with np.load(OUT / f'seed{seed}_arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        with np.load(ROOT / f'output/gcre_partitions_20261115/s{seed}/conditioned/learned/test_arrays.npz') as z:
            c(f'{seed} gcre = parent', np.array_equal(z['reranker|ndcg@20'], a['0.5__gcre'])); c(f'{seed} constant = parent', np.array_equal(z['constant|ndcg@20'], a['0.5__constant']))
        for fr, body in r['fractions'].items():
            g, f = a[f'{fr}__group'], a[f'{fr}__family']
            for k, v in body['macro'].items():
                c(f'{seed} {fr} macro {k}', abs(float(np.mean([a[f"{fr}__{k}"][g == j].mean() for j in np.unique(g)])) - v) < 1e-12)
            for name, ref in body['contrasts'].items():
                x, y = PAIRS[name]; rep = run.bootstrap(a[f'{fr}__{x}'] - a[f'{fr}__{y}'], g, f)
                c(f'{seed} {fr} {name}', abs(rep['delta'] - ref['delta']) < 1e-9 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-9))
        with np.load(OUT / f'seed{seed}_scores.npz') as s:
            q, t = s['query'], s['target']
            for k in ('gcre2', 'gcre2m'):
                re = ndcg20(s[k], q, t); bad = np.flatnonzero(np.abs(re - a[f'0.5__{k}']) > 1e-5); ok = len(bad) <= 0.001 * len(re)
                for i in bad:
                    top = np.sort(np.where(q[i] > 0, -np.inf, s[k][i]))[::-1][:21]; tied = bool((np.diff(top) == 0).any()); ok = ok and tied
                    ties.append(dict(seed=seed, arm=k, query=int(i), float32_tie_in_top21=tied, abs_diff=float(abs(re[i] - a[f'0.5__{k}'][i]))))
                c(f'{seed} rescore {k}', ok)
    rep = dict(status='passed' if not fail else 'failed', checks=n, failures=fail[:30], rescoring_float32_tie_cases=ties,
               scope='parent-array identity, macro and interval replay at all three fractions, second-metric re-scoring of the fused scores at 50%')
    if not fail:
        dest.write_text(json.dumps(rep, indent=2), encoding='utf-8')
    print(rep['status'], n, 'checks; tie cases', len(ties), fail[:5])


if __name__ == '__main__':
    main()
