"""Replay verifier for the set-model extension study E1-E5 and E2b (plan task B5). CPU only; reads saved arrays and scores."""
from __future__ import annotations
import glob
import json
from pathlib import Path
import numpy as np
import gcre_linear_axis as la
import learned_fusion_experiment as run
from gcre_ridge_standardised import ndcg20

O = la.ROOT / 'output/gcre_set_extensions_20261116'
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
same = lambda rep, ref, tol=1e-9: abs(rep['delta'] - ref['delta']) < tol and np.allclose(rep['ci99'], ref['ci99'], atol=tol)


def main():
    dest = O / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0; fail = []
    def c(name, ok):
        nonlocal n; n += 1
        if not ok:
            fail.append(name)
    # E1
    for f in sorted(glob.glob(str(O / 'e1/s*/results.json'))):
        d = Path(f).parent; r = read(f); c(f'E1 {d.name} receipt', read(d / 'receipt.json')['status'] == 'complete')
        with np.load(d / 'arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        with np.load(d / 'scores.npz') as z:
            c(f'E1 {d.name} rescore', np.allclose(ndcg20(z['profile'], z['query'], z['target']), a['profile'], atol=1e-5))
        for name, (x, y) in dict(E1a_profile_minus_id=('profile', 'set_conditioned__ndcg@20'), E1b_profile_minus_blind=('profile', 'set_blind__ndcg@20'),
                                 E1c_gcre_minus_profile=('gcre__ndcg@20', 'profile')).items():
            c(f'E1 {d.name} {name}', same(run.bootstrap(a[x] - a[y], a['group'], a['family']), r['contrasts'][name]))
    # E3
    for f in sorted(glob.glob(str(O / 'e3/s*/results.json'))):
        d = Path(f).parent; r = read(f); c(f'E3 {d.name} receipt', read(d / 'receipt.json')['status'] == 'complete')
        with np.load(d / 'arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        c(f'E3 {d.name} half model rescored = saved', abs(r['half_id_rescored_macro'] - r['saved_half_id_macro']) < 1e-9)
        for fr in ('0.25', '0.5', '0.75'):
            g, fm = a[f'{fr}__group'], a[f'{fr}__family']
            for name, (x, y) in dict(E3_mixed_minus_half_id=('mixed_id', 'half_id'), mixed_id_minus_half_blind=('mixed_id', 'half_blind'),
                                     half_id_minus_half_blind=('half_id', 'half_blind')).items():
                c(f'E3 {d.name} {fr} {name}', same(run.bootstrap(a[f'{fr}__{x}'] - a[f'{fr}__{y}'], g, fm), r[fr]['contrasts'][name]))
    # E4
    for axis in ('region14', 'yummly'):
        for f in sorted(glob.glob(str(O / f'e4_{axis}/s*/results.json'))):
            d = Path(f).parent; r = read(f); c(f'E4 {axis} {d.name} receipt', read(d / 'receipt.json')['status'] == 'complete')
            c(f'E4 {axis} {d.name} not the confirmatory split', r['seed'] != 12093031)
            with np.load(d / 'arrays.npz') as z:
                a = {k: z[k] for k in z.files}
            G = r['groups']
            with np.load(d / 'queries.npz') as q:
                for kind in ('blind', 'id', 'profile'):
                    c(f'E4 {axis} {d.name} rescore {kind}', np.allclose(ndcg20(np.load(d / f'scores_{kind}.npy'), q['query'], q['target']), a[kind], atol=1e-5))
            for name, (x, y) in dict(E4a_id_minus_blind=('id', 'blind'), E4b_profile_minus_blind=('profile', 'blind'),
                                     E4c_id_minus_linear_conditioned=('id', 'linear_conditioned'), profile_minus_id=('profile', 'id')).items():
                c(f'E4 {axis} {d.name} {name}', same(la.boot(a[x] - a[y], a['group'], a['family'], G), r['contrasts'][name]))
    # E2 and E2b
    e2 = read(O / 'e2/s12093021/results.json'); e2b = read(O / 'e2b/heldout/results.json')
    c('E2 receipt', read(O / 'e2/s12093021/receipt.json')['status'] == 'complete'); c('E2b receipt', read(O / 'e2b/heldout/receipt.json')['status'] == 'complete')
    names = list(e2.keys())
    for k, name in enumerate(names):
        with np.load(O / f'e2/s12093021/heldout_{k}_arrays.npz') as z:
            a = {kk: z[kk] for kk in z.files}
        with np.load(O / f'e2/s12093021/heldout_{k}_scores.npz') as z:
            for v in ('unknown', 'support_10', 'support_50', 'support_200', 'full'):
                c(f'E2 {name} rescore {v}', np.allclose(ndcg20(z[v], z['query'], z['target']), a[v], atol=1e-5))
        z0 = np.zeros(len(a['family']), int)
        for v in ('support_10', 'support_50', 'support_200', 'full'):
            c(f'E2 {name} {v}', same(la.boot(a[v] - a['unknown'], z0, a['family'], 1), e2[name]['contrasts'][f'{v}_minus_unknown']))
        with np.load(O / f'e2b/heldout/heldout_{k}_arrays.npz') as z:
            b = {kk: z[kk] for kk in z.files}
        c(f'E2b {name} same test families', np.array_equal(b['family'], a['family']))
        for v in ('support_10', 'support_50', 'support_200', 'full'):
            c(f'E2b {name} {v}', same(la.boot(b[v] - b['unknown'], z0, b['family'], 1), e2b[name]['contrasts'][f'{v}_minus_unknown']))
            c(f'E2b {name} {v} vs E2 unknown', same(la.boot(b[v] - a['unknown'], z0, b['family'], 1), e2b[name]['contrasts'][f'{v}_minus_e2_unknown']))
    # E5
    e5 = read(O / 'e5/s12093021/results.json'); c('E5 bit-identical', e5['bit_identical_parameters'] and e5['bit_identical_scores'] and e5['max_abs_score_diff_reps'] == 0.0)
    rep = dict(status='passed' if not fail else 'failed', checks=n, failures=fail[:40],
               scope='interval replay for E1, E2, E2b, E3, E4 from saved arrays; second-metric re-scoring of saved scores for E1, E2 and E4; E3 and E2b model outputs were not saved, so their per-query arrays are taken as given; E5 flags checked')
    if not fail:
        dest.write_text(json.dumps(rep, indent=2), encoding='utf-8')
    print(rep['status'], n, 'checks', fail[:8])


if __name__ == '__main__':
    main()
