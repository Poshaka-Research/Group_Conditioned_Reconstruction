"""Replay verifier for docs/GCRE_OPEN_HYPOTHESES_2026-11-17 (H1 and H2). CPU; reads saved arrays; no model is refitted."""
from __future__ import annotations
import json
import numpy as np
import gcre_linear_axis as la
import learned_fusion_experiment as run
import gcre_partition_data as pdata

ROOT = la.ROOT; O = ROOT / 'output'; base = run.screen.base; OUT = O / 'gcre_open_hypotheses_20261117'
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
same = lambda rep, ref: abs(rep['delta'] - ref['delta']) < 1e-9 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-9)
macro = lambda v, g: float(np.mean([v[g == k].mean() for k in np.unique(g)]))


def main():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0; fail = []
    def c(name, ok):
        nonlocal n; n += 1
        if not ok:
            fail.append(name)
    for part in ('h1', 'h2'):
        rc = read(OUT / part / 'receipt.json'); c(f'{part} receipt', rc['status'] == 'complete')
        for rel, h in rc['source_hashes'].items():
            c(f'{part} hash {rel}', base.sha(ROOT / rel) == h)
    r = read(OUT / 'h1/results.json'); e2 = read(O / 'gcre_set_extensions_20261116/e2/s12093021/results.json'); e2b = read(O / 'gcre_set_extensions_20261116/e2b/heldout/results.json')
    c('h1 cell count', r['cells'] == sum(r['cells_per_cuisine'].values()))
    for k, name in enumerate(base.GROUPS):
        cu = r['cuisines'][name]
        with np.load(OUT / f'h1/heldout_{k}_arrays.npz') as z:
            a = {x: z[x] for x in z.files}
        z0 = np.zeros(len(a['family']), int)
        for v in ('support_10', 'support_50', 'support_200', 'full'):
            c(f'h1 {name} {v}', same(la.boot(a[v] - a['unknown'], z0, a['family'], 1), cu['contrasts'][f'{v}_minus_unknown']))
            c(f'h1 {name} {v} mean', abs(a[v].mean() - cu['ndcg'][v]) < 1e-12)
            c(f'h1 {name} {v} e2 reference', cu['e2'][v] == e2[name]['contrasts'][f'{v}_minus_unknown']['delta'] and cu['e2b'][v] == e2b[name]['contrasts'][f'{v}_minus_unknown']['delta'])
        c(f'h1 {name} groups', cu['training_groups'] == r['cells'] - r['cells_per_cuisine'][name])
    for v, s in r['summary'].items():
        cs = [cu['contrasts'][f'{v}_minus_unknown'] for cu in r['cuisines'].values()]
        c(f'h1 summary {v}', abs(np.mean([x['delta'] for x in cs]) - s['mean']) < 1e-12 and s['above'] == sum(x['ci99'][0] > 0 for x in cs) and s['below'] == sum(x['ci99'][1] < 0 for x in cs))
    rs = []
    for seed in pdata.SEEDS:
        q = read(OUT / f'h2/seed{seed}.json'); rs.append(q)
        with np.load(OUT / f'h2/seed{seed}_arrays.npz') as z:
            a = {x: z[x] for x in z.files}
        with np.load(O / f'gcre_set_transformer_20261115/s{seed}/test_arrays.npz') as z:
            c(f'h2 {seed} blind = parent', np.array_equal(z['set_blind|ndcg@20'], a['blind'])); c(f'h2 {seed} standard = parent', np.allclose(z['set_conditioned|ndcg@20'], a['standard'], atol=1e-5))
        g, f, rare = a['group'], a['family'], a['rare']; c(f'h2 {seed} rare count', int(rare.sum()) == q['rare_slice_test'])
        c(f'h2 {seed} standard macro', abs(macro(a['standard'], g) - q['standard']['macro']) < 1e-12)
        c(f'h2 {seed} standard rare gain', abs(macro((a['standard'] - a['blind'])[rare], g[rare]) - q['standard']['rare_gain_over_blind']) < 1e-12)
        for al in ('0.1', '1.0'):
            v = q['adversarial'][al]; d = a[f'adv_{al}'] - a['standard']
            c(f'h2 {seed} {al} macro', abs(macro(a[f'adv_{al}'], g) - v['macro']) < 1e-12)
            c(f'h2 {seed} {al} contrast', same(run.bootstrap(d, g, f), v['adv_minus_standard'])); c(f'h2 {seed} {al} rare contrast', same(run.bootstrap(d[rare], g[rare], f[rare]), v['adv_minus_standard_rare']))
            c(f'h2 {seed} {al} rare gain', abs(macro((a[f'adv_{al}'] - a['blind'])[rare], g[rare]) - v['rare_gain_over_blind']) < 1e-12)
    s = read(OUT / 'h2/summary.json')
    for al in ('0.1', '1.0'):
        for k in ('macro', 'probe_accuracy', 'rare_gain_over_blind'):
            c(f'h2 summary {al} {k}', abs(np.mean([q['adversarial'][al][k] for q in rs]) - s[f'alpha_{al}'][k]) < 1e-12)
    for k in ('macro', 'probe_accuracy', 'rare_gain_over_blind'):
        c(f'h2 summary standard {k}', abs(np.mean([q['standard'][k] for q in rs]) - s['standard'][k]) < 1e-12)
    rep = dict(status='passed' if not fail else 'failed', checks=n, failures=fail, scope='hashes, parent-array identity, macros and intervals replayed from saved per-query arrays; probe accuracies not recomputed (representations were not saved)')
    if not fail:
        dest.write_text(json.dumps(rep, indent=2))
    print(rep['status'], n, fail[:8])


if __name__ == '__main__':
    main()
