"""Independent verifier for the CulinaryDB confirmatory test (plan task A5).

Written after `gcre_confirm_culinarydb.py --verify` stopped on a re-scoring assertion in two DESCRIPTIVE splits. Diagnosis (16 Nov 2026):
fused scores were saved as float32; for 3 of ~12,000 descriptive-split queries the rounding creates an exact tie in the top ranks,
which flips one adjacent pair when re-scored. The confirmatory split re-scores exactly. This verifier therefore:
  * confirmatory split: requires exact re-scoring (1e-5), exact interval, p-value, Holm and gate replay;
  * descriptive splits: requires exact interval replay from the float64 per-query arrays, and for re-scoring allows a mismatch ONLY for
    a query whose float32 scores contain a tie within its top 21, counts every such query, and fails if they exceed 0.1% of queries.
The original script is not edited (its hash is bound in the receipt).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import gcre_linear_axis as la
from gcre_ridge_standardised import ndcg20

ROOT = la.ROOT; OUT = ROOT / 'output/gcre_confirm_culinarydb_20261116'
CONFIRM = 12093071; SEEDS = [12093071, 12093072, 12093073, 12093074, 12093075]
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def holm(ps):
    order = sorted(ps.items(), key=lambda kv: kv[1]); m = len(order); prev = 0; out = {}
    for i, (k, p) in enumerate(order):
        adj = max(prev, min(1.0, (m - i) * p)); prev = adj; out[k] = adj
    return out


def main():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    rc = read(OUT / 'receipt.json'); n = 0; fail = []; tie_cases = []
    def c(name, ok):
        nonlocal n; n += 1
        if not ok:
            fail.append(name)
    c('receipt complete', rc['status'] == 'complete'); G = len(rc['cuisines'])
    import hashlib
    h = hashlib.sha256(Path(r'datasets/culinarydb/CulinaryDB.zip').read_bytes()).hexdigest(); c('zip hash', h == rc['zip_sha256'])
    for seed in SEEDS:
        d = OUT / f's{seed}'; r = read(d / 'results.json'); confirm = seed == CONFIRM
        with np.load(d / 'arrays.npz') as z, np.load(d / 'scores.npz') as s:
            a = {k: z[k] for k in z.files}; q, t = s['query'], s['target']
            for k in ('F_new', 'F_ctrl', 'L_new', 'L_ctrl'):
                re = ndcg20(s[k], q, t); bad = np.flatnonzero(np.abs(re - a[k]) > 1e-5)
                if confirm:
                    c(f'{seed} rescore {k} exact', len(bad) == 0)
                else:
                    ok = len(bad) <= 0.001 * len(re)
                    for i in bad:
                        top = np.sort(np.where(q[i] > 0, -np.inf, s[k][i]))[::-1][:21]; tied = bool((np.diff(top) == 0).any()); ok = ok and tied
                        tie_cases.append(dict(seed=seed, arm=k, query=int(i), float32_tie_in_top21=tied, abs_diff=float(abs(re[i] - a[k][i]))))
                    c(f'{seed} rescore {k} (float32 ties only)', ok)
            for k, v in r['macro'].items():
                c(f'{seed} macro {k}', abs(la.macro_g(a[k], a['group'], G) - v) < 1e-12)
            draws = 10000 if confirm else 2000
            for k, (x, y) in dict(K1_Fnew_minus_Fctrl=('F_new', 'F_ctrl'), K2_Lnew_minus_Lctrl=('L_new', 'L_ctrl')).items():
                rep = la.boot(a[x] - a[y], a['group'], a['family'], G, draws=draws, pvalue=confirm); ref = r['contrasts'][k]
                c(f'{seed} {k} interval', abs(rep['delta'] - ref['delta']) < 1e-12 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-12))
                if confirm:
                    c(f'{k} p-value', rep['p_two_sided'] == ref['p_two_sided'])
            for k, (x, y) in dict(set_cond_minus_blind=('SET', 'SET_blind'), linear_cond_minus_blind=('L_ctrl', 'L_blind')).items():
                rep = la.boot(a[x] - a[y], a['group'], a['family'], G); c(f'{seed} {k}', np.allclose(rep['ci99'], r['contrasts'][k]['ci99'], atol=1e-12))
            if confirm:
                keys = ('K1_Fnew_minus_Fctrl', 'K2_Lnew_minus_Lctrl'); adj = holm({k: r['contrasts'][k]['p_two_sided'] for k in keys})
                c('Holm replay', all(abs(adj[k] - r['contrasts'][k]['holm_p']) < 1e-15 for k in keys))
                d1 = a['F_new'] - a['F_ctrl']; byc = [float(d1[a['group'] == g].mean()) for g in range(G)]
                gate = dict(point_gain_ge_0_003=la.macro_g(d1, a['group'], G) >= .003, holm_reject=adj['K1_Fnew_minus_Fctrl'] < .01, worst_cuisine_ge_minus_0_005=min(byc) >= -.005)
                c('gate recomputed equals recorded', all(gate[k] == r['gate'][k] for k in gate) and r['gate']['passed'] == all(gate.values()))
                c('per-cuisine K1 replay', np.allclose(byc, list(r['K1_by_cuisine'].values()), atol=1e-12))
    rep = dict(status='passed' if not fail else 'failed', checks=n, failures=fail,
               descriptive_rescoring_float32_tie_cases=tie_cases,
               scope='confirmatory split: exact re-scoring with a second metric implementation, interval, p-value, Holm and gate replay; descriptive splits: '
                     'exact interval replay, re-scoring exact except the listed float32-tie queries',
               note='the built-in --verify of gcre_confirm_culinarydb.py stops on the float32-tie queries of two descriptive splits; see this file docstring')
    if not fail:
        dest.write_text(json.dumps(rep, indent=2), encoding='utf-8')
    print(rep['status'], n, 'checks; tie cases:', tie_cases, fail)


if __name__ == '__main__':
    main()
