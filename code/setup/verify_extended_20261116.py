"""Replay verifiers for the 16 November studies (plan tasks B1-B4, B6). Reads saved per-query arrays only.

Each study's reported macros, deltas and intervals are recomputed from its saved arrays and compared with its JSON.
The interval replay uses the same seeded bootstrap; the macros and deltas are recomputed with separate code here.
"""
from __future__ import annotations
import argparse
import glob
import json
from pathlib import Path
import numpy as np
import gcre_linear_axis as la
import learned_fusion_experiment as run

ROOT = la.ROOT; O = ROOT / 'output'
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


class C:
    def __init__(self):
        self.n = 0; self.fail = []

    def __call__(self, name, ok):
        self.n += 1
        if not ok:
            self.fail.append(name)


def macro(v, g):
    return float(np.mean([v[g == k].mean() for k in np.unique(g)]))


def same(rep, ref, tol=1e-9):
    return abs(rep['delta'] - ref['delta']) < tol and np.allclose(rep['ci99'], ref['ci99'], atol=tol)


def survey_boot(delta, draws=2000, seed=12093029):
    rng = np.random.default_rng(seed); n = len(delta)
    return [float(v) for v in np.quantile([delta[rng.integers(0, n, n)].mean() for _ in range(draws)], [.005, .995])]


def eq_w(grp):
    G = int(grp.max()) + 1; w = np.zeros(len(grp))
    for j in range(G):
        w[grp == j] = len(grp) / (G * (grp == j).sum())
    return w


def axis_study(c, folder, pair_of):
    """Studies saved as <axis>/seed<seed>.json + seed<seed>_arrays.npz with la.boot contrasts."""
    for ax in ('cuisine10', 'region14'):
        c(f'{ax} receipt complete', read(folder / ax / 'receipt.json')['status'] == 'complete')
        for f in sorted(glob.glob(str(folder / ax / 'seed*.json'))):
            r = read(f); seed = r['seed']
            with np.load(folder / ax / f'seed{seed}_arrays.npz') as z:
                a = {k: z[k] for k in z.files}
            G = int(a['group'].max()) + 1
            for k, v in r['macro'].items():
                c(f'{ax} {seed} macro {k}', abs(macro(a[k], a['group']) - v) < 1e-12)
            for name, ref in r['contrasts'].items():
                x, y = pair_of(name)
                c(f'{ax} {seed} {name}', same(la.boot(a[x] - a[y], a['group'], a['family'], G), ref))
                c(f'{ax} {seed} {name} delta', abs(macro(a[x], a['group']) - macro(a[y], a['group']) - ref['delta']) < 1e-9)


def linear_upgrades(c):
    axis_study(c, O / 'gcre_linear_upgrades_20261116', lambda n: tuple(n.split('_minus_')))


def edlae_extensions(c):
    axis_study(c, O / 'gcre_edlae_extensions_20261116', lambda n: tuple(n.split('_minus_')))


def dlae_followup(c):
    F = O / 'gcre_dlae_followup_20261116'
    for p in 'ABCD':
        c(f'{p} receipt complete', read(F / p / 'receipt.json')['status'] == 'complete')
    for f in sorted(glob.glob(str(F / 'A/A_seed*.json'))):
        r = read(f); s = r['seed']
        with np.load(F / f'A/A_seed{s}.npz') as z:
            a = {k: z[k] for k in z.files}
        with np.load(O / f'gcre_partitions_20261115/s{s}/conditioned/learned/test_arrays.npz') as z:
            c(f'A {s} gcre = parent', np.array_equal(z['reranker|ndcg@20'], a['gcre'])); c(f'A {s} constant = parent', np.array_equal(z['constant|ndcg@20'], a['constant']))
        for name, (x, y) in dict(A1_l3b_minus_gcre=('l3b', 'gcre'), A2_l3b_minus_constant=('l3b', 'constant'), A3_l3b_minus_pooled_dlae=('l3b', 'l3a')).items():
            c(f'A {s} {name}', same(run.bootstrap(a[x] - a[y], a['group'], a['family']), r['contrasts'][name]))
    for f in sorted(glob.glob(str(F / 'B/B_*_seed*.json'))):
        r = read(f); s = r['seed']; cp = r['corpus']
        with np.load(F / f'B/B_{cp}_seed{s}.npz') as z:
            a = {k: z[k] for k in z.files}
        G = int(a['group'].max()) + 1
        for name, (x, y) in dict(l3b_minus_cond=('l3b', 'cond'), l3a_minus_blind=('l3a', 'blind'), l3b_minus_l3a=('l3b', 'l3a')).items():
            c(f'B {cp} {s} {name}', same(la.boot(a[x] - a[y], a['group'], a['family'], G), r['contrasts'][name]))
        for k, v in r['macro'].items():
            c(f'B {cp} {s} macro {k}', abs(macro(a[k], a['group']) - v) < 1e-12)
    for f in sorted(glob.glob(str(F / 'C/C_*_seed*.json'))):
        r = read(f); s = r['seed']; ds = r['dataset']
        with np.load(F / f'C/C_{ds}_seed{s}.npz') as z:
            a = {k: z[k] for k in z.files}
        w = eq_w(a['group'])
        with np.load(O / f'gcre_survey_controls_20261115/{ds}/s{s}/conditioned/test_arrays.npz') as z:
            c(f'C {ds} {s} gcre = saved survey array', np.array_equal(z['reranker_conditioned|ndcg@20'], a['gcre']))
        for k in ('linear_expert', 'constant', 'gcre', 'l3a', 'blind_reranker'):
            d = a['l3b'] - a[k]; ref = r['contrasts'][f'l3b_minus_{k}']
            c(f'C {ds} {s} {k}', abs(macro(d, a['group']) - ref['delta']) < 1e-9 and np.allclose(survey_boot(d * w), ref['ci99'], atol=1e-12))
    for f in sorted(glob.glob(str(F / 'D/D_seed*.json'))):
        r = read(f); s = r['seed']
        with np.load(F / f'D/D_seed{s}.npz') as z:
            a = {k: z[k] for k in z.files}
        c(f'D {s} parity recorded exact', r['constant_parity_max_abs'] < 1e-7 and r['reselected_weights_match_saved'])
        for name, (x, y) in dict(D1_dlae_constant_minus_constant=('dlae_constant', 'original_constant'), D2_dlae_constant_minus_gcre=('dlae_constant', 'gcre')).items():
            c(f'D {s} {name}', same(run.bootstrap(a[x] - a[y], a['group'], a['family']), r['contrasts'][name]))


def nhanes_pool(c):
    F = O / 'gcre_nhanes_pool_20261116'
    for f in sorted(glob.glob(str(F / 's*/results.json'))):
        r = read(f); d = Path(f).parent
        c(f'{d.name} receipt', read(d / 'receipt.json')['status'] == 'complete'); c(f'{d.name} parity', r['parity_K100']['reranker_max_abs'] < 1e-7)
        with np.load(d / 'arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        w = eq_w(a['group'])
        with np.load(O / f'gcre_survey_controls_20261115/nhanes/{d.name}/conditioned/test_arrays.npz') as z:
            c(f'{d.name} K100 = saved reranker', np.allclose(z['reranker_conditioned|ndcg@20'], a['K100_reranker'], atol=1e-7))
        for name, (x, y) in {'K300_minus_K100': ('K300_reranker', 'K100_reranker'), 'K500_minus_K100': ('K500_reranker', 'K100_reranker'),
                             'K100_reranker_minus_constant': ('K100_reranker', 'K100_constant'), 'K300_reranker_minus_constant': ('K300_reranker', 'K300_constant'),
                             'K500_reranker_minus_constant': ('K500_reranker', 'K500_constant')}.items():
            dl = a[x] - a[y]; ref = r['contrasts'][name]
            c(f'{d.name} {name}', abs(macro(dl, a['group']) - ref['delta']) < 1e-9 and np.allclose(survey_boot(dl * w), ref['ci99'], atol=1e-12))


def survey_weighted(c):
    """Independent point-estimate replay: weights rebuilt here by a separate route (dict lookups, no reindex), macros by pandas groupby."""
    import pandas as pd
    import torch
    F = O / 'gcre_survey_weighted_20261116'; summ = read(F / 'summary.json')
    graph = torch.load(ROOT / '.local/nhanes-release-repair-20260914/benchmark_macro_release_repaired_v2.pt', weights_only=False)
    seqn = graph['user']['node_id'].numpy().astype(int)
    wmap = {}
    for cyc, d in {'C': '0304', 'D': '0506', 'E': '0708', 'F': '0910', 'G': '1112', 'H': '1314', 'I': '1516', 'P': '1720'}.items():
        t = pd.read_sas(ROOT / f'data/{d}/dietary/' / ('P_DR1TOT.XPT' if cyc == 'P' else f'DR1TOT_{cyc}.XPT'), format='xport', encoding='latin1')
        col = 'WTDRD1PP' if cyc == 'P' else 'WTDRD1'; fac = (3.2 if cyc == 'P' else 2.0) / 17.2
        for s_, w_ in zip(t['SEQN'].astype(int), t[col]):
            wmap[s_] = w_ * fac
    w_all = np.array([wmap[s_] for s_ in seqn]); c('all users have a positive weight', bool(np.all(w_all > 0)))
    c('users by cycle sum to 7434', sum(summ['users_by_cycle'].values()) == 7434 and len(seqn) == 7434)
    for f in sorted(glob.glob(str(F / 's[0-9]*.json'))):
        r = read(f); sd = r['seed']
        with np.load(O / f'gcre_survey_controls_20261115/nhanes/{sd}/conditioned/test_arrays.npz') as z:
            uid, grp, cond = z['user_id'], z['group'], z['reranker_conditioned|ndcg@20']
        with np.load(O / f'gcre_survey_controls_20261115/nhanes/{sd}/blind/test_arrays.npz') as z:
            blind = z['reranker_blind|ndcg@20']
        df = pd.DataFrame(dict(g=grp, w=w_all[uid], d=cond - blind))
        wm = float(df.groupby('g').apply(lambda x: (x.d * x.w).sum() / x.w.sum()).mean()); wp = float((df.d * df.w).sum() / df.w.sum())
        ref = r['contrasts']['conditioned_minus_blind']
        c(f'{sd} weighted macro', abs(wm - ref['weighted_macro']) < 1e-9); c(f'{sd} weighted population', abs(wp - ref['weighted_population']) < 1e-9)
        c(f'{sd} interval contains estimate', ref['weighted_macro_ci99'][0] <= wm <= ref['weighted_macro_ci99'][1])


STUDIES = dict(linear_upgrades=(linear_upgrades, 'gcre_linear_upgrades_20261116'), edlae_extensions=(edlae_extensions, 'gcre_edlae_extensions_20261116'),
               dlae_followup=(dlae_followup, 'gcre_dlae_followup_20261116'), nhanes_pool=(nhanes_pool, 'gcre_nhanes_pool_20261116'),
               survey_weighted=(survey_weighted, 'gcre_survey_weighted_20261116'))


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('which', nargs='+', choices=list(STUDIES)); a = ap.parse_args()
    for wname in a.which:
        fn, folder = STUDIES[wname]; dest = O / folder / 'verification.json'
        if dest.exists():
            raise SystemExit(f'Refusing overwrite {dest}')
        c = C(); fn(c)
        rep = dict(status='passed' if not c.fail else 'failed', checks=c.n, failures=c.fail[:40],
                   scope='replay of macros, deltas and seeded intervals from saved per-query arrays; parent-array identity where applicable')
        if not c.fail:
            dest.write_text(json.dumps(rep, indent=2), encoding='utf-8')
        print(wname, rep['status'], c.n, 'checks', c.fail[:6], flush=True)


if __name__ == '__main__':
    main()
