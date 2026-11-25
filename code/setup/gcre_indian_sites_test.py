"""Held-out Indian regional sites: the test (docs/GCRE_INDIAN_HELDOUT_SITES_2026-11-17/TEST_PROTOCOL.md). Scored once."""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import pyarrow.parquet as pq
import torch
import gcre_set_extensions as se
import gcre_partition_data as pdata
import gcre_linear_upgrades as lu
import gcre_linear_axis as la
import gcre_dlae_followup as df
from set_transformer_baseline import SetCompletion
from gcre_confirm_culinarydb import rr, FUSION_W, holm

ROOT = se.ROOT; base = se.base; DEV = se.DEV; nd = lu.nd; O = ROOT / 'output'
D = 'docs/GCRE_INDIAN_HELDOUT_SITES_2026-11-17/'
SOURCES = ['setup/gcre_indian_sites_test.py', 'setup/gcre_indian_sites_acquire.py', 'code/gcre_ingredient_canon.py', 'setup/gcre_dlae_followup.py', 'setup/gcre_linear_upgrades.py',
           'setup/gcre_linear_axis.py', 'setup/gcre_set_extensions.py', 'setup/gcre_confirm_culinarydb.py', 'code/set_transformer_baseline.py',
           D + 'ACQUISITION_PROTOCOL.md', D + 'ACQUISITION_NOTE.md', D + 'TEST_PROTOCOL.md']
COHORT = O / 'gcre_indian_sites_20261117/cohort.parquet'; COHORT_SHA = '06d6721b029014a11588804d81324125a173ca0ca1e75b11976de75a54720328'
OUT = O / 'gcre_indian_sites_20261117/test'
CONFIRM = 12093021; QUERY_SEED = 12093081
PAIRS = {'C1_Fnew_minus_Fblind': ('F_new', 'F_blind'), 'K1_Fnew_minus_Fctrl': ('F_new', 'F_ctrl'), 'Lcond_minus_Lblind': ('L_cond', 'L_blind'), 'SETcond_minus_SETblind': ('SET_cond', 'SET_blind'),
         'Lcond_minus_Lctrl': ('L_cond', 'L_ctrl'), 'Fnew_minus_Lcond': ('F_new', 'L_cond'), 'Fnew_minus_SETcond': ('F_new', 'SET_cond')}
TESTED = ('C1_Fnew_minus_Fblind', 'K1_Fnew_minus_Fctrl')


def load_set(seed, name, m, cond):
    mods = []
    for i in (901, 902):
        mm = SetCompletion(m, 10, cond).to(DEV); mm.load_state_dict(torch.load(O / f'gcre_set_transformer_20261115/s{seed}/{name}_{i}.pt', map_location=DEV)); mods.append(mm)
    return mods


def one(seed, cohort, out):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); gv, ge = g[val], g[test]; m = x.shape[1]
    _, _, _, _, vocab, _ = pdata.prepare(seed); index = {v: i for i, v in enumerate(vocab)}; assert len(vocab) == m
    mval = lambda sc: base.macro(nd(sc, vq, vt), gv)
    X = torch.from_numpy(x[train].astype(np.float64)); gt = g[train]

    def selfn(fn, k):
        if k is None:
            return lu.macro_val(fn(vq, gv), vq, vt, gv, 10)
        i = np.flatnonzero(gv == k); return float(nd(fn(vq[i], gv[i]), vq[i], vt[i]).mean())
    pool, chosen, best = df.dlae_fit(X, gt, 10, selfn)
    lam0 = max(la.LAMS, key=lambda l_: mval(vq @ base.ease_B(X.clone(), l_).numpy())); p0 = base.ease_B(X.clone(), lam0)
    Gs = {k: X[torch.from_numpy(gt == k)].T @ X[torch.from_numpy(gt == k)] for k in range(10)}
    ease = lu.group_select(Gs, p0, lam0, 0.0, vq, vt, gv, 10)
    lin = {'L_cond': chosen, 'L_ctrl': ease, 'L_blind': {k: pool for k in range(10)}}
    sets = {'SET_cond': (load_set(seed, 'conditioned', m, True), 'id'), 'SET_blind': (load_set(seed, 'blind', m, False), 'blind')}
    sscore = lambda name, q, gg: np.mean([se.predict(mm, sets[name][1], q.astype(np.float32), gg, None) for mm in sets[name][0]], axis=0)
    # integrity: reproduce saved per-query arrays on the partition's own test rows
    with np.load(O / f'gcre_dlae_followup_20261116/A/A_seed{seed}.npz') as z:
        assert np.array_equal(z['family'], fam[test]) and np.allclose(nd(lu.apply(chosen, tq, ge), tq, tt), z['l3b'], atol=1e-9), 'EDLAE does not reproduce'
    with np.load(O / f'gcre_set_transformer_20261115/s{seed}/test_arrays.npz') as z:
        assert np.allclose(nd(sscore('SET_cond', tq, ge), tq, tt), z['set_conditioned|ndcg@20'], atol=1e-5), 'conditioned set model does not reproduce'
        assert np.allclose(nd(sscore('SET_blind', tq, ge), tq, tt), z['set_blind|ndcg@20'], atol=1e-5), 'blind set model does not reproduce'
    Lv = {k: lu.apply(v, vq, gv) for k, v in lin.items()}; Sv = {k: sscore(k, vq, gv) for k in sets}
    wsel = lambda lk, sk: max(FUSION_W, key=lambda w: mval(w[0] * rr(Lv[lk], vq) + w[1] * rr(Sv[sk], vq)))
    W = {'F_new': wsel('L_cond', 'SET_cond'), 'F_ctrl': wsel('L_ctrl', 'SET_cond'), 'F_blind': wsel('L_blind', 'SET_blind')}
    # the new cohort, encoded in this partition's vocabulary
    xn = np.zeros((len(cohort), m), np.float32)
    for j, r in enumerate(cohort):
        xn[j, [index['ingredient::' + i] for i in r['ingredients'] if 'ingredient::' + i in index]] = 1
    keep = xn.sum(1) >= 4; lab = np.array([base.GROUPS.index(r['label']) for r in cohort]); famn = np.array([r['family'] for r in cohort]); site = np.array([r['site'] for r in cohort])
    counts = {base.GROUPS[k]: int((keep & (lab == k)).sum()) for k in np.unique(lab)}
    scored = sorted(k for k in np.unique(lab) if counts[base.GROUPS[k]] >= 30); use = keep & np.isin(lab, scored)
    xs, gs, fs = xn[use], lab[use], famn[use]; q, t = base.queries(xs, QUERY_SEED); remap = np.array([scored.index(k) for k in gs]); Gn = len(scored)
    Lt = {k: lu.apply(v, q, gs) for k, v in lin.items()}; St = {k: sscore(k, q, gs) for k in sets}
    fuse = lambda name, lk, sk: W[name][0] * rr(Lt[lk], q) + W[name][1] * rr(St[sk], q)
    sc = dict(Lt) | St | {'F_new': fuse('F_new', 'L_cond', 'SET_cond'), 'F_ctrl': fuse('F_ctrl', 'L_ctrl', 'SET_cond'), 'F_blind': fuse('F_blind', 'L_blind', 'SET_blind')}
    met = {k: nd(v, q, t) for k, v in sc.items()}; confirm = seed == CONFIRM
    c = {}
    for name, (u, v) in PAIRS.items():
        tested = confirm and name in TESTED
        c[name] = la.boot(met[u] - met[v], remap, fs, Gn, draws=10000 if tested else 2000, pvalue=tested)
        c[name]['by_label'] = {base.GROUPS[k]: float((met[u] - met[v])[gs == k].mean()) for k in scored}
    res = dict(seed=seed, confirmatory=confirm, vocabulary=m, cohort_rows=len(cohort), dropped_under_4_in_vocabulary=int((~keep).sum()), counts_after_vocabulary=counts,
               scored_labels=[base.GROUPS[k] for k in scored], n_scored=int(use.sum()), families=int(len(set(fs))), edlae_selected=best, ease_lambda=lam0, fusion_weights=W,
               macro={k: la.macro_g(v, remap, Gn) for k, v in met.items()}, by_label={k: {base.GROUPS[j]: float(v[gs == j].mean()) for j in scored} for k, v in met.items()}, contrasts=c)
    if confirm:
        adj = holm({k: c[k]['p_two_sided'] for k in TESTED}); res['gates'] = {}
        for k in TESTED:
            c[k]['holm_p'] = adj[k]; big = [v for lbl, v in c[k]['by_label'].items() if counts[lbl] >= 100]
            gate = dict(point_gain_ge_0_003=c[k]['delta'] >= .003, holm_p_below_0_01=adj[k] < .01, no_large_label_below_minus_0_005=min(big) >= -.005 if big else True)
            gate['passed'] = all(gate.values()); lo, hi = c[k]['ci99']
            gate['reading'] = ('confirmed' if gate['passed'] else 'worse on this cohort' if hi < 0 else 'gain absent at a useful size' if hi < .003 else
                               'inconclusive' if lo <= 0 else 'positive but gate not met')
            res['gates'][k] = gate
    np.savez_compressed(out / 'arrays.npz', group=gs, family=fs, site=site[use], **met)
    np.savez_compressed(out / 'scores.npz', query=q, target=t, **{k: sc[k].astype(np.float32) for k in ('F_new', 'F_ctrl', 'F_blind')})
    del sets; torch.cuda.empty_cache()
    return res


def verify():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0; rc = json.loads((OUT / 'receipt.json').read_text()); assert rc['status'] == 'complete'
    for rel, h in rc['source_hashes'].items():
        assert base.sha(ROOT / rel) == h, rel; n += 1
    assert base.sha(COHORT) == COHORT_SHA; n += 1
    for s in pdata.SEEDS:
        r = json.loads((OUT / f's{s}/results.json').read_text())
        with np.load(OUT / f's{s}/arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        with np.load(OUT / f's{s}/scores.npz') as z:
            for k in ('F_new', 'F_ctrl', 'F_blind'):
                assert np.allclose(nd(z[k].astype(np.float64), z['query'], z['target']), a[k], atol=1e-6), (s, k); n += 1      # re-score the saved fused scores
        scored = [base.GROUPS.index(l) for l in r['scored_labels']]; remap = np.array([scored.index(k) for k in a['group']]); Gn = len(scored)
        for k, v in r['macro'].items():
            assert abs(la.macro_g(a[k], remap, Gn) - v) < 1e-12; n += 1
        for name, (u, v) in PAIRS.items():
            ref = r['contrasts'][name]; tested = r['confirmatory'] and name in TESTED
            rep = la.boot(a[u] - a[v], remap, a['family'], Gn, draws=10000 if tested else 2000, pvalue=tested)
            assert abs(rep['delta'] - ref['delta']) < 1e-12 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-12); n += 1
            if tested:
                assert rep['p_two_sided'] == ref['p_two_sided']; n += 1
        if r['confirmatory']:
            adj = holm({k: r['contrasts'][k]['p_two_sided'] for k in TESTED})
            for k in TESTED:
                assert abs(adj[k] - r['contrasts'][k]['holm_p']) < 1e-15; n += 1
    dest.write_text(json.dumps(dict(status='passed', checks=n, scope='source and cohort hashes; fused scores re-scored; macros, intervals, p-values and Holm adjustment replayed from '
                                    'saved per-query arrays; models not refitted or reloaded'), indent=2)); print('verification passed', n)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
    if a.verify:
        return verify()
    for p in SOURCES:
        if not (ROOT / p).is_file():
            raise SystemExit('Missing ' + p)
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    assert base.sha(COHORT) == COHORT_SHA; cohort = pq.read_table(COHORT).to_pylist()
    OUT.mkdir(parents=True); torch.set_num_threads(8)
    rc = dict(status='running', cohort_sha256=COHORT_SHA, source_hashes={p: base.sha(ROOT / p) for p in SOURCES}); se.save(OUT / 'receipt.json', rc); t0 = time.perf_counter(); rs = []
    try:
        for s in pdata.SEEDS:
            d = OUT / f's{s}'; d.mkdir(); r = one(s, cohort, d); se.save(d / 'results.json', r); rs.append(r)
            print('SEED', s, r['n_scored'], r['counts_after_vocabulary'], {k: round(v, 4) for k, v in r['macro'].items()},
                  {k: (round(v['delta'], 4), [round(z, 4) for z in v['ci99']], v.get('holm_p')) for k, v in r['contrasts'].items()}, r.get('gates'), r['fusion_weights'], flush=True)
        summ = dict(confirmatory=dict(macro=rs[0]['macro'], contrasts=rs[0]['contrasts'], gates=rs[0]['gates'], n_scored=rs[0]['n_scored'], counts=rs[0]['counts_after_vocabulary']),
                    descriptive_other_partitions={k: dict(deltas=[r['contrasts'][k]['delta'] for r in rs[1:]], above=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in rs[1:])),
                                                         below=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in rs[1:]))) for k in TESTED})
        se.save(OUT / 'summary.json', summ)
        for rel, h in rc['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        rc['status'] = 'complete'; print(json.dumps(summ['confirmatory']['gates'], indent=1))
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; se.save(OUT / 'receipt.json', rc)


if __name__ == '__main__':
    main()
