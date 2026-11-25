"""GCRE-2 on the paper's five partitions, with ablations (docs/GCRE2_PARTITIONS_2026-11-16/PROTOCOL.md). No neural refit."""
from __future__ import annotations
import json
import time
import numpy as np
import torch
import gcre_set_extensions as se
import gcre_partition_data as pdata
import gcre_linear_upgrades as lu
import gcre_linear_axis as la
import gcre_dlae_followup as df
import gcre_sensitivity as sens
from set_transformer_baseline import SetCompletion
from gcre_confirm_culinarydb import rr, FUSION_W

ROOT = se.ROOT; base = se.base; DEV = se.DEV; run = se.run; nd = lu.nd; O = ROOT / 'output'
PROTOCOL = 'docs/GCRE2_PARTITIONS_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre2_partitions.py', 'setup/gcre_dlae_followup.py', 'setup/gcre_linear_upgrades.py', 'setup/gcre_set_extensions.py', 'setup/gcre_confirm_culinarydb.py',
           'code/set_transformer_baseline.py', PROTOCOL]
OUT = O / 'gcre2_partitions_20261116'


def load_set(paths, m):
    mods = []
    for p in paths:
        mm = SetCompletion(m, 10, True).to(DEV); mm.load_state_dict(torch.load(p, map_location=DEV)); mods.append(mm)
    return mods


def set_scores(mods, q, g):
    return np.mean([se.predict(mm, 'id', q.astype(np.float32), g, None) for mm in mods], axis=0)


def one(seed):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); gv, ge = g[val], g[test]; fe = fam[test]; m = x.shape[1]
    mval = lambda sc: base.macro(nd(sc, vq, vt), gv)
    X = torch.from_numpy(x[train].astype(np.float64)); gt = g[train]
    def selfn(fn, k):
        if k is None:
            return lu.macro_val(fn(vq, gv), vq, vt, gv, 10)
        i = np.flatnonzero(gv == k); return float(nd(fn(vq[i], gv[i]), vq[i], vt[i]).mean())
    pool, chosen, best = df.dlae_fit(X, gt, 10, selfn)
    with np.load(O / f'gcre_dlae_followup_20261116/A/A_seed{seed}.npz') as z:
        assert np.array_equal(z['family'], fe)
        assert np.allclose(nd(lu.apply(chosen, tq, ge), tq, tt), z['l3b'], atol=1e-9), 'EDLAE does not reproduce the follow-up'
        gcre = z['gcre'].copy(); const = z['constant'].copy()
    # target-shrunk EASE control (study-L construction)
    lam0 = max(la.LAMS, key=lambda l_: mval(vq @ base.ease_B(X.clone(), l_).numpy())); p0 = base.ease_B(X.clone(), lam0)
    Gs = {k: X[torch.from_numpy(gt == k)].T @ X[torch.from_numpy(gt == k)] for k in range(10)}
    ease = lu.group_select(Gs, p0, lam0, 0.0, vq, vt, gv, 10)
    half = load_set([O / f'gcre_set_transformer_20261115/s{seed}/conditioned_{i}.pt' for i in (901, 902)], m)
    mixed = load_set([O / f'gcre_set_extensions_20261116/e3/s{seed}/mixed_id_{i}.pt' for i in (901, 902)], m)
    with np.load(O / f'gcre_set_transformer_20261115/s{seed}/test_arrays.npz') as z:
        assert np.allclose(nd(set_scores(half, tq, ge), tq, tt), z['set_conditioned|ndcg@20'], atol=1e-5), 'set model does not reproduce its saved array'
    lin = {'edlae': chosen, 'ease': ease, 'pooled_edlae': {k: pool for k in range(10)}}
    Lv = {k: lu.apply(v, vq, gv) for k, v in lin.items()}
    Sv = {'half': set_scores(half, vq, gv), 'mixed': set_scores(mixed, vq, gv)}
    def weights(lk, sk):
        a, b = rr(Lv[lk], vq), rr(Sv[sk], vq); return max(FUSION_W, key=lambda w: mval(w[0] * a + w[1] * b))
    W = {'gcre2': weights('edlae', 'half'), 'abl_ease': weights('ease', 'half'), 'abl_pooled': weights('pooled_edlae', 'half'), 'gcre2m': weights('edlae', 'mixed')}
    res = dict(seed=seed, edlae_selected=best, ease_lambda=lam0, fusion_weights=W, fractions={}); arrays = {}
    for frac in (0.5, 0.25, 0.75):
        if frac == 0.5:
            q, t = tq, tt; keep = np.ones(len(test), bool)
        else:
            q, t, keep = sens.masks(x[test], frac, seed + 2000); q, t = q[keep], t[keep]
        gg, ff = ge[keep], fe[keep]
        Lt = {k: lu.apply(v, q, gg) for k, v in lin.items()}; St = {'half': set_scores(half, q, gg), 'mixed': set_scores(mixed, q, gg)}
        fuse = lambda name, lk, sk: W[name][0] * rr(Lt[lk], q) + W[name][1] * rr(St[sk], q)
        sc = {'gcre2': fuse('gcre2', 'edlae', 'half'), 'gcre2m': fuse('gcre2m', 'edlae', 'mixed'), 'abl_ease': fuse('abl_ease', 'ease', 'half'),
              'abl_pooled': fuse('abl_pooled', 'pooled_edlae', 'half'), 'abl_no_neural': Lt['edlae'], 'abl_no_linear': St['half'], 'set_mixed_alone': St['mixed']}
        met = {k: nd(v, q, t) for k, v in sc.items()}
        b = lambda d_: run.bootstrap(d_, gg, ff)
        c = {'P3P4_gcre2m_minus_gcre2': b(met['gcre2m'] - met['gcre2'])}
        if frac == 0.5:
            met['gcre'] = gcre; met['constant'] = const
            c.update({'P1_gcre2_minus_gcre': b(met['gcre2'] - gcre), 'gcre2_minus_constant': b(met['gcre2'] - const), 'gcre2m_minus_gcre': b(met['gcre2m'] - gcre)})
            c.update({f'P2_gcre2_minus_{k}': b(met['gcre2'] - met[k]) for k in ('abl_ease', 'abl_pooled', 'abl_no_neural', 'abl_no_linear')})
            np.savez_compressed(OUT / f'seed{seed}_scores.npz', query=q, target=t, gcre2=sc['gcre2'].astype(np.float32), gcre2m=sc['gcre2m'].astype(np.float32))
        res['fractions'][str(frac)] = dict(n=int(keep.sum()), macro={k: base.macro(v, gg) for k, v in met.items()}, contrasts=c)
        for k, v in met.items():
            arrays[f'{frac}__{k}'] = v
        arrays[f'{frac}__group'] = gg; arrays[f'{frac}__family'] = ff
    np.savez_compressed(OUT / f'seed{seed}_arrays.npz', **arrays)
    return res


def main():
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True); torch.set_num_threads(8)
    rc = dict(status='running', source_hashes={p: base.sha(ROOT / p) for p in SOURCES}); se.save(OUT / 'receipt.json', rc); t0 = time.perf_counter(); rs = []
    try:
        for s in pdata.SEEDS:
            r = one(s); rs.append(r); se.save(OUT / f'seed{s}.json', r)
            f5 = r['fractions']['0.5']
            print('SEED', s, {k: round(v, 4) for k, v in f5['macro'].items()}, {k: (round(v['delta'], 4), [round(z, 4) for z in v['ci99']]) for k, v in f5['contrasts'].items()}, r['fusion_weights'], flush=True)
        sg = json.loads((O / 'gcre_sensitivity_20261115/results.json').read_text())['summary']
        summ = dict(fractions={})
        for fr in ('0.5', '0.25', '0.75'):
            summ['fractions'][fr] = dict(macro={k: float(np.mean([r['fractions'][fr]['macro'][k] for r in rs])) for k in rs[0]['fractions'][fr]['macro']},
                                         contrasts={k: dict(mean=float(np.mean([r['fractions'][fr]['contrasts'][k]['delta'] for r in rs])),
                                                            above=int(sum(r['fractions'][fr]['contrasts'][k]['ci99'][0] > 0 for r in rs)),
                                                            below=int(sum(r['fractions'][fr]['contrasts'][k]['ci99'][1] < 0 for r in rs))) for k in rs[0]['fractions'][fr]['contrasts']},
                                         complete_gcre_level_from_sensitivity=sg[fr]['complete'])
        se.save(OUT / 'summary.json', summ)
        for rel, h in rc['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        rc['status'] = 'complete'
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; se.save(OUT / 'receipt.json', rc)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
