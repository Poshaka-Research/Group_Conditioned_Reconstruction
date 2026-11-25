"""GCRE-2 on the 14 regions, Yummly and Food.com (docs/GCRE2_AXES_2026-11-16/PROTOCOL.md). Saved set-model checkpoints; no neural refit."""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import torch
import gcre_linear_axis as la
import gcre_linear_upgrades as lu
import gcre_set_extensions as se
from set_transformer_baseline import SetCompletion
from gcre_confirm_culinarydb import rr, FUSION_W

ROOT = la.ROOT; base = lu.base; nd = lu.nd; DEV = se.DEV; O = ROOT / 'output'
PROTOCOL = 'docs/GCRE2_AXES_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre2_axes.py', 'setup/gcre_linear_upgrades.py', 'setup/gcre_linear_axis.py', 'setup/gcre_set_extensions.py', 'setup/gcre_confirm_culinarydb.py', PROTOCOL]
OUT = O / 'gcre2_axes_20261116'
SEEDS = {'region14': [12093021, 12093022, 12093023, 12093024, 12093025], 'yummly': [12093032, 12093033, 12093034, 12093035], 'foodcom': [12093042, 12093043, 12093044, 12093045]}


def ckpts(axis, seed):
    if axis == 'foodcom':
        d = O / f'gcre_foodcom_external_20261116/s{seed}'; return [d / f'set_id_{i}.pt' for i in (901, 902)], d / 'arrays.npz', 'set_id', 'conditioned_shrunk|ndcg@20'
    d = O / f'gcre_set_extensions_20261116/e4_{axis}/s{seed}'; return [d / f'id_{i}.pt' for i in (901, 902)], d / 'arrays.npz', 'id', 'linear_conditioned'


def one(axis, data, seed, out):
    items, fam, groups, names = data[:4]
    rec, arrays, (tq, tt, systems) = la.one_seed(items, fam, groups, names, seed, False)
    x, parts, vocab, ok, counts = la.matrix(items, fam, groups, names, seed); G = len(names); tr, va, te = parts
    vq, vt = base.queries(x[va], seed + 1000); gt, gv, ge = groups[tr], groups[va], groups[te]; fe = fam[te]
    X = torch.from_numpy(x[tr]); Gall = X.T @ X; Gs = {k: X[torch.from_numpy(gt == k)].T @ X[torch.from_numpy(gt == k)] for k in range(G)}
    lam0 = rec['pooled_lambda']; pool = base.ease_B(X.clone(), lam0)
    ctrl = {k: (pool if rec['selections'][names[k]]['mu'] is None else base.ease_region_shrunk_B(X[torch.from_numpy(gt == k)], pool, lam0, rec['selections'][names[k]]['mu'])) for k in range(G)}
    Lc_v, Lc_t = lu.apply(ctrl, vq, gv), lu.apply(ctrl, tq, ge)
    paths, arr_path, set_key, lin_key = ckpts(axis, seed)
    with np.load(arr_path) as z:
        assert np.array_equal(z['group'], ge) and np.array_equal(z['family'], fe)
        assert np.allclose(nd(Lc_t, tq, tt), z[lin_key], atol=1e-8), 'L_ctrl does not reproduce its saved array'
        saved_set = z[set_key].copy()
    mval = lambda sc: lu.macro_val(sc, vq, vt, gv, G)
    lam, p = max(((l_, p_) for l_ in la.LAMS for p_ in lu.PS), key=lambda lp: mval(vq @ lu.solve(Gall, *lp).numpy()))
    p0 = lu.solve(Gall, lam, p); new = lu.group_select(Gs, p0, lam, p, vq, vt, gv, G)
    Ln_v, Ln_t = lu.apply(new, vq, gv), lu.apply(new, tq, ge)
    mods = []
    for pth in paths:
        mm = SetCompletion(x.shape[1], G, True).to(DEV); mm.load_state_dict(torch.load(pth, map_location=DEV)); mods.append(mm)
    sc = lambda q, g_: np.mean([se.predict(mm, 'id', q.astype(np.float32), g_, None) for mm in mods], axis=0)
    S_v, S_t = sc(vq, gv), sc(tq, ge)
    assert np.allclose(nd(S_t, tq, tt), saved_set, atol=1e-5), 'set model does not reproduce its saved array'
    def fuse(Lv, Lt):
        w = max(FUSION_W, key=lambda w_: mval(w_[0] * rr(Lv, vq) + w_[1] * rr(S_v, vq))); return w[0] * rr(Lt, tq) + w[1] * rr(S_t, tq), w
    Fc, wc = fuse(Lc_v, Lc_t); Fn, wn = fuse(Ln_v, Ln_t)
    met = dict(L_ctrl=nd(Lc_t, tq, tt), L_new=nd(Ln_t, tq, tt), SET=nd(S_t, tq, tt), F_ctrl=nd(Fc, tq, tt), F_new=nd(Fn, tq, tt))
    b = lambda d_: la.boot(d_, ge, fe, G)
    c = dict(X1_Fnew_minus_Fctrl=b(met['F_new'] - met['F_ctrl']), X2_Fnew_minus_SET=b(met['F_new'] - met['SET']), X3_Fnew_minus_Lnew=b(met['F_new'] - met['L_new']),
             X4_Lnew_minus_Lctrl=b(met['L_new'] - met['L_ctrl']))
    np.savez_compressed(out / f'seed{seed}_arrays.npz', group=ge, family=fe, **met)
    return dict(axis=axis, seed=seed, groups=G, selected=dict(edlae=(lam, p), fusion_ctrl=wc, fusion_new=wn), macro={k: la.macro_g(v, ge, G) for k, v in met.items()}, contrasts=c,
                X1_by_group={names[k]: float((met['F_new'] - met['F_ctrl'])[ge == k].mean()) for k in range(G)})


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--axis', choices=list(SEEDS), required=True); a = ap.parse_args()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    out = OUT / a.axis
    if out.exists():
        raise SystemExit('Refusing overwrite')
    if a.axis == 'region14':
        data = la.load_indic('region14')
    elif a.axis == 'yummly':
        data = la.load_yummly()
    else:
        import gcre_foodcom_external as fce
        data = fce.load()
    out.mkdir(parents=True); torch.set_num_threads(8)
    rc = dict(status='running', axis=a.axis, source_hashes={p: base.sha(ROOT / p) for p in SOURCES}); se.save(out / 'receipt.json', rc); t0 = time.perf_counter(); rs = []
    try:
        for s in SEEDS[a.axis]:
            r = one(a.axis, data, s, out); rs.append(r); se.save(out / f'seed{s}.json', r)
            print('SEED', a.axis, s, {k: round(v, 4) for k, v in r['macro'].items()}, {k: (round(v['delta'], 4), [round(z, 4) for z in v['ci99']]) for k, v in r['contrasts'].items()}, r['selected'], flush=True)
        summ = dict(macro={k: float(np.mean([r['macro'][k] for r in rs])) for k in rs[0]['macro']},
                    contrasts={k: dict(mean=float(np.mean([r['contrasts'][k]['delta'] for r in rs])), above=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in rs)),
                                       below=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in rs)), n=len(rs)) for k in rs[0]['contrasts']},
                    fusion_new=[r['selected']['fusion_new'] for r in rs], fusion_ctrl=[r['selected']['fusion_ctrl'] for r in rs])
        se.save(out / 'summary.json', summ)
        for rel, h in rc['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        rc['status'] = 'complete'
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; se.save(out / 'receipt.json', rc)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
