"""Confirmatory test of group-shrunk EDLAE on CulinaryDB (docs/GCRE_CONFIRM_CULINARYDB_2026-11-16/PROTOCOL.md)."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import time
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import gcre_linear_axis as la
import gcre_linear_upgrades as lu
import gcre_set_extensions as se
from gcre_ridge_standardised import ndcg20

ROOT = la.ROOT; base = lu.base; nd = lu.nd; sha = base.sha
PROTOCOL = 'docs/GCRE_CONFIRM_CULINARYDB_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_confirm_culinarydb.py', 'setup/gcre_linear_upgrades.py', 'setup/gcre_linear_axis.py', 'setup/gcre_set_extensions.py',
           'code/set_transformer_baseline.py', PROTOCOL]
ZIP = Path(r'datasets/culinarydb/CulinaryDB.zip'); ZIP_SHA = 'ca8bd2e94e31990f7c5c0989ee9409a7959b05bc3daf9acabba93f2f8ef52b4e'
FOODCOM = Path(r'datasets/foodcom/foodcom.zip'); YUMMLY = la.YUMMLY
OUT = ROOT / 'output/gcre_confirm_culinarydb_20261116'
CONFIRM = 12093071; DESCRIPTIVE = [12093072, 12093073, 12093074, 12093075]
FUSION_W = [(1, 0), (.75, .25), (.5, .5), (.25, .75), (0, 1)]
norm = lambda s: ' '.join(str(s).lower().strip().split())
write = lambda p, v: p.write_text(json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False, default=float), encoding='utf-8')


def load():
    assert sha(ZIP) == ZIP_SHA
    with zipfile.ZipFile(ZIP) as z:
        rec = pd.read_csv(z.open('01_Recipe_Details.csv')); ing = pd.read_csv(z.open('04_Recipe-Ingredients_Aliases.csv'))
    counts = dict(raw=len(rec))
    rec = rec[rec['Source'] != 'TARLA_DALAL']; counts['after_source_exclusion'] = len(rec)
    ing = ing[ing['Recipe ID'].isin(rec['Recipe ID'])]
    items = ing.dropna(subset=['Aliased Ingredient Name']).groupby('Recipe ID')['Aliased Ingredient Name'].apply(lambda s: sorted({norm(v) for v in s if norm(v)}))
    raw = ing.dropna(subset=['Original Ingredient Name']).groupby('Recipe ID')['Original Ingredient Name'].apply(lambda s: frozenset(norm(v) for v in s if norm(v)))
    rec = rec[rec['Recipe ID'].map(lambda r: len(items.get(r, [])) >= 4)]; counts['after_min4'] = len(rec)
    with zipfile.ZipFile(FOODCOM) as z, z.open('RAW_recipes.csv') as f:
        fc = pd.read_csv(f, usecols=['name', 'ingredients'])
    fc_titles = {norm(t) for t in fc['name'].dropna()}
    other_sets = {frozenset(norm(i) for i in ast.literal_eval(s)) for s in fc['ingredients']}
    other_sets |= {frozenset(norm(i) for i in r['ingredients']) for r in json.loads(YUMMLY.read_text(encoding='utf-8'))}
    t_dup = rec['Title'].map(lambda t: norm(t) in fc_titles); counts['removed_title_match_foodcom'] = int(t_dup.sum())
    rec = rec[~t_dup]
    s_dup = rec['Recipe ID'].map(lambda r: raw.get(r, frozenset()) in other_sets); counts['removed_ingredient_set_match'] = int(s_dup.sum())
    rec = rec[~s_dup]
    cc = Counter(rec['Cuisine']); kept = sorted(c for c, n in cc.items() if n >= 500)
    rec = rec[rec['Cuisine'].isin(kept)]; counts['final'] = len(rec); counts['cuisine_counts_before_cut'] = dict(cc)
    its = [items[r] for r in rec['Recipe ID']]
    fam = np.array([hashlib.sha256('|'.join(i).encode()).hexdigest()[:16] for i in its])
    return its, fam, np.array([kept.index(c) for c in rec['Cuisine']]), kept, counts


def rr(scores, q):
    eligible = q == 0; order = np.argsort(-np.where(eligible, scores, -np.inf), axis=1, kind='stable')
    rank = np.empty_like(order); np.put_along_axis(rank, order, np.broadcast_to(np.arange(1, q.shape[1] + 1), q.shape), axis=1)
    return np.where(eligible, 1 / (60 + rank), 0)


def holm(ps):
    order = sorted(ps.items(), key=lambda kv: kv[1]); m = len(order); prev = 0; out = {}
    for i, (k, p) in enumerate(order):
        adj = max(prev, min(1.0, (m - i) * p)); prev = adj; out[k] = adj
    return out


def one(items, fam, groups, names, seed, out, confirm):
    rec, arrays, (tq, tt, systems) = la.one_seed(items, fam, groups, names, seed, False)
    x, parts, vocab, ok, counts = la.matrix(items, fam, groups, names, seed); G = len(names); tr, va, te = parts
    vq, vt = base.queries(x[va], seed + 1000); gt, gv, ge = groups[tr], groups[va], groups[te]; fe = fam[te]
    X = torch.from_numpy(x[tr]); Gall = X.T @ X; Gs = {k: X[torch.from_numpy(gt == k)].T @ X[torch.from_numpy(gt == k)] for k in range(G)}
    lam0 = rec['pooled_lambda']; pool = base.ease_B(X.clone(), lam0)
    ctrl = {k: (pool if rec['selections'][names[k]]['mu'] is None else base.ease_region_shrunk_B(X[torch.from_numpy(gt == k)], pool, lam0, rec['selections'][names[k]]['mu'])) for k in range(G)}
    Lc_v, Lc_t = lu.apply(ctrl, vq, gv), lu.apply(ctrl, tq, ge); assert np.allclose(Lc_t, systems['conditioned_shrunk'], atol=1e-8)
    mval = lambda sc: lu.macro_val(sc, vq, vt, gv, G)
    lam, p = max(((l_, p_) for l_ in la.LAMS for p_ in lu.PS), key=lambda lp: mval(vq @ lu.solve(Gall, *lp).numpy()))
    p0 = lu.solve(Gall, lam, p); new = lu.group_select(Gs, p0, lam, p, vq, vt, gv, G)
    Ln_v, Ln_t = lu.apply(new, vq, gv), lu.apply(new, tq, ge)
    xf = x.astype(np.float32); cond = se.Cond(xf[tr], gt, G); S = {}
    for kind in ('id', 'blind'):
        mods = [se.fit(kind, xf[tr], gt, cond, vq.astype(np.float32), vt.astype(np.float32), gv, gv, i, seed, out / f'set_{kind}_{i}', G) for i in (901, 902)]
        S[kind] = (np.mean([se.predict(m, kind, vq.astype(np.float32), gv, cond) for m in mods], axis=0),
                   np.mean([se.predict(m, kind, tq.astype(np.float32), ge, cond) for m in mods], axis=0))
    def fuse(Lv, Lt):
        rv, rs = rr(Lv, vq), rr(S['id'][0], vq); w = max(FUSION_W, key=lambda w_: mval(w_[0] * rv + w_[1] * rs))
        return w[0] * rr(Lt, tq) + w[1] * rr(S['id'][1], tq), w
    Fc, wc = fuse(Lc_v, Lc_t); Fn, wn = fuse(Ln_v, Ln_t)
    met = dict(L_ctrl=nd(Lc_t, tq, tt), L_new=nd(Ln_t, tq, tt), F_ctrl=nd(Fc, tq, tt), F_new=nd(Fn, tq, tt),
               SET=nd(S['id'][1], tq, tt), SET_blind=nd(S['blind'][1], tq, tt), L_blind=arrays['blind_pooled|ndcg@20'])
    draws = 10000 if confirm else 2000
    c = dict(K1_Fnew_minus_Fctrl=la.boot(met['F_new'] - met['F_ctrl'], ge, fe, G, draws=draws, pvalue=confirm),
             K2_Lnew_minus_Lctrl=la.boot(met['L_new'] - met['L_ctrl'], ge, fe, G, draws=draws, pvalue=confirm),
             set_cond_minus_blind=la.boot(met['SET'] - met['SET_blind'], ge, fe, G),
             linear_cond_minus_blind=la.boot(met['L_ctrl'] - met['L_blind'], ge, fe, G))
    res = dict(seed=seed, confirmatory=confirm, groups=names, vocabulary=len(vocab), split_sizes=[int(len(p_)) for p_ in parts], selected=dict(edlae=(lam, p), ease_lambda=lam0,
               fusion_ctrl=wc, fusion_new=wn), macro={k: la.macro_g(v, ge, G) for k, v in met.items()}, contrasts=c,
               K1_by_cuisine={names[k]: float((met['F_new'] - met['F_ctrl'])[ge == k].mean()) for k in range(G)})
    if confirm:
        adj = holm({k: c[k]['p_two_sided'] for k in ('K1_Fnew_minus_Fctrl', 'K2_Lnew_minus_Lctrl')})
        for k, v in adj.items():
            c[k]['holm_p'] = v; c[k]['holm_reject_at_0.01'] = bool(v < .01)
        k1 = c['K1_Fnew_minus_Fctrl']
        res['gate'] = dict(point_gain_ge_0_003=k1['delta'] >= .003, holm_reject=k1['holm_reject_at_0.01'],
                           worst_cuisine_ge_minus_0_005=min(res['K1_by_cuisine'].values()) >= -.005)
        res['gate']['passed'] = all(res['gate'].values())
    np.savez_compressed(out / 'arrays.npz', group=ge, family=fe, **met)
    np.savez_compressed(out / 'scores.npz', query=tq, target=tt, F_new=Fn.astype(np.float32), F_ctrl=Fc.astype(np.float32),
                        L_new=Ln_t.astype(np.float32), L_ctrl=Lc_t.astype(np.float32))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
    if a.verify:
        return verify()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    items, fam, groups, names, counts = load(); OUT.mkdir(parents=True)
    rc = dict(status='running', cohort=counts, cuisines=names, recipes=len(items), zip_sha256=ZIP_SHA, source_hashes={p: sha(ROOT / p) for p in SOURCES},
              gpu=torch.cuda.get_device_name(0)); write(OUT / 'receipt.json', rc); t0 = time.perf_counter()
    print('COHORT', json.dumps(counts)[:800], names, flush=True)
    try:
        torch.set_num_threads(8); torch.use_deterministic_algorithms(True, warn_only=True); recs = []
        for seed in [CONFIRM] + DESCRIPTIVE:
            d = OUT / f's{seed}'; d.mkdir(); r = one(items, fam, groups, names, seed, d, seed == CONFIRM); write(d / 'results.json', r); recs.append(r)
            print('SEED', seed, {k: round(v, 4) for k, v in r['macro'].items()}, {k: (round(v['delta'], 4), [round(z, 4) for z in v['ci99']], v.get('holm_p')) for k, v in r['contrasts'].items()},
                  r.get('gate'), flush=True)
        summ = dict(confirmatory=recs[0]['contrasts'], gate=recs[0]['gate'], macro_confirmatory=recs[0]['macro'],
                    descriptive={k: dict(mean=float(np.mean([r['contrasts'][k]['delta'] for r in recs[1:]])), above=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in recs[1:])),
                                         below=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in recs[1:]))) for k in recs[0]['contrasts']})
        write(OUT / 'summary.json', summ)
        for rel, h in rc['source_hashes'].items():
            assert sha(ROOT / rel) == h
        rc['status'] = 'complete'
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; write(OUT / 'receipt.json', rc)
    print(json.dumps(summ, indent=1)[:3000])


def verify():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    rc = json.loads((OUT / 'receipt.json').read_text(encoding='utf-8')); assert rc['status'] == 'complete' and sha(ZIP) == ZIP_SHA; n = 2; G = len(rc['cuisines'])
    for seed in [CONFIRM] + DESCRIPTIVE:
        d = OUT / f's{seed}'; r = json.loads((d / 'results.json').read_text(encoding='utf-8')); confirm = seed == CONFIRM
        with np.load(d / 'arrays.npz') as z, np.load(d / 'scores.npz') as s:
            for k in ('F_new', 'F_ctrl', 'L_new', 'L_ctrl'):
                assert np.allclose(ndcg20(s[k], s['query'], s['target']), z[k], atol=1e-5); n += 1
            for k, (a_, b_) in dict(K1_Fnew_minus_Fctrl=('F_new', 'F_ctrl'), K2_Lnew_minus_Lctrl=('L_new', 'L_ctrl')).items():
                rep = la.boot(z[a_] - z[b_], z['group'], z['family'], G, draws=10000 if confirm else 2000, pvalue=confirm)
                assert abs(rep['delta'] - r['contrasts'][k]['delta']) < 1e-12 and np.allclose(rep['ci99'], r['contrasts'][k]['ci99'], atol=1e-12); n += 1
        if confirm:
            adj = holm({k: r['contrasts'][k]['p_two_sided'] for k in ('K1_Fnew_minus_Fctrl', 'K2_Lnew_minus_Lctrl')})
            assert all(abs(adj[k] - r['contrasts'][k]['holm_p']) < 1e-15 for k in adj); n += 1
    write(dest, dict(status='passed', checks=n, scope='second-metric replay of fused and linear scores, interval and Holm replay'))
    print('verification passed', n)


if __name__ == '__main__':
    main()
