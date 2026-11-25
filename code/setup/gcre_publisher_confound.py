"""Publisher confound at the linear stage (docs/GCRE_PUBLISHER_CONFOUND_2026-11-16/PROTOCOL.md)."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import indic_completion as base
import gcre_linear_axis as la
from gcre_refresh_families import merge_duplicate_families
from gcre_ridge_standardised import ndcg20

ROOT = la.ROOT
PROTOCOL = 'docs/GCRE_PUBLISHER_CONFOUND_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_publisher_confound.py', 'setup/gcre_linear_axis.py', 'setup/indic_completion.py', PROTOCOL]
AXIS_OUT = ROOT / 'output/gcre_axis_external_20261115/cuisine10'
SEEDS = [12093021, 12093022, 12093023, 12093024, 12093025]
PUBLISHERS_B = ['pachakam', 'TarlaDalal_Dataset', 'archanaskitchen']
MIN_GROUP = 100


def load():
    corpus = la.SNAP / 'data/corpus/recipes_structured.parquet'; kg = la.SNAP / 'data/kg/kg_edges.parquet'
    cols = ['recipe_id', 'Cuisine_orig', 'SourceSite', 'is_recipe', 'is_reference_derived', 'region_inferred', 'ingredient_src', 'dup_family_id']
    rows = pq.read_table(corpus, columns=cols).to_pylist()
    rows = [r for r in rows if r['Cuisine_orig'] in base.GROUPS and r['is_recipe'] is True and r['is_reference_derived'] is not True
            and r['region_inferred'] is not True and r['ingredient_src'] != 'title_evidence']
    wanted = {'recipe::' + str(r['recipe_id']) for r in rows}; ing = defaultdict(set)
    e = pq.read_table(kg, columns=['head', 'tail'], filters=[('rel', '=', 'has_ingredient')])
    for h, t in zip(e['head'].to_pylist(), e['tail'].to_pylist()):
        if h in wanted:
            ing[h].add(t)
    rows = [r for r in rows if len(ing['recipe::' + str(r['recipe_id'])]) >= 4]
    items = [sorted(ing['recipe::' + str(r['recipe_id'])]) for r in rows]
    fam = base.families(rows, items)
    cw = pq.read_table(la.CW, columns=['recipe_id', 'dup_cluster_id']).to_pylist()
    fam = np.asarray(merge_duplicate_families([r['recipe_id'] for r in rows], fam, cw), dtype=str)
    cuisine = np.array([base.GROUPS.index(r['Cuisine_orig']) for r in rows])
    pub = np.array([r['SourceSite'] for r in rows], dtype=object)
    return items, fam, cuisine, pub, {str(corpus): base.sha(corpus), str(kg): base.sha(kg), str(la.CW): base.sha(la.CW)}


def encode(labels):
    names = sorted(set(labels)); idx = {n: i for i, n in enumerate(names)}
    return np.array([idx[l] for l in labels]), names


def conditioning_groups(cuisine, pub):
    pc = Counter(pub)
    publisher = [p if pc[p] >= MIN_GROUP else '__other__' for p in pub]
    cc = Counter(zip(cuisine, pub))
    cell = [f'{base.GROUPS[c]}|{p}' if cc[(c, p)] >= MIN_GROUP else f'{base.GROUPS[c]}|__other__' for c, p in zip(cuisine, pub)]
    return {'cuisine': (cuisine, list(base.GROUPS)), 'publisher': encode(publisher), 'cell': encode(cell)}


def fit_arm(x, tr, va, te, cond, ncond, vq, vt, tq, pool, lam_pool, xt):
    """Group-wise target shrinkage toward the pooled model; pooled fallback for small groups."""
    out_t = tq @ pool.numpy(); sel = {}; fallback = 0
    ct, cv, ce = cond[tr], cond[va], cond[te]
    for k in range(ncond):
        iv = np.flatnonzero(cv == k); ie = np.flatnonzero(ce == k); ntr = int((ct == k).sum())
        if len(ie) == 0:
            continue
        if len(iv) < 15 or ntr < 30:
            fallback += 1; sel[k] = dict(mu=None, n_train=ntr, n_val=int(len(iv)), fallback=True); continue
        xg = xt[torch.from_numpy(ct == k)]
        bestv = float(base.metrics(vq[iv] @ pool.numpy(), vq[iv], vt[iv])['ndcg@20'].mean()); chosen = pool; mu_c = None
        for mu in la.MUS:
            b = base.ease_region_shrunk_B(xg, pool, lam_pool, mu)
            v = float(base.metrics(vq[iv] @ b.numpy(), vq[iv], vt[iv])['ndcg@20'].mean())
            if v > bestv:
                bestv = v; chosen = b; mu_c = mu
        out_t[ie] = tq[ie] @ chosen.numpy(); sel[k] = dict(mu=mu_c, n_train=ntr, n_val=int(len(iv)), fallback=False)
    return out_t, sel, fallback


def split_matrix(items, fam, seed):
    split = np.array([la.bucket(f, seed) for f in fam])
    support = Counter(i for j, it in enumerate(items) if split[j] == 0 for i in it)
    vocab = sorted(i for i, n in support.items() if n >= 5); vi = {v: i for i, v in enumerate(vocab)}
    x = np.zeros((len(items), len(vocab)), dtype=np.float64)
    for j, it in enumerate(items):
        x[j, [vi[i] for i in it if i in vi]] = 1
    keep = x.sum(1) >= 2
    parts = [np.flatnonzero(keep & (split == s)) for s in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert not set(fam[parts[a]]) & set(fam[parts[b]])
    return x, parts, vocab


def pooled(xt, vq, vt, gv, G):
    best = -np.inf
    for lam in la.LAMS:
        b = base.ease_B(xt.clone(), lam); v = la.macro_g(base.metrics(vq @ b.numpy(), vq, vt)['ndcg@20'], gv, G)
        if v > best:
            best = v; pool = b; lam_pool = lam
    return pool, lam_pool


def part_a(items, fam, cuisine, pub, seed):
    x, parts, vocab = split_matrix(items, fam, seed); tr, va, te = parts; G = 10
    counts = [[int((cuisine[p] == k).sum()) for k in range(G)] for p in parts]
    assert all(c[k] >= 30 for c in counts for k in range(G))
    xt = torch.from_numpy(x[tr]); vq, vt = base.queries(x[va], seed + 1000); tq, tt = base.queries(x[te], seed + 2000)
    pool, lam_pool = pooled(xt, vq, vt, cuisine[va], G)
    systems = {'blind': tq @ pool.numpy()}; sel = {}; fb = {}
    for arm, (cond, names) in conditioning_groups(cuisine, pub).items():
        s, sl, f = fit_arm(x, tr, va, te, cond, len(names), vq, vt, tq, pool, lam_pool, xt)
        systems[arm] = s; sel[arm] = {names[k]: v for k, v in sl.items()}; fb[arm] = f
    met = {k: base.metrics(s, tq, tt)['ndcg@20'] for k, s in systems.items()}
    ge = cuisine[te]; fe = fam[te]
    with np.load(AXIS_OUT / f'seed{seed}_arrays.npz') as z:
        assert np.allclose(met['blind'], z['blind_pooled|ndcg@20'], atol=1e-9), 'blind arm does not reproduce the axis study'
        assert np.allclose(met['cuisine'], z['conditioned_shrunk|ndcg@20'], atol=1e-9), 'cuisine arm does not reproduce the axis study'
    pairs = {'A1_cuisine_minus_blind': ('cuisine', 'blind'), 'A2_publisher_minus_blind': ('publisher', 'blind'),
             'A3_cell_minus_publisher': ('cell', 'publisher'), 'A4_cell_minus_cuisine': ('cell', 'cuisine')}
    c = {k: la.boot(met[a] - met[b], ge, fe, G) for k, (a, b) in pairs.items()}
    rec = dict(seed=seed, vocabulary=len(vocab), split_sizes=[int(len(p)) for p in parts], pooled_lambda=lam_pool,
               groups={arm: len(n) for arm, (_, n) in conditioning_groups(cuisine, pub).items()}, fallback_groups=fb,
               macro={k: la.macro_g(v, ge, G) for k, v in met.items()}, contrasts=c, selections=sel,
               a3_by_cuisine={base.GROUPS[k]: float((met['cell'] - met['publisher'])[ge == k].mean()) for k in range(G)})
    arrays = {k + '|ndcg@20': v for k, v in met.items()}; arrays.update(group=ge, family=fe)
    return rec, arrays, dict(query=tq, target=tt, **systems)


def part_b(items, fam, cuisine, pub, publisher, seed):
    idx = np.flatnonzero(pub == publisher)
    it = [items[i] for i in idx]; fm = fam[idx]; cu = cuisine[idx]
    x, parts, vocab = split_matrix(it, fm, seed); tr, va, te = parts
    elig = [k for k in range(10) if (cu[tr] == k).sum() >= 30 and (cu[va] == k).sum() >= 15 and (cu[te] == k).sum() >= 15]
    xt = torch.from_numpy(x[tr]); vq, vt = base.queries(x[va], seed + 1000); tq, tt = base.queries(x[te], seed + 2000)
    remap = {k: i for i, k in enumerate(elig)}
    gv_all = cu[va]; mv = np.isin(gv_all, elig)
    best = -np.inf
    for lam in la.LAMS:
        b = base.ease_B(xt.clone(), lam)
        nd = base.metrics(vq[mv] @ b.numpy(), vq[mv], vt[mv])['ndcg@20']
        v = la.macro_g(nd, np.array([remap[k] for k in gv_all[mv]]), len(elig))
        if v > best:
            best = v; pool = b; lam_pool = lam
    cond = np.where(np.isin(cu, elig), cu, -1)
    shr, sel, _ = fit_arm(x, tr, va, te, cond, 10, vq, vt, tq, pool, lam_pool, xt)
    me = np.isin(cu[te], elig)
    blind = base.metrics((tq @ pool.numpy())[me], tq[me], tt[me])['ndcg@20']
    cond_m = base.metrics(shr[me], tq[me], tt[me])['ndcg@20']
    ge = np.array([remap[k] for k in cu[te][me]]); fe = fm[te][me]; G = len(elig)
    res = la.boot(cond_m - blind, ge, fe, G)
    rec = dict(seed=seed, publisher=publisher, recipes=int(len(idx)), vocabulary=len(vocab), eligible=[base.GROUPS[k] for k in elig],
               test_per_cuisine={base.GROUPS[k]: int((cu[te] == k).sum()) for k in elig}, pooled_lambda=lam_pool,
               macro=dict(blind=la.macro_g(blind, ge, G), conditioned=la.macro_g(cond_m, ge, G)), contrast_B=res,
               by_cuisine={base.GROUPS[k]: float((cond_m - blind)[ge == remap[k]].mean()) for k in elig},
               selections={base.GROUPS[k]: v for k, v in sel.items() if k in elig})
    arrays = dict(blind=blind, conditioned=cond_m, group=ge, family=fe)
    return rec, arrays


def summarise(recs, key):
    keys = recs[0][key].keys()
    out = {}
    for k in keys:
        d = np.array([r[key][k]['delta'] for r in recs])
        out[k] = dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()), positive=int((d > 0).sum()),
                      intervals_above_zero=int(sum(r[key][k]['ci99'][0] > 0 for r in recs)),
                      intervals_below_zero=int(sum(r[key][k]['ci99'][1] < 0 for r in recs)))
    return out


def run(out):
    write = lambda p, v: p.write_text(json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False, default=str), encoding='utf-8')
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if out.exists():
        raise SystemExit('Refusing overwrite')
    items, fam, cuisine, pub, inputs = load()
    receipt = dict(status='running', recipes=len(items), input_sha256=inputs, source_hashes={p: base.sha(ROOT / p) for p in SOURCES},
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__, numpy=np.__version__))
    out.mkdir(parents=True); write(out / 'receipt.json', receipt); t0 = time.perf_counter()
    try:
        torch.set_num_threads(8); ra = []; rb = defaultdict(list)
        for seed in SEEDS:
            rec, arrays, scores = part_a(items, fam, cuisine, pub, seed)
            write(out / f'A_seed{seed}.json', rec); np.savez_compressed(out / f'A_seed{seed}_arrays.npz', **arrays)
            np.savez_compressed(out / f'A_seed{seed}_scores.npz', **scores); ra.append(rec)
            print('A', seed, {k: round(v, 5) for k, v in rec['macro'].items()}, {k: (round(v['delta'], 5), [round(z, 5) for z in v['ci99']]) for k, v in rec['contrasts'].items()}, flush=True)
            for p in PUBLISHERS_B:
                r, arr = part_b(items, fam, cuisine, pub, p, seed)
                write(out / f'B_{p}_seed{seed}.json', r); np.savez_compressed(out / f'B_{p}_seed{seed}_arrays.npz', **arr); rb[p].append(r)
                print('B', p, seed, r['eligible'], round(r['contrast_B']['delta'], 5), [round(z, 5) for z in r['contrast_B']['ci99']], flush=True)
        summ = dict(A=summarise(ra, 'contrasts'), A_macro_means={k: float(np.mean([r['macro'][k] for r in ra])) for k in ra[0]['macro']},
                    A_groups=ra[0]['groups'], A_fallback_groups=[r['fallback_groups'] for r in ra],
                    A3_by_cuisine_mean={c: float(np.mean([r['a3_by_cuisine'][c] for r in ra])) for c in base.GROUPS},
                    B={})
        for p, rs in rb.items():
            d = np.array([r['contrast_B']['delta'] for r in rs])
            summ['B'][p] = dict(eligible_sets=[list(s) for s in sorted({tuple(r['eligible']) for r in rs})], mean=float(d.mean()), min=float(d.min()), max=float(d.max()),
                                positive=int((d > 0).sum()), intervals_above_zero=int(sum(r['contrast_B']['ci99'][0] > 0 for r in rs)),
                                intervals_below_zero=int(sum(r['contrast_B']['ci99'][1] < 0 for r in rs)),
                                by_cuisine_mean={c: float(np.mean([r['by_cuisine'][c] for r in rs if c in r['by_cuisine']])) for c in sorted({c for r in rs for c in r['by_cuisine']})})
        write(out / 'summary.json', summ)
        for rel, h in receipt['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        receipt['status'] = 'complete'
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - t0; write(out / 'receipt.json', receipt)
    print(json.dumps(summ, indent=1, ensure_ascii=False)[:4000])


def verify(out):
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    dest = out / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0
    rc = read(out / 'receipt.json'); assert rc['status'] == 'complete'; n += 1
    for p, h in rc['input_sha256'].items():
        assert base.sha(p) == h; n += 1
    for seed in SEEDS:
        r = read(out / f'A_seed{seed}.json')
        with np.load(out / f'A_seed{seed}_arrays.npz') as z:
            arr = {k: z[k] for k in z.files}
        with np.load(out / f'A_seed{seed}_scores.npz') as z:
            for k in ('blind', 'cuisine', 'publisher', 'cell'):
                assert np.allclose(ndcg20(z[k], z['query'], z['target']), arr[k + '|ndcg@20'], atol=1e-9), (seed, k); n += 1
        for k, v in r['macro'].items():
            assert abs(la.macro_g(arr[k + '|ndcg@20'], arr['group'], 10) - v) < 1e-12; n += 1
        with np.load(AXIS_OUT / f'seed{seed}_arrays.npz') as z:
            assert np.allclose(arr['cuisine|ndcg@20'], z['conditioned_shrunk|ndcg@20'], atol=1e-9); n += 1
        for name, (a, b) in {'A1_cuisine_minus_blind': ('cuisine', 'blind'), 'A2_publisher_minus_blind': ('publisher', 'blind'),
                             'A3_cell_minus_publisher': ('cell', 'publisher'), 'A4_cell_minus_cuisine': ('cell', 'cuisine')}.items():
            rep = la.boot(arr[a + '|ndcg@20'] - arr[b + '|ndcg@20'], arr['group'], arr['family'], 10)
            assert np.allclose(rep['ci99'], r['contrasts'][name]['ci99'], atol=1e-12) and abs(rep['delta'] - r['contrasts'][name]['delta']) < 1e-12; n += 1
        for p in PUBLISHERS_B:
            rb = read(out / f'B_{p}_seed{seed}.json')
            with np.load(out / f'B_{p}_seed{seed}_arrays.npz') as z:
                G = len(rb['eligible']); rep = la.boot(z['conditioned'] - z['blind'], z['group'], z['family'], G)
                assert np.allclose(rep['ci99'], rb['contrast_B']['ci99'], atol=1e-12); n += 1
    dest.write_text(json.dumps(dict(status='passed', checks=n, scope='second-metric replay of every Part A arm, macro replay, parity with the axis study, interval replay for A1-A4 and every Part B contrast'), indent=2), encoding='utf-8')
    print('verification passed', n)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'output/gcre_publisher_confound_20261116')
    ap.add_argument('--verify', action='store_true')
    a = ap.parse_args()
    verify(a.out.resolve()) if a.verify else run(a.out.resolve())
