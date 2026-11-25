"""Study L-F: DLAE-style linear expert against complete GCRE, on external corpora, and on the surveys
(docs/GCRE_DLAE_FOLLOWUP_2026-11-16/PROTOCOL.md). CPU."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import gcre_linear_upgrades as lu
import gcre_linear_axis as la

ROOT = la.ROOT; base = lu.base
PROTOCOL = 'docs/GCRE_DLAE_FOLLOWUP_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_dlae_followup.py', 'setup/gcre_linear_upgrades.py', PROTOCOL]
OUT = ROOT / 'output/gcre_dlae_followup_20261116'
nd = lu.nd
write = lambda p, v: p.write_text(json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False, default=float), encoding='utf-8')


def dlae_fit(X64, groups_tr, G, select_score):
    """Pooled (lam, p) by select_score(B_pool-scorer); then per-group mu via select_score on each group's validation rows."""
    Gall = X64.T @ X64; Gs = {k: X64[torch.from_numpy(groups_tr == k)].T @ X64[torch.from_numpy(groups_tr == k)] for k in range(G)}
    best = None; bv = -np.inf
    for lam in la.LAMS:
        for p in lu.PS:
            B = lu.solve(Gall, lam, p); v = select_score(lambda q, g: q @ B.numpy(), None)
            if v > bv:
                bv = v; best = (lam, p); pool = B
    chosen = {}
    for k in range(G):
        cur = pool; cv = select_score(lambda q, g: q @ pool.numpy(), k)
        for mu in la.MUS:
            b = lu.solve(Gs[k], best[0], best[1], mu, pool); v = select_score(lambda q, g, b=b: q @ b.numpy(), k)
            if v > cv:
                cv = v; cur = b
        chosen[k] = cur
    return pool, chosen, best


def part_a(seed, out):
    import gcre_partition_data as pdata
    import learned_fusion_experiment as run
    x, g, fam, parts, vocab, audit = pdata.prepare(seed); train, val, test = parts
    vq, vt = base.queries(x[val], seed + 1000); tq, tt = base.queries(x[test], seed + 2000); gv = g[val]
    def sel(fn, k):
        if k is None:
            return lu.macro_val(fn(vq, gv), vq, vt, gv, 10)
        i = np.flatnonzero(gv == k); return float(nd(fn(vq[i], gv[i]), vq[i], vt[i]).mean())
    pool, chosen, best = dlae_fit(torch.from_numpy(x[train].astype(np.float64)), g[train], 10, sel)
    l3a = nd(tq @ pool.numpy(), tq, tt); l3b = nd(lu.apply(chosen, tq, g[test]), tq, tt)
    with np.load(ROOT / f'output/gcre_partitions_20261115/s{seed}/conditioned/learned/test_arrays.npz') as z:
        assert np.array_equal(z['family'], fam[test]) and np.array_equal(z['group'], g[test])
        gcre = z['reranker|ndcg@20'].copy(); const = z['constant|ndcg@20'].copy()
    b = lambda d: run.bootstrap(d, g[test], fam[test])
    res = dict(seed=seed, selected=best, macro=dict(l3b=base.macro(l3b, g[test]), l3a=base.macro(l3a, g[test]), gcre=base.macro(gcre, g[test]), constant=base.macro(const, g[test])),
               contrasts=dict(A1_l3b_minus_gcre=b(l3b - gcre), A2_l3b_minus_constant=b(l3b - const), A3_l3b_minus_pooled_dlae=b(l3b - l3a)),
               by_cuisine_l3b_minus_gcre={base.GROUPS[k]: float((l3b - gcre)[g[test] == k].mean()) for k in range(10)})
    np.savez_compressed(out / f'A_seed{seed}.npz', l3b=l3b, l3a=l3a, gcre=gcre, constant=const, group=g[test], family=fam[test])
    return res


def part_b(corpus, seed, data, out):
    items, fam, groups, names = data[:4]
    rec, arrays, (tq, tt, systems) = la.one_seed(items, fam, groups, names, seed, False)
    x, parts, vocab, ok, counts = la.matrix(items, fam, groups, names, seed); tr, va, te = parts; G = len(names)
    vq, vt = base.queries(x[va], seed + 1000); gv = groups[va]; ge = groups[te]; fe = fam[te]
    def sel(fn, k):
        if k is None:
            return lu.macro_val(fn(vq, gv), vq, vt, gv, G)
        i = np.flatnonzero(gv == k); return float(nd(fn(vq[i], gv[i]), vq[i], vt[i]).mean())
    pool, chosen, best = dlae_fit(torch.from_numpy(x[tr]), groups[tr], G, sel)
    met = dict(blind=arrays['blind_pooled|ndcg@20'], cond=arrays['conditioned_shrunk|ndcg@20'], l3a=nd(tq @ pool.numpy(), tq, tt), l3b=nd(lu.apply(chosen, tq, ge), tq, tt))
    res = dict(corpus=corpus, seed=seed, selected=best, macro={k: la.macro_g(v, ge, G) for k, v in met.items()},
               contrasts=dict(l3b_minus_cond=la.boot(met['l3b'] - met['cond'], ge, fe, G), l3a_minus_blind=la.boot(met['l3a'] - met['blind'], ge, fe, G),
                              l3b_minus_l3a=la.boot(met['l3b'] - met['l3a'], ge, fe, G)))
    np.savez_compressed(out / f'B_{corpus}_seed{seed}.npz', group=ge, family=fe, **met)
    return res


def part_c(ds, seed, out):
    import survey_gcre_controls as sc
    import survey_retrieval_diag as rd
    sg = sc.sg
    x, g, val, test, meta = sc.load_data(ds, seed); G = len(meta['groups'])
    vid = np.flatnonzero(val.sum(1) > 0); tid = np.flatnonzero(test.sum(1) > 0)
    path = sc.OUT / ds / f's{seed}' / 'conditioned'
    with np.load(path / 'test_arrays.npz') as z:
        saved = {k: z[k].copy() for k in ('linear_expert|ndcg@20', 'constant|ndcg@20', 'reranker_conditioned|ndcg@20', 'user_id', 'group')}
    with np.load(sc.OUT / ds / f's{seed}' / 'blind' / 'test_arrays.npz') as z:
        blind_rr = z['reranker_blind|ndcg@20'].copy()
    assert np.array_equal(saved['user_id'], tid)
    em = sg.Metric(x[tid], test[tid], g[tid], G); vm = sg.Metric(x[vid], val[vid], g[vid], G)
    mats = rd.linear_matrices(x, g, G, json.loads((path / 'full_linear.json').read_text()))
    lin = em.values(sg.linear_scores(mats, x[tid], g[tid]))['ndcg@20']
    parity = float(np.abs(lin - saved['linear_expert|ndcg@20']).max()); assert parity < 1e-5, f'linear expert parity {parity}'
    q, gvv = x[vid], g[vid]
    def sel(fn, k):
        if k is None:
            return vm.macro(fn(q, gvv))
        i = np.flatnonzero(gvv == k); m = sg.Metric(x[vid][i], val[vid][i], gvv[i], G)
        return float(np.nanmean(m.values(fn(q[i], gvv[i]))['ndcg@20']))
    pool, chosen, best = dlae_fit(torch.from_numpy(x.astype(np.float64)), g, G, sel)
    l3b = em.values(lu.apply(chosen, x[tid], g[tid]))['ndcg@20']; l3a = em.values(x[tid] @ pool.numpy())['ndcg@20']
    grp = g[tid]; w = np.zeros(len(grp))
    for j in range(G):
        w[grp == j] = len(grp) / (G * (grp == j).sum())
    mac = lambda v: float(np.mean([v[grp == j].mean() for j in range(G)]))
    met = dict(l3b=l3b, l3a=l3a, linear_expert=saved['linear_expert|ndcg@20'], constant=saved['constant|ndcg@20'], gcre=saved['reranker_conditioned|ndcg@20'], blind_reranker=blind_rr)
    res = dict(dataset=ds, seed=seed, selected=best, linear_parity_max_abs=parity, macro={k: mac(v) for k, v in met.items()},
               contrasts={f'l3b_minus_{k}': dict(delta=mac(l3b - met[k]), ci99=sc.boot((l3b - met[k]) * w)) for k in ('linear_expert', 'constant', 'gcre', 'l3a', 'blind_reranker')})
    np.savez_compressed(out / f'C_{ds}_seed{seed}.npz', group=grp, **met)
    return res


def summarise(rs, key='contrasts'):
    return {k: dict(mean=float(np.mean([r[key][k]['delta'] for r in rs])), above=int(sum(r[key][k]['ci99'][0] > 0 for r in rs)),
                    below=int(sum(r[key][k]['ci99'][1] < 0 for r in rs)), n=len(rs)) for k in rs[0][key]}


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('part', choices=['A', 'B', 'C']); a = ap.parse_args()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    out = OUT / a.part
    if out.exists():
        raise SystemExit('Refusing overwrite')
    out.mkdir(parents=True); torch.set_num_threads(8)
    rc = dict(status='running', part=a.part, source_hashes={p: base.sha(ROOT / p) for p in SOURCES}); write(out / 'receipt.json', rc); t0 = time.perf_counter()
    try:
        summ = {}
        if a.part == 'A':
            rs = []
            for s in [12093021, 12093022, 12093023, 12093024, 12093025]:
                r = part_a(s, out); rs.append(r); write(out / f'A_seed{s}.json', r)
                print('A', s, {k: round(v, 4) for k, v in r['macro'].items()}, {k: (round(v['delta'], 4), [round(z, 4) for z in v['ci99']]) for k, v in r['contrasts'].items()}, flush=True)
            summ = dict(contrasts=summarise(rs), macro={k: float(np.mean([r['macro'][k] for r in rs])) for k in rs[0]['macro']})
        elif a.part == 'B':
            import gcre_foodcom_external as fce
            for corpus, loader, seeds in (('yummly', la.load_yummly, [12093032, 12093033, 12093034, 12093035]), ('foodcom', fce.load, [12093042, 12093043, 12093044, 12093045])):
                data = loader(); rs = []
                for s in seeds:
                    r = part_b(corpus, s, data, out); rs.append(r); write(out / f'B_{corpus}_seed{s}.json', r)
                    print('B', corpus, s, {k: round(v, 4) for k, v in r['macro'].items()}, {k: round(v['delta'], 4) for k, v in r['contrasts'].items()}, flush=True)
                summ[corpus] = dict(contrasts=summarise(rs), macro={k: float(np.mean([r['macro'][k] for r in rs])) for k in rs[0]['macro']})
        else:
            for ds in ('nnmb', 'nhanes'):
                rs = []
                for s in range(42, 52):
                    r = part_c(ds, s, out); rs.append(r); write(out / f'C_{ds}_seed{s}.json', r)
                    print('C', ds, s, {k: round(v, 4) for k, v in r['macro'].items()}, flush=True)
                summ[ds] = dict(contrasts=summarise(rs), macro={k: float(np.mean([r['macro'][k] for r in rs])) for k in rs[0]['macro']})
        write(out / 'summary.json', summ)
        for rel, h in rc['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        rc['status'] = 'complete'
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; write(out / 'receipt.json', rc)
    print(json.dumps(summ, indent=1)[:4000])


if __name__ == '__main__':
    main()
