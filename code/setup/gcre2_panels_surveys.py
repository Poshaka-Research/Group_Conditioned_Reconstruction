"""GCRE-2 on the held-out publisher panels and the two surveys (docs/GCRE2_PANELS_SURVEYS_2026-11-17/PROTOCOL.md)."""
from __future__ import annotations
import argparse
import gc
import json
import time
import numpy as np
import torch
import gcre_set_extensions as se
import gcre_linear_upgrades as lu
import gcre_dlae_followup as df
from gcre_confirm_culinarydb import rr, FUSION_W

ROOT = se.ROOT; base = se.base; DEV = se.DEV; run = se.run; nd = lu.nd; O = ROOT / 'output'
PROTOCOL = 'docs/GCRE2_PANELS_SURVEYS_2026-11-17/PROTOCOL.md'
SOURCES = ['setup/gcre2_panels_surveys.py', 'setup/gcre_dlae_followup.py', 'setup/gcre_linear_upgrades.py', 'setup/gcre_set_extensions.py',
           'setup/gcre_confirm_culinarydb.py', 'setup/gcre_source_panels.py', 'setup/survey_gcre_controls.py', 'setup/survey_gcre.py',
           'code/set_transformer_baseline.py', PROTOCOL]
OUT = O / 'gcre2_panels_surveys_20261117'
SURVEY_SEEDS = list(range(42, 52))


def experts(x_tr, g_tr, vq, vt, gv, G, salt, out, score, score_k):
    """Fit both experts. score(scores) -> validation group macro; score_k(scores_k, k) -> mean on group k's validation rows."""
    def selfn(fn, k):
        if k is None:
            return score(fn(vq, gv))
        i = np.flatnonzero(gv == k); return score_k(fn(vq[i], gv[i]), k)
    pool, chosen, best = df.dlae_fit(torch.from_numpy(x_tr.astype(np.float64)), g_tr, G, selfn)
    rows = np.flatnonzero(x_tr.sum(1) >= 2)
    mods = [se.fit('id', x_tr[rows], g_tr[rows], None, vq, vt, gv, gv, i, salt, out / f'set_{i}', G) for i in (901, 902)]
    lin = lambda q, g: lu.apply(chosen, q, g)
    net = lambda q, g: np.mean([se.predict(m, 'id', q, g, None) for m in mods], axis=0)
    return lin, net, best, mods


def fuse_and_score(lin, net, vq, gv, tq, ge, score):
    Lv, Sv = lin(vq, gv), net(vq, gv)
    a, b = rr(Lv, vq), rr(Sv, vq); w = max(FUSION_W, key=lambda w_: score(w_[0] * a + w_[1] * b))
    Lt, St = lin(tq, ge), net(tq, ge)
    return w, dict(gcre2=w[0] * rr(Lt, tq) + w[1] * rr(St, tq), edlae=Lt, set=St)


def panel(name, out):
    import gcre_source_panels as sp
    x, g, fam, parts, vocab, audit = sp.prepare(name); train, val, test = parts
    vq, vt = base.queries(x[val], sp.SALT + 1000); tq, tt = base.queries(x[test], sp.SALT + 2000); gv, ge, fe = g[val], g[test], fam[test]
    with np.load(O / f'gcre_source_panels_20261115/{name}/conditioned/learned/test_arrays.npz') as z:
        assert np.array_equal(z['family'], fe) and np.array_equal(z['group'], ge), 'test rows differ from the saved panel study'
        ref = dict(gcre=z['reranker|ndcg@20'].copy(), constant=z['constant|ndcg@20'].copy())
    score = lambda s: base.macro(nd(s, vq, vt), gv)
    score_k = lambda s, k: float(nd(s, vq[gv == k], vt[gv == k]).mean())
    lin, net, best, mods = experts(x[train], g[train], vq, vt, gv, 10, sp.SALT, out, score, score_k)
    w, sc = fuse_and_score(lin, net, vq, gv, tq, ge, score)
    met = {k: nd(v, tq, tt) for k, v in sc.items()} | ref
    b = lambda d_: run.bootstrap(d_, ge, fe)
    c = dict(Q1_gcre2_minus_gcre=b(met['gcre2'] - met['gcre']), gcre2_minus_constant=b(met['gcre2'] - met['constant']),
             gcre2_minus_edlae=b(met['gcre2'] - met['edlae']), gcre2_minus_set=b(met['gcre2'] - met['set']))
    np.savez_compressed(out / 'arrays.npz', group=ge, family=fe, **met)
    np.savez_compressed(out / 'scores.npz', query=tq, target=tt, gcre2=sc['gcre2'].astype(np.float32))
    return dict(setting=name, n_test=int(len(ge)), edlae_selected=best, fusion_weights=w, macro={k: base.macro(v, ge) for k, v in met.items()}, contrasts=c)


def survey(dataset, seed, out):
    import survey_gcre_controls as sc_
    sg = sc_.sg
    x, g, val, test, meta = sc_.load_data(dataset, seed); G = len(meta['groups'])
    vid = np.flatnonzero(val.sum(1) > 0); tid = np.flatnonzero(test.sum(1) > 0)
    vq, vt, gv = x[vid], val[vid], g[vid]; tq, tt, ge = x[tid], test[tid], g[tid]
    with np.load(O / f'gcre_survey_controls_20261115/{dataset}/s{seed}/conditioned/test_arrays.npz') as z:
        assert np.array_equal(z['user_id'], tid) and np.array_equal(z['group'], ge), 'test users differ from the saved survey study'
        ref = dict(gcre=z['reranker_conditioned|ndcg@20'].copy(), constant=z['constant|ndcg@20'].copy())
    vmetric = sg.Metric(vq, vt, gv, G); tmetric = sg.Metric(tq, tt, ge, G)
    vk = {k: sg.Metric(vq[gv == k], vt[gv == k], gv[gv == k], G) for k in range(G)}
    score = lambda s: vmetric.macro(s)
    score_k = lambda s, k: float(vk[k].values(s)['ndcg@20'].mean())
    lin, net, best, mods = experts(x, g, vq, vt, gv, G, seed, out, score, score_k)
    w, sc = fuse_and_score(lin, net, vq, gv, tq, ge, score)
    met = {k: tmetric.values(v)['ndcg@20'] for k, v in sc.items()} | ref
    wt = np.zeros(len(ge))
    for j in range(G):
        wt[ge == j] = len(ge) / (G * (ge == j).sum())
    macro = lambda v: float(np.mean([v[ge == j].mean() for j in range(G)]))
    b = lambda d_: dict(delta=macro(d_), ci99=sc_.boot(d_ * wt))
    c = dict(Q1_gcre2_minus_gcre=b(met['gcre2'] - met['gcre']), gcre2_minus_constant=b(met['gcre2'] - met['constant']),
             gcre2_minus_edlae=b(met['gcre2'] - met['edlae']), gcre2_minus_set=b(met['gcre2'] - met['set']))
    np.savez_compressed(out / 'arrays.npz', group=ge, user_id=tid, **met)
    res = dict(setting=dataset, seed=seed, groups=G, n_test=int(len(ge)), edlae_selected=best, fusion_weights=w, macro={k: macro(v) for k, v in met.items()}, contrasts=c)
    del mods; gc.collect(); torch.cuda.empty_cache()
    return res


def summarise(rs):
    return dict(n=len(rs), macro={k: float(np.mean([r['macro'][k] for r in rs])) for k in rs[0]['macro']},
                contrasts={k: dict(mean=float(np.mean([r['contrasts'][k]['delta'] for r in rs])), above=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in rs)),
                                   below=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in rs)),
                                   min=float(min(r['contrasts'][k]['delta'] for r in rs)), max=float(max(r['contrasts'][k]['delta'] for r in rs))) for k in rs[0]['contrasts']})


def verify():
    import survey_gcre_controls as sc_
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0; rc = json.loads((OUT / 'receipt.json').read_text()); assert rc['status'] == 'complete'
    for rel, h in rc['source_hashes'].items():
        assert base.sha(ROOT / rel) == h, rel; n += 1
    allr = {}
    for name in ('P1', 'P2'):
        d = OUT / name; r = json.loads((d / 'results.json').read_text()); allr.setdefault('panels', []).append(r)
        with np.load(d / 'arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        with np.load(O / f'gcre_source_panels_20261115/{name}/conditioned/learned/test_arrays.npz') as z:
            assert np.array_equal(z['reranker|ndcg@20'], a['gcre']) and np.array_equal(z['family'], a['family']); n += 1
        with np.load(d / 'scores.npz') as z:
            assert np.allclose(nd(z['gcre2'].astype(np.float64), z['query'], z['target']), a['gcre2'], atol=1e-6); n += 1   # re-score the saved fused scores
        for k, v in r['macro'].items():
            assert abs(base.macro(a[k], a['group']) - v) < 1e-12; n += 1
        for cn, ref in r['contrasts'].items():
            u, v = {'Q1_gcre2_minus_gcre': ('gcre2', 'gcre'), 'gcre2_minus_constant': ('gcre2', 'constant'), 'gcre2_minus_edlae': ('gcre2', 'edlae'), 'gcre2_minus_set': ('gcre2', 'set')}[cn]
            rep = run.bootstrap(a[u] - a[v], a['group'], a['family']); assert abs(rep['delta'] - ref['delta']) < 1e-9 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-9); n += 1
    for ds in ('nhanes', 'nnmb'):
        for s in SURVEY_SEEDS:
            d = OUT / ds / f's{s}'; r = json.loads((d / 'results.json').read_text()); allr.setdefault(ds, []).append(r)
            with np.load(d / 'arrays.npz') as z:
                a = {k: z[k] for k in z.files}
            with np.load(O / f'gcre_survey_controls_20261115/{ds}/s{s}/conditioned/test_arrays.npz') as z:
                assert np.array_equal(z['reranker_conditioned|ndcg@20'], a['gcre']) and np.array_equal(z['user_id'], a['user_id']); n += 1
            ge = a['group']; G = r['groups']; wt = np.zeros(len(ge))
            for j in range(G):
                wt[ge == j] = len(ge) / (G * (ge == j).sum())
            macro = lambda v: float(np.mean([v[ge == j].mean() for j in range(G)]))
            for k, v in r['macro'].items():
                assert abs(macro(a[k]) - v) < 1e-12; n += 1
            for cn, ref in r['contrasts'].items():
                u, v = cn.replace('Q1_', '').split('_minus_'); dd = a[u] - a[v]
                assert abs(macro(dd) - ref['delta']) < 1e-12 and np.allclose(sc_.boot(dd * wt), ref['ci99'], atol=1e-12); n += 1
    summ = json.loads((OUT / 'summary.json').read_text())
    for key, rs in allr.items():
        rep = summarise(rs)
        for k, v in rep['macro'].items():
            assert abs(summ[key]['macro'][k] - v) < 1e-12; n += 1
        for k, v in rep['contrasts'].items():
            assert summ[key]['contrasts'][k]['above'] == v['above'] and summ[key]['contrasts'][k]['below'] == v['below'] and abs(summ[key]['contrasts'][k]['mean'] - v['mean']) < 1e-12; n += 1
    dest.write_text(json.dumps(dict(status='passed', checks=n, scope='source hashes; identity of the reference arrays with the saved studies; macros, intervals and summary replayed '
                                    'from saved per-query arrays; panel fused scores re-scored; models not refitted'), indent=2)); print('verification passed', n)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
    if a.verify:
        return verify()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True); torch.set_num_threads(8); torch.use_deterministic_algorithms(True, warn_only=True)
    rc = dict(status='running', source_hashes={p: base.sha(ROOT / p) for p in SOURCES}); se.save(OUT / 'receipt.json', rc); t0 = time.perf_counter(); allr = {}
    show = lambda r: print('RESULT', r['setting'], r.get('seed', ''), {k: round(v, 4) for k, v in r['macro'].items()},
                           {k: (round(v['delta'], 4), [round(z, 4) for z in v['ci99']]) for k, v in r['contrasts'].items()}, r['fusion_weights'], r['edlae_selected'], flush=True)
    try:
        for name in ('P1', 'P2'):
            d = OUT / name; d.mkdir(); r = panel(name, d); se.save(d / 'results.json', r); allr.setdefault('panels', []).append(r); show(r)
        for ds in ('nhanes', 'nnmb'):
            for s in SURVEY_SEEDS:
                d = OUT / ds / f's{s}'; d.mkdir(parents=True); r = survey(ds, s, d); se.save(d / 'results.json', r); allr.setdefault(ds, []).append(r); show(r)
        summ = {k: summarise(v) for k, v in allr.items()}; se.save(OUT / 'summary.json', summ)
        for rel, h in rc['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        rc['status'] = 'complete'; print(json.dumps(summ, indent=1))
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; se.save(OUT / 'receipt.json', rc)


if __name__ == '__main__':
    main()
