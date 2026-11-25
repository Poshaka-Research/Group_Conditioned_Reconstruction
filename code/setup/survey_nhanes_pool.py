"""NHANES reranker with a larger candidate pool (docs/GCRE_NHANES_POOL_2026-11-16/PROTOCOL.md). Reranker refits only."""
from __future__ import annotations
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import torch
import survey_gcre_controls as sc
import survey_retrieval_diag as rd
import learned_fusion_experiment  # noqa: F401  (import order as in the survey scripts)
from learned_recipe_fusion import WEIGHTS
import learned_recipe_fusion_k as lk

ROOT = sc.ROOT; sg = sc.sg; DEV = sc.DEV; sha = sc.sha
PROTOCOL = 'docs/GCRE_NHANES_POOL_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/survey_nhanes_pool.py', 'code/learned_recipe_fusion_k.py', 'setup/survey_gcre_controls.py', 'setup/survey_retrieval_diag.py', PROTOCOL]
SRC = ROOT / 'output/gcre_survey_controls_20261115/nhanes'
OUT = ROOT / 'output/gcre_nhanes_pool_20261116'
KS = (100, 300, 500)


def load_models(path, stem, n, G):
    models = {}
    for a in ('bias', 'conditioned'):
        models[a] = []
        for init in (901, 902):
            m = sg.MaskedSetRanker(n, G, a).to(DEV)
            with np.load(path / f'{stem}_{a}_{init}.npz') as z:
                m.load_state_dict({k: torch.from_numpy(z[k].copy()) for k in z.files})
            models[a].append(m)
    return models


def packs(scores, q, qg, tr, tg, K, G):
    p = lk.inputs(scores, q, qg, tr, tg, K)
    assert not np.any(p['candidate_features'][:, :, 21 + G:])
    p['candidate_features'] = p['candidate_features'][:, :, :21 + G].copy()
    return p


def expert_scores(mats, models, q, qg):
    return [sg.linear_scores(mats, q, qg)] + [np.mean([sg.predict_neural(m, q, qg) for m in models[a]], axis=0) for a in ('bias', 'conditioned')]


def run_seed(seed, out):
    path = SRC / f's{seed}/conditioned'
    x, g, val, test, meta = sc.load_data('nhanes', seed); G = len(meta['groups'])
    eligible = np.flatnonzero(x.sum(1) >= 2); fold = np.full(len(x), -1)
    rng = np.random.default_rng(2026091500 + seed)
    for j in range(G):
        ids = rng.permutation(eligible[g[eligible] == j]); fold[ids] = np.arange(len(ids)) % 3
    oof = {K: dict(cf=[], y=[], g=[]) for K in KS}
    for k in range(3):
        held = np.flatnonzero(fold == k); other = np.flatnonzero((fold >= 0) & (fold != k)); iv = []
        for j in range(G):
            ids = np.random.default_rng(2026091600 + seed * 10 + k * 100 + j).permutation(other[g[other] == j]); iv.extend(ids[:max(1, len(ids) // 10)])
        iv = np.sort(iv); fit = np.setdiff1d(other, iv)
        mats = rd.linear_matrices(x[fit], g[fit], G, json.loads((path / f'fold{k}_linear.json').read_text()))
        models = load_models(path, f'fold{k}', x.shape[1], G)
        hq, ht = sg.queries(x[held], 20263000 + seed * 10 + k)
        s3 = expert_scores(mats, models, hq, g[held])
        for K in KS:
            p = packs(s3, hq, g[held], x[fit], g[fit], K, G)
            oof[K]['cf'].append(p['candidate_features']); oof[K]['y'].append(np.take_along_axis(ht, p['candidate_ids'], axis=1)); oof[K]['g'].append(g[held])
        del mats, models, s3; gc.collect(); torch.cuda.empty_cache()
        print(seed, 'OOF fold', k, flush=True)
    fitall = np.arange(len(x)); vid = np.flatnonzero(val.sum(1) > 0); tid = np.flatnonzero(test.sum(1) > 0)
    mats = rd.linear_matrices(x, g, G, json.loads((path / 'full_linear.json').read_text())); models = load_models(path, 'full', x.shape[1], G)
    vs = expert_scores(mats, models, x[vid], g[vid]); ts = expert_scores(mats, models, x[tid], g[tid])
    vmetric = sg.Metric(x[vid], val[vid], g[vid], G); tmetric = sg.Metric(x[tid], test[tid], g[tid], G)
    with np.load(path / 'test_arrays.npz') as z:
        saved = {k: z[k].copy() for k in ('reranker_conditioned|ndcg@20', 'constant|ndcg@20', 'user_id')}
    assert np.array_equal(saved['user_id'], tid)
    sel_saved = json.loads((path / 'selection.json').read_text())
    res = dict(seed=seed, K={}); arrays = dict(group=g[tid])
    for K in KS:
        vp = packs(vs, x[vid], g[vid], x, g, K, G); tp = packs(ts, x[tid], g[tid], x, g, K, G)
        constant = max(({'weights': w.tolist(), 'score': vmetric.macro(vp['rr'] @ w)} for w in WEIGHTS), key=lambda c: c['score'])
        cy = np.concatenate(oof[K]['y']); training = {'candidate_features': np.concatenate(oof[K]['cf']), 'candidate_ids': np.broadcast_to(np.arange(K), cy.shape),
                                                      'group': np.concatenate(oof[K]['g'])}
        best = -np.inf
        for leaves in (15, 31):
            for iters in (100, 200):
                model = lk.fit_reranker(training, cy, leaves, iters)
                for eta in (0, .25, .5, .75, 1):
                    v = vmetric.macro(lk.rerank_scores(model, vp, eta))
                    if v > best:
                        best = v; selected = dict(leaves=leaves, iterations=iters, eta=eta, score=v); winner = model
        rs = lk.rerank_scores(winner, tp, selected['eta']); cs = tp['rr'] @ np.array(constant['weights'])
        nd_r = tmetric.values(rs)['ndcg@20']; nd_c = tmetric.values(cs)['ndcg@20']
        recall = (np.take_along_axis(test[tid], tp['candidate_ids'], axis=1).sum(1) / test[tid].sum(1))
        if K == 100:
            parity = dict(reranker_max_abs=float(np.abs(nd_r - saved['reranker_conditioned|ndcg@20']).max()),
                          constant_max_abs=float(np.abs(nd_c - saved['constant|ndcg@20']).max()),
                          selection_matches=selected['leaves'] == sel_saved['conditioned']['selected']['leaves'] and selected['iterations'] == sel_saved['conditioned']['selected']['iterations'] and selected['eta'] == sel_saved['conditioned']['selected']['eta'])
            res['parity_K100'] = parity
            if not (parity['reranker_max_abs'] < 1e-7 and parity['constant_max_abs'] < 1e-7):
                (out / 'results.json').write_text(json.dumps(res, indent=2)); raise SystemExit(f'Parity failed at K=100: {parity}')
        macro = lambda v: float(np.mean([v[g[tid] == j].mean() for j in range(G)]))
        res['K'][str(K)] = dict(selected=selected, constant=constant, reranker=macro(nd_r), constant_score=macro(nd_c),
                                candidate_recall=macro(recall))
        arrays[f'K{K}_reranker'] = nd_r; arrays[f'K{K}_constant'] = nd_c
        del training, vp, tp, cy; gc.collect()
        print(seed, 'K', K, round(res['K'][str(K)]['reranker'], 5), 'const', round(res['K'][str(K)]['constant_score'], 5), 'recall', round(res['K'][str(K)]['candidate_recall'], 4), selected, flush=True)
    grp = g[tid]; w = np.zeros(len(grp))
    for j in range(G):
        w[grp == j] = len(grp) / (G * (grp == j).sum())
    macro = lambda v: float(np.mean([v[grp == j].mean() for j in range(G)]))
    res['contrasts'] = {}
    for name, (a, b) in {'K300_minus_K100': ('K300_reranker', 'K100_reranker'), 'K500_minus_K100': ('K500_reranker', 'K100_reranker'),
                         'K100_reranker_minus_constant': ('K100_reranker', 'K100_constant'), 'K300_reranker_minus_constant': ('K300_reranker', 'K300_constant'),
                         'K500_reranker_minus_constant': ('K500_reranker', 'K500_constant')}.items():
        d = arrays[a] - arrays[b]; res['contrasts'][name] = dict(delta=macro(d), ci99=sc.boot(d * w))
    np.savez_compressed(out / 'arrays.npz', **arrays)
    (out / 'results.json').write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--seeds', type=int, nargs='*'); a = ap.parse_args()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    torch.set_num_threads(8)
    seeds = a.seeds or [int(d.name[1:]) for d in sorted(SRC.glob('s*'))]
    for seed in seeds:
        out = OUT / f's{seed}'
        if out.exists():
            raise SystemExit(f'Refusing overwrite {out}')
        out.mkdir(parents=True); t0 = time.perf_counter()
        receipt = dict(status='running', seed=seed, source_hashes={p: sha(ROOT / p) for p in SOURCES})
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=2))
        try:
            res = run_seed(seed, out)
            for rel, h in receipt['source_hashes'].items():
                assert sha(ROOT / rel) == h
            receipt['status'] = 'complete'
        except BaseException as exc:
            receipt.update(status='failed', error=repr(exc)); raise
        finally:
            receipt['seconds'] = time.perf_counter() - t0; (out / 'receipt.json').write_text(json.dumps(receipt, indent=2))
        print('DONE', seed, {k: round(v['delta'], 5) for k, v in res['contrasts'].items()}, flush=True)
    rs = [json.loads((OUT / f's{s}/results.json').read_text()) for s in sorted(int(d.name[1:]) for d in OUT.glob('s*') if (d / 'results.json').exists())]
    summ = {k: dict(mean=float(np.mean([r['contrasts'][k]['delta'] for r in rs])), above=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in rs)),
                    below=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in rs)), n=len(rs)) for k in rs[0]['contrasts']}
    summ['levels'] = {K: {m: float(np.mean([r['K'][K][m] for r in rs])) for m in ('reranker', 'constant_score', 'candidate_recall')} for K in rs[0]['K']}
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=2)); print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
