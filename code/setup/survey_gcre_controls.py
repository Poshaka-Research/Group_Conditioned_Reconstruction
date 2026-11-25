"""Conditioned, group-blind and frequency-feature GCRE on the dietary surveys (plan task W6)."""
from __future__ import annotations
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import torch
import survey_gcre as sg
from gcre_source_control import BlindMaskedSetRanker
from learned_recipe_fusion import WEIGHTS, fit_reranker, inputs, rerank_scores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/gcre_survey_controls_20261115'
RECOVERED = Path(os.environ.get('GCRE_RECOVERED_LOGS', r'logs'))
PROTOCOL = 'docs/GCRE_SURVEY_CONTROLS_2026-11-15/PROTOCOL.md'
SOURCES = ['setup/survey_gcre_controls.py', 'setup/survey_gcre.py', 'code/gcre_source_control.py', 'code/survey_gcre_linear.py',
           'code/learned_recipe_fusion.py', 'code/masked_set_ranker.py', 'setup/partition_suite.py', 'code/linear_bases.py',
           'code/RCSYS_utils.py', 'code/ranking_metrics.py', 'setup/indic_completion.py', PROTOCOL]
ps = sg.ps; ru = sg.ru; DEV = sg.DEV
save = sg.save; sha = sg.sha
MaskedSetRanker = sg.MaskedSetRanker


def load_data(dataset, seed):
    """As survey_gcre.load_data, with the split receipt read from the recovered committed logs."""
    graphpath = ROOT / ('processed_data/benchmark_nnmb_tag_culture.pt' if dataset == 'nnmb'
                        else '.local/nhanes-release-repair-20260914/benchmark_macro_release_repaired_v2.pt')
    graph = torch.load(graphpath, weights_only=False)
    labels, names, _ = ps.rc.make_partition(graph, 'region' if dataset == 'nnmb' else 'ridreth1', graphpath.stem, 300)
    edge = graph['user', 'eats', 'food']; n = int(graph['food'].num_nodes)
    ru.SPLIT_UNIT = ps.choose_split_unit(edge.edge_index, n, 'auto')
    tr, va, te, *_ = ru.split_data_new(edge.edge_index, edge.edge_label_index, seed=seed)
    x = sg._binary_X(int(graph['user'].num_nodes), n, tr).numpy().astype(np.float32)
    v = sg._binary_X(len(x), n, va).numpy().astype(np.float32); t = sg._binary_X(len(x), n, te).numpy().astype(np.float32)
    assert not np.any(x * v) and not np.any(x * t) and not np.any(v * t)
    receipt = ps.split_receipt(tr, va, te, n, ru.SPLIT_UNIT, seed)
    old = json.loads((RECOVERED / f'survey_gcre_20260915/{dataset}/s{seed}/data.json').read_text())
    assert receipt == old['split_receipt'], 'split does not reproduce the committed September split receipt'
    assert sha(graphpath) == old['graph_sha256'] and names == old['groups']
    return x, labels.numpy(), v, t, {'graph': str(graphpath.relative_to(ROOT)), 'graph_sha256': sha(graphpath), 'groups': names, 'split_receipt': receipt}


def fit_pooled(x, q, t, vg, G, path):
    tx = torch.as_tensor(x, dtype=torch.float64, device=DEV); vq = torch.as_tensor(q, device=DEV); metric = sg.Metric(q, t, vg, G)
    best = -np.inf; curve = {}
    for lam in ps.LAMS:
        B = ps.ease_B(tx, lam); v = metric.macro((vq @ B.float()).cpu().numpy()); curve[str(lam)] = v
        if v > best:
            best = v; pool = B; choice = lam
    save(path.with_suffix('.json'), {'pooled_lambda': choice, 'pooled_curve': curve, 'control': 'pooled only; label used for macro selection'})
    matrix = pool.float().cpu().numpy()
    del tx, pool, B
    return [matrix] * G


def fit_base(arm, x, g, fitids, q, t, vg, G, salt, stem, path):
    if arm == 'conditioned':
        return sg.fit_base(x, g, fitids, q, t, vg, G, salt, stem, path)
    matrices = fit_pooled(x[fitids], q, t, vg, G, path / f'{stem}_linear')
    trainids = fitids[x[fitids].sum(1) >= 2]; assert len(trainids) > 0
    sg.MaskedSetRanker = BlindMaskedSetRanker
    try:
        models = {a: [sg.fit_neural(x[trainids], g[trainids], q, t, vg, G, a, init, salt, path / f'{stem}_{a}_{init}') for init in [901, 902]]
                  for a in ['bias', 'conditioned']}
    finally:
        sg.MaskedSetRanker = MaskedSetRanker
    return matrices, models


def make_packs(arm, base, x, g, fitids, q, qg, G):
    """Return {system: pack} and the raw expert scores. Blind bases yield 'blind' and 'frequency'."""
    matrices, models = base
    scores = [sg.linear_scores(matrices, q, qg)]
    scores += [np.mean([sg.predict_neural(m, q, qg) for m in models[a]], axis=0) for a in ['bias', 'conditioned']]
    pack = inputs(scores, q, qg, x[fitids], g[fitids]); assert G <= 10
    assert not np.any(pack['candidate_features'][:, :, 21 + G:])
    cf = pack['candidate_features'][:, :, :21 + G].copy()
    if arm == 'conditioned':
        pack['candidate_features'] = cf
        return {'conditioned': pack}, scores
    blind = dict(pack); freq = dict(pack)
    b = cf.copy(); b[:, :, 20:] = 0; blind['candidate_features'] = b
    f = cf.copy(); f[:, :, 21:] = 0; freq['candidate_features'] = f
    return {'blind': blind, 'frequency': freq}, scores


def run(dataset, seed, arm):
    path = OUT / dataset / f's{seed}' / arm
    if path.exists():
        rec = json.loads((path / 'receipt.json').read_text())
        if rec['status'] == 'complete':
            return
        raise SystemExit(f'Incomplete run requires inspection: {path}')
    path.mkdir(parents=True); started = time.time()
    receipt = {'status': 'running', 'dataset': dataset, 'seed': seed, 'arm': arm, 'source_hashes': {p: sha(ROOT / p) for p in SOURCES},
               'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'phase': 'OOF'}
    save(path / 'receipt.json', receipt)
    x, g, val, test, meta = load_data(dataset, seed); G = len(meta['groups']); assert np.all(g >= 0); save(path / 'data.json', meta)
    eligible = np.flatnonzero(x.sum(1) >= 2); fold = np.full(len(x), -1)
    rng = np.random.default_rng(2026091500 + seed)
    for j in range(G):
        ids = rng.permutation(eligible[g[eligible] == j]); fold[ids] = np.arange(len(ids)) % 3
    systems = ['conditioned'] if arm == 'conditioned' else ['blind', 'frequency']
    features = {s: [] for s in systems}; targets = []; groups = []; oofids = []
    for k in range(3):
        held = np.flatnonzero(fold == k); other = np.flatnonzero((fold >= 0) & (fold != k)); iv = []
        for j in range(G):
            ids = np.random.default_rng(2026091600 + seed * 10 + k * 100 + j).permutation(other[g[other] == j]); iv.extend(ids[:max(1, len(ids) // 10)])
        iv = np.sort(iv); fit = np.setdiff1d(other, iv); assert not set(held) & (set(fit) | set(iv))
        q, t = sg.queries(x[iv], 20261000 + seed * 10 + k)
        base = fit_base(arm, x, g, fit, q, t, g[iv], G, 20262000 + seed * 10 + k, f'fold{k}', path)
        hq, ht = sg.queries(x[held], 20263000 + seed * 10 + k)
        packs, _ = make_packs(arm, base, x, g, fit, hq, g[held], G)
        first = packs[systems[0]]
        for s in systems:
            assert np.array_equal(packs[s]['candidate_ids'], first['candidate_ids'])
            features[s].append(packs[s]['candidate_features'])
        targets.append(np.take_along_axis(ht, first['candidate_ids'], axis=1)); groups.append(g[held]); oofids.append(held)
        del base, packs; gc.collect(); torch.cuda.empty_cache()
        print(dataset, seed, arm, 'OOF', k, 'complete', flush=True)
    oid = np.concatenate(oofids); assert np.array_equal(np.sort(oid), eligible)
    cy = np.concatenate(targets); og = np.concatenate(groups)
    vid = np.flatnonzero(val.sum(1) > 0); tid = np.flatnonzero(test.sum(1) > 0); fit = np.arange(len(x))
    receipt['phase'] = 'full base'; save(path / 'receipt.json', receipt)
    base = fit_base(arm, x, g, fit, x[vid], val[vid], g[vid], G, 20264000 + seed, 'full', path)
    vpacks, _ = make_packs(arm, base, x, g, fit, x[vid], g[vid], G); metric = sg.Metric(x[vid], val[vid], g[vid], G)
    vfirst = vpacks[systems[0]]
    curve = [{'weights': w.tolist(), 'score': metric.macro(vfirst['rr'] @ w)} for w in WEIGHTS]; constant = max(curve, key=lambda c: c['score'])
    selection = {'constant': {'selected': constant, 'curve': curve}}; winners = {}
    receipt['phase'] = 'meta selection'; save(path / 'receipt.json', receipt)
    for s in systems:
        cf = np.concatenate(features[s])
        training = {'candidate_features': cf, 'candidate_ids': np.broadcast_to(np.arange(100), cy.shape), 'group': og}
        choices = []; best = -np.inf
        for leaves in [15, 31]:
            for iters in [100, 200]:
                model = fit_reranker(training, cy, leaves, iters)
                for eta in [0, .25, .5, .75, 1]:
                    value = metric.macro(rerank_scores(model, vpacks[s], eta)); c = {'leaves': leaves, 'iterations': iters, 'eta': eta, 'score': value}; choices.append(c)
                    if value > best:
                        best = value; selected = c; winner = model
        selection[s] = {'selected': selected, 'curve': choices}; winners[s] = winner; joblib.dump(winner, path / f'reranker_{s}.joblib')
        del cf, training; gc.collect()
        print(dataset, seed, arm, 'META', s, selected, flush=True)
    save(path / 'selection.json', selection)
    receipt.update(phase='selections frozen; test', selection_sha256=sha(path / 'selection.json')); save(path / 'receipt.json', receipt)
    del vpacks; gc.collect()
    tpacks, raw = make_packs(arm, base, x, g, fit, x[tid], g[tid], G); em = sg.Metric(x[tid], test[tid], g[tid], G); tfirst = tpacks[systems[0]]
    scores = {'linear_expert': raw[0], 'bias_expert': raw[1], 'conditioned_expert': raw[2],
              'generator': tfirst['rr'] @ np.array([.5, .25, .25]), 'constant': tfirst['rr'] @ np.array(constant['weights'])}
    for s in systems:
        scores['reranker_' + s] = rerank_scores(winners[s], tpacks[s], selection[s]['selected']['eta'])
    arr = {'user_id': tid, 'group': g[tid]}; reports = {}
    for name, sc in scores.items():
        values = em.values(sc); reports[name] = sg.summary(values, g[tid], G)
        for m, v in values.items():
            arr[name + '|' + m] = v
    recall = np.take_along_axis(test[tid], tfirst['candidate_ids'], axis=1).sum(1) / test[tid].sum(1); arr['candidate_recall100'] = recall
    assert np.all(np.take_along_axis(x[tid], tfirst['candidate_ids'], axis=1) == 0)
    np.savez_compressed(path / 'test_arrays.npz', **arr)
    result = {'status': 'complete', 'dataset': dataset, 'seed': seed, 'arm': arm, 'models': reports,
              'candidate_recall100': float(np.mean([recall[g[tid] == j].mean() for j in range(G)])), 'seconds': time.time() - started}
    if arm == 'conditioned':
        old = json.loads((RECOVERED / f'survey_gcre_20260915/{dataset}/s{seed}/results.json').read_text())['models']
        pairs = {'linear_expert': 'linear_expert', 'bias_expert': 'bias_expert', 'conditioned_expert': 'conditioned_expert',
                 'generator': 'generator', 'constant': 'constant', 'reranker_conditioned': 'gcre'}
        result['september_comparison'] = {new: {'september': old[o]['ndcg@20']['macro'], 'refit': reports[new]['ndcg@20']['macro'],
                                                'difference': reports[new]['ndcg@20']['macro'] - old[o]['ndcg@20']['macro']} for new, o in pairs.items()}
    save(path / 'results.json', result)
    for p, h in receipt['source_hashes'].items():
        assert sha(ROOT / p) == h
    receipt.update(status='complete', phase='complete', seconds=time.time() - started, results_sha256=sha(path / 'results.json'),
                   test_arrays_sha256=sha(path / 'test_arrays.npz'))
    save(path / 'receipt.json', receipt)
    for f in path.glob('*.npy'):
        f.unlink()
    print('COMPLETE', dataset, seed, arm, {n: round(v['ndcg@20']['macro'], 6) for n, v in reports.items()}, round(result['seconds'], 1), 'sec', flush=True)


def boot(delta, draws=2000, seed=12093029):
    rng = np.random.default_rng(seed); n = len(delta)
    out = [delta[rng.integers(0, n, n)].mean() for _ in range(draws)]
    return [float(v) for v in np.quantile(out, [.005, .995])]


def summarise():
    record = {}
    for dataset in ('nnmb', 'nhanes'):
        per = []
        for d in sorted((OUT / dataset).glob('s*')):
            c, b = d / 'conditioned', d / 'blind'
            if not all((p / 'results.json').exists() for p in (c, b)):
                continue
            rc = json.loads((c / 'results.json').read_text()); rb = json.loads((b / 'results.json').read_text())
            with np.load(c / 'test_arrays.npz') as z:
                ca = {k: z[k].copy() for k in z.files}
            with np.load(b / 'test_arrays.npz') as z:
                ba = {k: z[k].copy() for k in z.files}
            assert np.array_equal(ca['user_id'], ba['user_id']) and np.array_equal(ca['group'], ba['group'])
            G = int(ca['group'].max()) + 1; grp = ca['group']
            macro = lambda v: float(np.mean([v[grp == j].mean() for j in range(G)]))
            # equal-group weights make the per-user mean of the weighted delta equal the macro delta
            w = np.zeros(len(grp));
            for j in range(G):
                w[grp == j] = len(grp) / (G * (grp == j).sum())
            sys_arr = {'conditioned': ca['reranker_conditioned|ndcg@20'], 'conditioned_constant': ca['constant|ndcg@20'],
                       'blind': ba['reranker_blind|ndcg@20'], 'blind_constant': ba['constant|ndcg@20'], 'frequency': ba['reranker_frequency|ndcg@20']}
            contrasts = {}
            for name, (a, bb) in {'conditioned_minus_blind': ('conditioned', 'blind'), 'conditioned_minus_frequency': ('conditioned', 'frequency'),
                                  'frequency_minus_blind': ('frequency', 'blind'), 'conditioned_reranker_minus_constant': ('conditioned', 'conditioned_constant'),
                                  'blind_reranker_minus_constant': ('blind', 'blind_constant')}.items():
                dlt = sys_arr[a] - sys_arr[bb]
                contrasts[name] = {'delta': macro(dlt), 'ci99': boot(dlt * w), 'group_delta': [float(dlt[grp == j].mean()) for j in range(G)]}
            per.append({'seed': rc['seed'], 'users': int(len(grp)), 'scores': {k: macro(v) for k, v in sys_arr.items()}, 'contrasts': contrasts,
                        'candidate_recall100': {'conditioned': rc['candidate_recall100'], 'blind': rb['candidate_recall100']},
                        'september_max_abs_difference': max(abs(v['difference']) for v in rc['september_comparison'].values())})
        if not per:
            continue
        summ = {'splits': len(per), 'score_means': {k: float(np.mean([p['scores'][k] for p in per])) for k in per[0]['scores']},
                'september_max_abs_difference': max(p['september_max_abs_difference'] for p in per)}
        for name in per[0]['contrasts']:
            dl = np.array([p['contrasts'][name]['delta'] for p in per])
            summ[name] = {'mean': float(dl.mean()), 'min': float(dl.min()), 'max': float(dl.max()), 'positive': int((dl > 0).sum()),
                          'intervals_above_zero': int(sum(p['contrasts'][name]['ci99'][0] > 0 for p in per)),
                          'intervals_below_zero': int(sum(p['contrasts'][name]['ci99'][1] < 0 for p in per)), 'n': len(per)}
        record[dataset] = {'per_split': per, 'summary': summ}
    (OUT / 'summary.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
    for ds, r in record.items():
        s = r['summary']; print(ds, 'splits', s['splits'], {k: round(v, 6) for k, v in s['score_means'].items()}, 'Sept max abs diff', s['september_max_abs_difference'])
        for name in ('conditioned_minus_blind', 'conditioned_minus_frequency', 'frequency_minus_blind', 'conditioned_reranker_minus_constant', 'blind_reranker_minus_constant'):
            c = s[name]; print('   %-38s mean %+.6f min %+.6f max %+.6f pos %d/%d CI>0 %d CI<0 %d' % (name, c['mean'], c['min'], c['max'], c['positive'], c['n'], c['intervals_above_zero'], c['intervals_below_zero']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['nnmb', 'nhanes'])
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(42, 52)))
    ap.add_argument('--arms', nargs='+', default=['conditioned', 'blind'])
    ap.add_argument('--summarise', action='store_true')
    a = ap.parse_args()
    if a.summarise:
        return summarise()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required before fitting')
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True); ps.DEVICE = DEV; ps.device_gate()
    for seed in a.seeds:
        for arm in a.arms:
            run(a.dataset, seed, arm)
    print('DATASET COMPLETE', a.dataset, flush=True)


if __name__ == '__main__':
    main()
