"""Beyond-accuracy metrics and the cost of hard allergen filtering (docs/GCRE_BEYOND_ACCURACY_2026-11-16/PROTOCOL.md)."""
from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
import joblib
import numpy as np
import pyarrow.parquet as pq
import torch
import gcre_partition_data as pdata
import gcre_constraint_metrics as gcm
import gcre_linear_axis as la

ROOT = gcm.ROOT; run = gcm.run; base = gcm.base; sha = base.sha
PROTOCOL = 'docs/GCRE_BEYOND_ACCURACY_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_beyond_accuracy.py', 'setup/gcre_constraint_metrics.py', 'setup/gcre_partition_data.py', 'code/learned_recipe_fusion.py', PROTOCOL]
OUT = ROOT / 'output/gcre_beyond_accuracy_20261116'
SYSTEMS = ('popularity', 'blind_reranker', 'conditioned_constant', 'complete_gcre')


def rebuild(seed, x, g, fam, train, test, tq, tt):
    sc = {'popularity': np.broadcast_to(x[train].sum(0), tq.shape).astype(float)}
    for arm in ('blind', 'conditioned'):
        learned = gcm.PART / f's{seed}/{arm}/learned'
        assert gcm.read(gcm.PART / f's{seed}/{arm}/partition_verification.json')['status'] == 'passed'
        sel = gcm.read(learned / 'selections.json')['models']
        with np.load(learned / 'test_arrays.npz', allow_pickle=False) as z:
            saved = {k: z[k].copy() for k in ('constant|ndcg@20', 'reranker|ndcg@20', 'family', 'group')}
        assert np.array_equal(saved['family'], fam[test]) and np.array_equal(saved['group'], g[test])
        loader = gcm.load_blind if arm == 'blind' else gcm.load_conditioned
        bases = loader(learned, 'full', x.shape[1])
        s3 = [run.ease_predict(bases[0], tq, g[test])] + [np.mean([run.screen.predict(m, tq, g[test]) for m in bases[1][a]], axis=0) for a in ('bias', 'conditioned')]
        pack = (gcm.blind_inputs if arm == 'blind' else gcm.inputs)(s3, tq, g[test], x[train], g[train])
        rs = gcm.rerank_scores(joblib.load(learned / 'reranker.joblib'), pack, sel['reranker']['selected']['eta'])
        cs = pack['rr'] @ np.array(sel['constant']['selected']['weights'])
        for name, s in (('reranker', rs), ('constant', cs)):
            assert np.allclose(base.metrics(s, tq, tt)['ndcg@20'], saved[name + '|ndcg@20'], rtol=0, atol=1e-7), (seed, arm, name)
        if arm == 'blind':
            sc['blind_reranker'] = rs
        else:
            sc['conditioned_constant'] = cs; sc['complete_gcre'] = rs
    return sc


def gini(counts):
    c = np.sort(counts.astype(float)); n = len(c)
    return float((2 * np.arange(1, n + 1) - n - 1) @ c / (n * c.sum())) if c.sum() > 0 else 0.0


def beyond(sc, x, g, train, test, tq, tt):
    cnt = x[train].sum(0); ntr = len(train); V = x.shape[1]
    head = np.zeros(V, bool); head[np.argsort(-cnt, kind='stable')[:int(np.ceil(.2 * V))]] = True
    info = -np.log2((cnt + 1) / (ntr + 1))
    typ = np.zeros((10, V), bool)
    for k in range(10):
        typ[k, np.argsort(-x[train][g[train] == k].sum(0), kind='stable')[:50]] = True
    gt = g[test]; tail_t = tt * (~head)[None]; has_tail = tail_t.sum(1) > 0
    target_typ = (tt * typ[gt]).sum(1) / tt.sum(1)
    per_q = {}; per_set = {}
    for s in SYSTEMS:
        top = gcm.top20(sc[s], tq)
        cts = np.bincount(top.ravel(), minlength=V)
        per_set[s] = dict(coverage=float((cts > 0).mean()), gini=gini(cts))
        hits_tail = np.take_along_axis(tail_t, top, 1).sum(1)
        per_q[s] = dict(novelty=info[top].mean(1),
                        tail_recall=np.where(has_tail, hits_tail / np.maximum(tail_t.sum(1), 1), np.nan),
                        typical_share=typ[gt][np.arange(len(gt))[:, None], top].mean(1))
        per_q[s]['typicality_gap'] = per_q[s]['typical_share'] - target_typ
    return per_q, per_set, target_typ, has_tail


def filtering(sc, rids, x, vocab, tq, tt, g, fam, test, cm, absent):
    classes = cm['ingredient_classes']
    included = [a for a, v in cm['validation'].items() if v['included'] and a != 'MEAT']
    out = {}; arrays = {}
    for a in included:
        member = np.array([a in classes.get(v, []) for v in vocab])
        mask = np.array([r in absent[a] for r in rids])
        if mask.sum() < 30:
            continue
        q, t = tq[mask], tt[mask]; gg = g[test][mask]; ff = fam[test][mask]
        removed = (t * member[None]).sum() / t.sum()
        res = dict(population=int(mask.sum()), targets_removed_share=float(removed),
                   recipes_with_removed_target=int(((t * member[None]).sum(1) > 0).sum()))
        for s in SYSTEMS:
            s0 = sc[s][mask]; s1 = np.where(member[None], -np.inf, s0)
            n0 = base.metrics(s0, q, t)['ndcg@20']; n1 = base.metrics(s1, q, t)['ndcg@20']
            exposed = member[gcm.top20(s0, q)].any(1)
            res[s] = dict(ndcg_unfiltered=float(n0.mean()), ndcg_filtered=float(n1.mean()), delta=float((n1 - n0).mean()),
                          ci99=gcm.boot(n1 - n0, gg, ff), exposure_prevented=float(exposed.mean()))
            arrays[f'{a}__{s}__delta'] = n1 - n0
        arrays[f'{a}__family'] = ff; arrays[f'{a}__group'] = gg
        out[a] = res
    return out, arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
    if a.verify:
        return verify()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    cm = gcm.read(gcm.OUT / 'class_map.json'); assert cm['status'] == 'complete'
    rows, items, family_all, audit = pdata.load_union(); idset = {int(r['recipe_id']) for r in rows}
    lab = pq.read_table(gcm.LABELS, columns=['recipe_id', 'allergen', 'status']); absent = defaultdict(set)
    for rid, al, st in zip(lab['recipe_id'].to_pylist(), lab['allergen'].to_pylist(), lab['status'].to_pylist()):
        if st == 'absent' and rid in idset:
            absent[al].add(str(rid))
    OUT.mkdir(parents=True)
    receipt = dict(status='running', source_hashes={p: sha(ROOT / p) for p in SOURCES}, class_map_sha256=sha(gcm.OUT / 'class_map.json'), labels_sha256=sha(gcm.LABELS),
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__))
    gcm.save(OUT / 'receipt.json', receipt); t0 = time.perf_counter(); recs = []
    try:
        torch.set_num_threads(4)
        for seed in pdata.SEEDS:
            x, g, fam, parts, vocab, paudit = pdata.prepare(seed); train, val, test = parts
            rids = np.array([str(r) for r in np.array(paudit['recipe_ids'])[test]])
            tq, tt = base.queries(x[test], seed + 2000)
            sc = rebuild(seed, x, g, fam, train, test, tq, tt)
            per_q, per_set, target_typ, has_tail = beyond(sc, x, g, train, test, tq, tt)
            gt = g[test]; ft = fam[test]; contr = {}
            for comp in ('complete_gcre', 'conditioned_constant'):
                for m in ('novelty', 'tail_recall', 'typical_share', 'typicality_gap'):
                    d = per_q[comp][m] - per_q['blind_reranker'][m]; ok = ~np.isnan(d)
                    if m == 'typicality_gap':
                        d = np.abs(per_q[comp][m]) - np.abs(per_q['blind_reranker'][m])
                    contr[f'{comp}_minus_blind__{m}'] = la.boot(d[ok], gt[ok], ft[ok], 10)
            filt, farr = filtering(sc, rids, x, vocab, tq, tt, g, fam, test, cm, absent)
            rec = dict(seed=seed, set_level=per_set,
                       query_level={s: {m: float(np.nanmean(v)) for m, v in per_q[s].items()} for s in SYSTEMS},
                       target_typical_share=float(target_typ.mean()), queries_with_tail_target=int(has_tail.sum()), queries=int(len(test)),
                       contrasts=contr, filtering=filt)
            gcm.save(OUT / f'seed{seed}.json', rec); recs.append(rec)
            np.savez_compressed(OUT / f'seed{seed}_arrays.npz', group=gt, family=ft, target_typical=target_typ,
                                **{f'{s}__{m}': v for s in SYSTEMS for m, v in per_q[s].items()}, **farr)
            print('SEED', seed, json.dumps({s: rec['set_level'][s] | rec['query_level'][s] for s in SYSTEMS})[:900], flush=True)
            print('  filter', {k: (v['population'], round(v['targets_removed_share'], 4), round(v['complete_gcre']['delta'], 5), round(v['complete_gcre']['exposure_prevented'], 3)) for k, v in filt.items()}, flush=True)
        summ = dict(seeds=list(pdata.SEEDS))
        summ['set_level_mean'] = {s: {m: float(np.mean([r['set_level'][s][m] for r in recs])) for m in ('coverage', 'gini')} for s in SYSTEMS}
        summ['set_level_conditioned_gt_blind'] = {f'{s}_{m}': int(sum(r['set_level'][s][m] > r['set_level']['blind_reranker'][m] for r in recs))
                                                  for s in ('complete_gcre', 'conditioned_constant') for m in ('coverage', 'gini')}
        summ['query_level_mean'] = {s: {m: float(np.mean([r['query_level'][s][m] for r in recs])) for m in recs[0]['query_level'][s]} for s in SYSTEMS}
        summ['target_typical_share_mean'] = float(np.mean([r['target_typical_share'] for r in recs]))
        summ['contrasts'] = {k: dict(mean=float(np.mean([r['contrasts'][k]['delta'] for r in recs])),
                                     above=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in recs)), below=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in recs)))
                             for k in recs[0]['contrasts']}
        summ['filtering'] = {}
        for c in recs[0]['filtering']:
            if all(c in r['filtering'] for r in recs):
                e = dict(population_mean=float(np.mean([r['filtering'][c]['population'] for r in recs])),
                         targets_removed_share_mean=float(np.mean([r['filtering'][c]['targets_removed_share'] for r in recs])))
                for s in SYSTEMS:
                    e[s] = dict(delta_mean=float(np.mean([r['filtering'][c][s]['delta'] for r in recs])),
                                below_zero=int(sum(r['filtering'][c][s]['ci99'][1] < 0 for r in recs)), above_zero=int(sum(r['filtering'][c][s]['ci99'][0] > 0 for r in recs)),
                                exposure_prevented_mean=float(np.mean([r['filtering'][c][s]['exposure_prevented'] for r in recs])))
                summ['filtering'][c] = e
        gcm.save(OUT / 'summary.json', summ)
        for rel, h in receipt['source_hashes'].items():
            assert sha(ROOT / rel) == h
        receipt['status'] = 'complete'
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - t0; gcm.save(OUT / 'receipt.json', receipt)
    print(json.dumps(summ, indent=1)[:6000])


def verify():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0; assert gcm.read(OUT / 'receipt.json')['status'] == 'complete'
    for seed in pdata.SEEDS:
        r = gcm.read(OUT / f'seed{seed}.json')
        with np.load(OUT / f'seed{seed}_arrays.npz') as z:
            gt, ft = z['group'], z['family']
            for comp in ('complete_gcre', 'conditioned_constant'):
                for m in ('novelty', 'tail_recall', 'typical_share', 'typicality_gap'):
                    d = z[f'{comp}__{m}'] - z[f'blind_reranker__{m}']
                    if m == 'typicality_gap':
                        d = np.abs(z[f'{comp}__{m}']) - np.abs(z[f'blind_reranker__{m}'])
                    ok = ~np.isnan(d); rep = la.boot(d[ok], gt[ok], ft[ok], 10); ref = r['contrasts'][f'{comp}_minus_blind__{m}']
                    assert abs(rep['delta'] - ref['delta']) < 1e-12 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-12); n += 1
            for c, v in r['filtering'].items():
                for s in SYSTEMS:
                    d = z[f'{c}__{s}__delta']; assert abs(d.mean() - v[s]['delta']) < 1e-12
                    assert np.allclose(gcm.boot(d, z[f'{c}__group'], z[f'{c}__family']), v[s]['ci99'], atol=1e-12); n += 1
    gcm.save(dest, dict(status='passed', checks=n, scope='interval and mean replay of every query-level contrast and every filtering delta from saved per-query arrays; top-20 rebuilds were checked against the saved NDCG arrays during the run'))
    print('verification passed', n)


if __name__ == '__main__':
    main()
