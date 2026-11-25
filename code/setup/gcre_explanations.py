"""Explanation checks (plan task W10): attribution, faithfulness, counterfactuals, uncertainty proxy, bias audit."""
from __future__ import annotations
import itertools
import json
import platform
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import torch
import gcre_partition_data as pdata
import learned_fusion_experiment as run
from learned_recipe_fusion import inputs, rerank_scores
from gcre_tuned_base_experiment import load_bases as load_cond

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/gcre_explanations_20261115'
PROTOCOL = 'docs/GCRE_EXPLANATIONS_2026-11-15/PROTOCOL.md'
SEED = 12093021
PAR = ROOT / f'output/gcre_partitions_20261115/s{SEED}'
base = run.screen.base; sha = base.sha; GROUPS = base.GROUPS
BLOCKS = {'expert reciprocal ranks': range(0, 3), 'expert z-scores': range(3, 6), 'query descriptors': range(6, 19),
          'global popularity': range(19, 20), 'group frequency': range(20, 21), 'group indicators': range(21, 31)}


def top20(scores, q):
    return np.argsort(-np.where(q > 0, -np.inf, scores), axis=-1, kind='stable')[..., :20]


def main():
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True); started = time.perf_counter()
    save = lambda p, o: p.write_text(json.dumps(o, indent=2, allow_nan=False, ensure_ascii=False), encoding='utf-8')
    rec = dict(source_hashes={p: sha(ROOT / p) for p in ['setup/gcre_explanations.py', PROTOCOL]},
               parent={'conditioned_verification': sha(PAR / 'conditioned/partition_verification.json')},
               environment=dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, torch=torch.__version__))
    torch.set_num_threads(4)
    x, g, fam, parts, vocab, audit = pdata.prepare(SEED); train, val, test = parts
    learned = PAR / 'conditioned/learned'
    cond = load_cond(learned, 'full', x.shape[1]); matrices = cond[0]
    sel = json.loads((learned / 'selections.json').read_text())['models']; ranker = joblib.load(learned / 'reranker.joblib'); eta = sel['reranker']['selected']['eta']
    tq, tt = base.queries(x[test], SEED + 2000); gt = g[test]
    ex = [run.ease_predict(matrices, tq, gt)] + [np.mean([run.screen.predict(m, tq, gt) for m in cond[1][a]], axis=0) for a in ('bias', 'conditioned')]
    pack = inputs(ex, tq, gt, x[train], g[train]); full = rerank_scores(ranker, pack, eta)
    nd = base.metrics(full, tq, tt)['ndcg@20']
    with np.load(learned / 'test_arrays.npz') as z:
        assert np.allclose(nd, z['reranker|ndcg@20'], atol=1e-7), 'saved reranker not reproduced'
    macro = lambda v, grp=gt: base.macro(v, grp)
    # ---- 1b. reranker block permutation importance
    rng = np.random.default_rng(12093041); n = len(tq); imp = {}
    base_macro = macro(nd)
    for name, cols in BLOCKS.items():
        drops = []
        for _ in range(5):
            cf = pack['candidate_features'].copy(); flat = cf.reshape(n * 100, 31); perm = rng.permutation(n * 100)
            flat[:, list(cols)] = flat[perm][:, list(cols)]
            p2 = dict(pack); p2['candidate_features'] = flat.reshape(n, 100, 31)
            drops.append(base_macro - macro(base.metrics(rerank_scores(ranker, p2, eta), tq, tt)['ndcg@20']))
        imp[name] = dict(mean_drop=float(np.mean(drops)), sd=float(np.std(drops)))
        print('PERM', name, round(imp[name]['mean_drop'], 5), flush=True)
    # ---- sample for linear checks
    srng = np.random.default_rng(12093042)
    sample = np.concatenate([srng.choice(np.flatnonzero(gt == k), size=min(100, int((gt == k).sum())), replace=False) for k in range(10)])
    lin = lambda q, k: q @ matrices[k]
    fa = dict(attr_overlap=[], rand_overlap=[], attr_ndcg=[], rand_ndcg=[], comp={1: [], 2: [], 3: []}, suff={1: [], 2: [], 3: []})
    cfs = []; exactness = []
    rrng = np.random.default_rng(12093043)
    for i in sample:
        q = tq[i].copy(); t = tt[i]; k = int(gt[i]); B = matrices[k]
        obs = np.flatnonzero(q); s0 = lin(q, k); top = top20(s0, q)
        contrib = B[obs][:, top].sum(1)                               # a_i over the original top 20
        exactness.append(abs(contrib.sum() - s0[top].sum()))
        order = obs[np.argsort(-contrib, kind='stable')]
        def curve(seq):
            ov = []; ndv = []; qq = q.copy()
            for j in seq[:5]:
                qq[j] = 0
                if qq.sum() == 0:
                    break
                tp = top20(lin(qq, k), qq); ov.append(len(set(tp) & set(top)) / 20)
                ndv.append(float(base.metrics(lin(qq, k)[None], qq[None], t[None])['ndcg@20'][0]))
            return ov, ndv
        o, d = curve(order); fa['attr_overlap'].append(np.mean(o) if o else np.nan); fa['attr_ndcg'].append(np.mean(d) if d else np.nan)
        ro = []; rd = []
        for _ in range(20):
            o2, d2 = curve(rrng.permutation(obs)); ro.append(np.mean(o2) if o2 else np.nan); rd.append(np.mean(d2) if d2 else np.nan)
        fa['rand_overlap'].append(np.nanmean(ro)); fa['rand_ndcg'].append(np.nanmean(rd))
        mass = s0[top].sum()
        for kk in (1, 2, 3):
            if len(obs) > kk:
                qq = q.copy(); qq[order[:kk]] = 0; fa['comp'][kk].append(float((mass - lin(qq, k)[top].sum()) / abs(mass)))
                qk = np.zeros_like(q); qk[order[:kk]] = 1; fa['suff'][kk].append(float(lin(qk, k)[top].sum() / mass))
        # ---- 3. counterfactual on top-1
        top1 = top[0]; found = None; certified = False
        for size in (1, 2):
            for combo in itertools.combinations(obs, size):
                if len(obs) - size < 1:
                    continue
                qq = q.copy(); qq[list(combo)] = 0
                if top20(lin(qq, k), qq)[0] != top1:
                    found = size; certified = True; break
            if found:
                break
        if not found:
            for size in range(3, 6):
                if len(obs) - size < 1:
                    break
                qq = q.copy(); qq[order[:size]] = 0
                if top20(lin(qq, k), qq)[0] != top1:
                    found = size; break
        cfs.append(dict(size=found, certified=certified, observed=int(len(obs)), proximity=(found / len(obs)) if found else None))
    sizes = [c['size'] for c in cfs]
    faith = dict(n_queries=int(len(sample)), attribution_exactness_max_abs=float(max(exactness)),
                 mean_top20_overlap_after_deletion=dict(attribution_order=float(np.nanmean(fa['attr_overlap'])), random_order=float(np.nanmean(fa['rand_overlap']))),
                 mean_ndcg20_after_deletion=dict(attribution_order=float(np.nanmean(fa['attr_ndcg'])), random_order=float(np.nanmean(fa['rand_ndcg']))),
                 share_queries_attribution_faster_than_random=float(np.nanmean(np.array(fa['attr_overlap']) < np.array(fa['rand_overlap']))),
                 comprehensiveness={k: float(np.mean(v)) for k, v in fa['comp'].items()}, sufficiency={k: float(np.mean(v)) for k, v in fa['suff'].items()})
    cf = dict(size_distribution={str(s): int(sizes.count(s)) for s in sorted(set(s for s in sizes if s))}, no_flip_within_5=int(sizes.count(None)),
              certified_minimal_share=float(np.mean([c['certified'] for c in cfs])),
              median_proximity=float(np.median([c['proximity'] for c in cfs if c['proximity'] is not None])))
    # ---- 4. uncertainty proxy
    unc = {}
    a = ROOT / 'output/gcre_source_20261029/conditioned/learned/test_arrays.npz'; b = ROOT / 'output/gcre_repeat_20261029/conditioned/learned/test_arrays.npz'
    with np.load(a) as za, np.load(b) as zb:
        assert np.array_equal(za['family'], zb['family'])
        da = za['reranker|ndcg@20'] - zb['reranker|ndcg@20']
        unc['archanaskitchen_two_fits'] = dict(mean_abs_query_ndcg_difference=float(np.abs(da).mean()), sd_query_difference=float(da.std()),
                                               share_queries_identical=float((da == 0).mean()), macro_difference=float(base.macro(da, za['group'])))
    comp = json.loads((ROOT / 'output/gcre_partitions_20261115/comparison.json').read_text())
    per_cuisine = {}
    for gname in GROUPS:
        vals = []
        for s in pdata.SEEDS:
            r = json.loads((ROOT / f'output/gcre_partitions_20261115/s{s}/conditioned/learned/results.json').read_text())
            vals.append(r['models']['reranker']['ndcg@20']['groups'][gname])
        per_cuisine[gname] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)), min=float(min(vals)), max=float(max(vals)))
    unc['per_cuisine_across_partitions'] = per_cuisine
    # ---- 5. bias audit on s12093021
    with np.load(PAR / 'blind/learned/test_arrays.npz') as z:
        blind = z['reranker|ndcg@20'].copy()
    support = x[train].sum(0); qlen = tq.sum(1)
    sources = np.array(audit['source_sites'])[test]
    audit_out = {'by_cuisine': {GROUPS[k]: dict(n=int((gt == k).sum()), gcre=float(nd[gt == k].mean()), blind=float(blind[gt == k].mean())) for k in range(10)}}
    terc = np.quantile(qlen, [1 / 3, 2 / 3]); lab = np.digitize(qlen, terc)
    audit_out['by_query_length_tercile'] = {str(t): dict(n=int((lab == t).sum()), observed_range=[int(qlen[lab == t].min()), int(qlen[lab == t].max())],
                                                         gcre=float(nd[lab == t].mean()), blind=float(blind[lab == t].mean())) for t in range(3)}
    tsup = np.array([support[np.flatnonzero(r)].mean() for r in tt]); tt_terc = np.quantile(tsup, [1 / 3, 2 / 3]); lab2 = np.digitize(tsup, tt_terc)
    audit_out['by_mean_training_support_of_hidden_items_tercile'] = {str(t): dict(n=int((lab2 == t).sum()), gcre=float(nd[lab2 == t].mean()), blind=float(blind[lab2 == t].mean())) for t in range(3)}
    top_src = [s for s, _ in sorted(((s, int((sources == s).sum())) for s in set(sources)), key=lambda z: -z[1])[:5]]
    audit_out['by_publisher_top5'] = {s: dict(n=int((sources == s).sum()), gcre=float(nd[sources == s].mean()), blind=float(blind[sources == s].mean())) for s in top_src}
    result = dict(partition=SEED, reranker_block_permutation_importance=imp, reranker_test_macro=base_macro, linear_faithfulness=faith,
                  linear_counterfactual=cf, uncertainty_proxy=unc, bias_audit=audit_out)
    save(OUT / 'results.json', result)
    rec.update(status='complete', seconds=time.perf_counter() - started, results_sha256=sha(OUT / 'results.json')); save(OUT / 'receipt.json', rec)
    print(json.dumps({k: v for k, v in result.items() if k not in ('uncertainty_proxy', 'bias_audit')}, indent=1)[:3500])


if __name__ == '__main__':
    main()
