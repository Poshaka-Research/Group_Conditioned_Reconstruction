"""Independent comparison and replay for the new-partition study. No fitting.

For every completed seed: re-derives metrics for the frequency arm from its saved
model with a second metric implementation, recomputes all paired contrasts from
the saved per-query arrays, and bootstraps families. Writes one summary file.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import gcre_partition_data as pdata
import gcre_partition_frequency as pfreq

ROOT = Path(__file__).resolve().parents[1]
run = pfreq.run
GROUPS = run.screen.base.GROUPS
sha = pfreq.sha


def ndcg20(scores, query, target):
    """Second implementation, independent of indic_completion.metrics."""
    s = np.where(query > 0, -np.inf, np.asarray(scores, dtype=np.float64))
    top = np.argsort(-s, axis=1, kind='stable')[:, :20]
    hits = np.take_along_axis(target, top, axis=1)
    disc = 1 / np.log2(np.arange(2, 22))
    total = target.sum(1).astype(int)
    ideal = np.array([disc[:min(20, n)].sum() for n in total])
    return (hits * disc).sum(1) / ideal


def macro(v, group):
    return float(np.mean([v[group == i].mean() for i in range(10)]))


def bootstrap(delta, group, family, draws=2000, seed=12093029):
    names, inv = np.unique(family, return_inverse=True)
    num = np.zeros((len(names), 10)); den = np.zeros_like(num)
    np.add.at(num, (inv, group), delta); np.add.at(den, (inv, group), 1)
    rng = np.random.default_rng(seed); out = []
    for _ in range(draws):
        ix = rng.integers(0, len(names), len(names)); d = den[ix].sum(0)
        if (d > 0).all():
            out.append((num[ix].sum(0) / d).mean())
    lo, hi = np.quantile(out, [.005, .995])
    per = {GROUPS[i]: float(delta[group == i].mean()) for i in range(10)}
    return dict(delta=macro(delta, group), ci99=[float(lo), float(hi)], draws=len(out),
                worst_group=min(per.values()), positive_groups=int(sum(v > 0 for v in per.values())), group_delta=per)


def one_seed(seed: int, root: Path) -> dict:
    checks = 0
    def check(cond, name):
        nonlocal checks
        if not cond:
            raise AssertionError(f'{seed}: {name}')
        checks += 1
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    base = root / f's{seed}'
    arrays = {}
    for arm in ('conditioned', 'blind'):
        v = read(base / arm / 'partition_verification.json')
        check(v['status'] == 'passed' and v['seed'] == seed and v['arm'] == arm, arm + ' verified')
        for rel, h in v['artifact_hashes'].items():
            check(sha(base / arm / rel) == h, f'{arm} artifact {rel}')
        with np.load(base / arm / 'learned/test_arrays.npz', allow_pickle=False) as z:
            arrays[arm] = {k: z[k].copy() for k in z.files}
    fr = read(base / 'frequency/receipt.json'); fres = read(base / 'frequency/results.json'); fsel = read(base / 'frequency/selection.json')
    check(fr['status'] == 'complete', 'frequency complete')
    for name, key in (('results.json', 'results_sha256'), ('test_arrays.npz', 'test_arrays_sha256'),
                      ('reranker.joblib', 'model_sha256'), ('selection.json', 'selection_sha256')):
        check(sha(base / 'frequency' / name) == fr[key], 'frequency hash ' + name)
    check(fsel['selected'] == max(fsel['curve'], key=lambda c: c['score']), 'frequency first-max selection')
    check(len(fsel['curve']) == 100, 'frequency grid size')
    with np.load(base / 'frequency/test_arrays.npz', allow_pickle=False) as z:
        freq = {k: z[k].copy() for k in z.files}
    fam = arrays['conditioned']['family']; group = arrays['conditioned']['group']
    for other in (arrays['blind'], freq):
        check(np.array_equal(other['family'], fam) and np.array_equal(other['group'], group), 'row alignment')
    # Replay the frequency arm from its saved model with the second metric implementation.
    x, g, family, parts, vocab, audit = pdata.prepare(seed); train, val, test = parts
    check(np.array_equal(family[test], fam) and np.array_equal(g[test], group), 'partition replay alignment')
    tq, tt = run.screen.base.queries(x[test], seed + 2000)
    ts = pfreq.base_scores(base / 'blind/learned', 'full', x, tq, g[test])
    tp = pfreq.make_pack(ts, tq, g[test], x[train], g[train], fsel['selected']['gamma'])
    model = joblib.load(base / 'frequency/reranker.joblib')
    replay = ndcg20(pfreq.score_candidates(model, tp, fsel['selected']['eta']), tq, tt)
    check(np.allclose(replay, freq['frequency|ndcg@20'], rtol=0, atol=1e-7), 'frequency score replay')
    check(abs(macro(replay, group) - fres['frequency']['ndcg@20']['macro']) < 1e-7, 'frequency macro replay')
    cond = arrays['conditioned']; blind = arrays['blind']
    res = {a: read(base / a / 'learned/results.json') for a in ('conditioned', 'blind')}
    sel = {a: read(base / a / 'learned/selections.json')['models'] for a in ('conditioned', 'blind')}
    for a, arr in (('conditioned', cond), ('blind', blind)):
        for m in ('reranker', 'constant'):
            check(abs(macro(arr[m + '|ndcg@20'], group) - res[a]['models'][m]['ndcg@20']['macro']) < 1e-7, f'{a} {m} macro')
    contrasts = {
        'primary_conditioned_minus_blind': bootstrap(cond['reranker|ndcg@20'] - blind['reranker|ndcg@20'], group, fam),
        'conditioned_minus_frequency': bootstrap(cond['reranker|ndcg@20'] - freq['frequency|ndcg@20'], group, fam),
        'frequency_minus_blind': bootstrap(freq['frequency|ndcg@20'] - blind['reranker|ndcg@20'], group, fam),
        'conditioned_reranker_minus_constant': bootstrap(cond['reranker|ndcg@20'] - cond['constant|ndcg@20'], group, fam),
        'blind_reranker_minus_constant': bootstrap(blind['reranker|ndcg@20'] - blind['constant|ndcg@20'], group, fam),
        'constant_conditioned_minus_blind': bootstrap(cond['constant|ndcg@20'] - blind['constant|ndcg@20'], group, fam),
    }
    saved = res['conditioned']['contrasts']['reranker']
    check(abs(saved['delta'] - contrasts['conditioned_reranker_minus_constant']['delta']) < 1e-12, 'saved contrast delta')
    check(np.allclose(saved['ci99'], contrasts['conditioned_reranker_minus_constant']['ci99'], atol=1e-12, rtol=0), 'saved contrast interval')
    scores = {'conditioned_reranker': macro(cond['reranker|ndcg@20'], group), 'conditioned_constant': macro(cond['constant|ndcg@20'], group),
              'blind_reranker': macro(blind['reranker|ndcg@20'], group), 'blind_constant': macro(blind['constant|ndcg@20'], group),
              'frequency_control': macro(freq['frequency|ndcg@20'], group)}
    return dict(seed=seed, test_recipes=int(len(group)), test_families=int(len(set(fam))),
                group_counts={GROUPS[i]: int((group == i).sum()) for i in range(10)}, vocabulary=len(vocab),
                scores=scores, contrasts=contrasts,
                selections={'conditioned_constant_weights': sel['conditioned']['constant']['selected']['weights'],
                            'conditioned_reranker': {k: sel['conditioned']['reranker']['selected'][k] for k in ('leaves', 'iterations', 'eta')},
                            'blind_constant_weights': sel['blind']['constant']['selected']['weights'],
                            'blind_reranker': {k: sel['blind']['reranker']['selected'][k] for k in ('leaves', 'iterations', 'eta')},
                            'frequency': fsel['selected']},
                candidate_recall100={'conditioned': res['conditioned']['candidate_recall100'], 'blind': res['blind']['candidate_recall100'],
                                     'frequency': fres['candidate_diagnostics']['candidate_recall100']},
                advancement_rule_reranker_vs_constant=bool(saved['delta'] >= .003 and saved['ci99'][0] > 0 and
                                                           contrasts['conditioned_reranker_minus_constant']['worst_group'] >= -.005),
                checks=checks)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    args = ap.parse_args(); root = args.root.resolve()
    out = root / 'comparison.json'
    if out.exists():
        raise SystemExit('Refusing overwrite')
    seeds = [s for s in pdata.SEEDS if (root / f's{s}/frequency/receipt.json').exists()]
    per = [one_seed(s, root) for s in seeds]
    summary = {}
    for name in per[0]['contrasts']:
        d = np.array([p['contrasts'][name]['delta'] for p in per])
        lo = np.array([p['contrasts'][name]['ci99'][0] for p in per])
        hi = np.array([p['contrasts'][name]['ci99'][1] for p in per])
        summary[name] = dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()), sd_across_partitions=float(d.std(ddof=1)) if len(d) > 1 else None,
                             positive=int((d > 0).sum()), intervals_above_zero=int((lo > 0).sum()), intervals_below_zero=int((hi < 0).sum()), n=len(d))
    score_means = {k: float(np.mean([p['scores'][k] for p in per])) for k in per[0]['scores']}
    record = dict(seeds=seeds, complete=len(seeds) == len(pdata.SEEDS), per_seed=per, summary=summary, score_means=score_means,
                  note='Partitions overlap and reuse previously inspected recipes; across-partition statistics are descriptive, not independent replications.',
                  source_sha256=sha(Path(__file__).resolve()), total_checks=int(sum(p['checks'] for p in per)))
    out.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(dict(seeds=seeds, summary=summary, score_means=score_means, checks=record['total_checks']), indent=1))


if __name__ == '__main__':
    main()
