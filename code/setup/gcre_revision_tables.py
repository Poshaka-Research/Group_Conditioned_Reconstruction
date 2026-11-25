"""Join the five-partition GCRE study with the SVD-AE baseline on identical recipes. No fitting.

Reads saved per-query arrays only; writes one JSON and one Markdown table file.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import gcre_partition_data as pdata
from gcre_partition_compare import bootstrap, macro, GROUPS, sha

ROOT = Path(__file__).resolve().parents[1]
PART = ROOT / 'output/gcre_partitions_20261115'
SVD = ROOT / 'output/gcre_svdae_20261115'
SYSTEMS = [('Global-free anchor: pooled EASE', 'svd', 'pooled_ease'),
           ('SVD-AE pooled, paper rank grid', 'svd', 'svdae_pooled_paper_grid'),
           ('SVD-AE pooled, extended rank grid', 'svd', 'svdae_pooled_extended_grid'),
           ('SVD-AE group-local', 'svd', 'svdae_group_local'),
           ('GCRE blind, constant fusion', 'blind', 'constant'),
           ('GCRE blind, reranker', 'blind', 'reranker'),
           ('Frequency control', 'freq', 'frequency'),
           ('GCRE conditioned, constant fusion', 'cond', 'constant'),
           ('GCRE conditioned, reranker', 'cond', 'reranker')]


def load(seed: int) -> dict:
    out = {}
    for key, path in (('cond', PART / f's{seed}/conditioned/learned/test_arrays.npz'),
                      ('blind', PART / f's{seed}/blind/learned/test_arrays.npz'),
                      ('freq', PART / f's{seed}/frequency/test_arrays.npz'),
                      ('svd', SVD / f's{seed}_arrays.npz')):
        with np.load(path, allow_pickle=False) as z:
            out[key] = {k: z[k].copy() for k in z.files}
    fam, group = out['cond']['family'], out['cond']['group']
    for key in ('blind', 'freq', 'svd'):
        if not (np.array_equal(out[key]['family'], fam) and np.array_equal(out[key]['group'], group)):
            raise ValueError(f'{seed}: row alignment mismatch for {key}')
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'docs/GCRE_PARTITIONS_2026-11-15/revision_tables.json')
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit('Refusing overwrite')
    comparison = json.loads((PART / 'comparison.json').read_text(encoding='utf-8'))
    if not comparison['complete']:
        raise SystemExit('Partition comparison is not complete')
    for name in ('verification.json',):
        if json.loads((SVD / name).read_text(encoding='utf-8'))['status'] != 'passed':
            raise SystemExit('SVD-AE output not verified')
    per = []; scores = {label: [] for label, _, _ in SYSTEMS}; recall = {label: [] for label, _, _ in SYSTEMS}
    contrasts = {'conditioned_reranker_minus_svdae_group_local': [], 'conditioned_reranker_minus_svdae_pooled_extended': [],
                 'svdae_group_local_minus_svdae_pooled_extended': [], 'blind_reranker_minus_svdae_pooled_extended': []}
    for seed in pdata.SEEDS:
        a = load(seed); fam, group = a['cond']['family'], a['cond']['group']
        row = dict(seed=seed, test_recipes=int(len(group)))
        for label, src, key in SYSTEMS:
            v = a[src][f'{key}|ndcg@20']; r = a[src].get(f'{key}|recall@20')
            scores[label].append(macro(v, group)); row[label] = scores[label][-1]
            if r is not None:
                recall[label].append(macro(r, group))
        g = lambda src, key: a[src][f'{key}|ndcg@20']
        pairs = {'conditioned_reranker_minus_svdae_group_local': g('cond', 'reranker') - g('svd', 'svdae_group_local'),
                 'conditioned_reranker_minus_svdae_pooled_extended': g('cond', 'reranker') - g('svd', 'svdae_pooled_extended_grid'),
                 'svdae_group_local_minus_svdae_pooled_extended': g('svd', 'svdae_group_local') - g('svd', 'svdae_pooled_extended_grid'),
                 'blind_reranker_minus_svdae_pooled_extended': g('blind', 'reranker') - g('svd', 'svdae_pooled_extended_grid')}
        row['contrasts'] = {}
        for name, d in pairs.items():
            b = bootstrap(d, group, fam); contrasts[name].append(b)
            row['contrasts'][name] = {k: b[k] for k in ('delta', 'ci99', 'worst_group', 'positive_groups')}
        per.append(row)
    summary = {}
    for name, items in contrasts.items():
        d = np.array([b['delta'] for b in items])
        summary[name] = dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()), positive=int((d > 0).sum()),
                             intervals_above_zero=int(sum(b['ci99'][0] > 0 for b in items)),
                             intervals_below_zero=int(sum(b['ci99'][1] < 0 for b in items)), n=len(items),
                             mean_group_delta={gname: float(np.mean([b['group_delta'][gname] for b in items])) for gname in GROUPS})
    record = dict(seeds=list(pdata.SEEDS),
                  score_means={k: float(np.mean(v)) for k, v in scores.items()},
                  score_min={k: float(np.min(v)) for k, v in scores.items()},
                  score_max={k: float(np.max(v)) for k, v in scores.items()},
                  recall20_means={k: float(np.mean(v)) for k, v in recall.items() if v},
                  per_seed=per, contrast_summary=summary,
                  inputs=dict(comparison_sha256=sha(PART / 'comparison.json'), svdae_summary_sha256=sha(SVD / 'summary.json')),
                  note='Partitions overlap and reuse previously inspected recipes; descriptive, not independent replications.',
                  source_sha256=sha(Path(__file__).resolve()))
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['| System | Mean macro NDCG@20 | Min | Max | Mean Recall@20 |', '|---|---:|---:|---:|---:|']
    for label, _, _ in SYSTEMS:
        r = record['recall20_means'].get(label)
        lines.append(f"| {label} | {record['score_means'][label]:.6f} | {record['score_min'][label]:.6f} | {record['score_max'][label]:.6f} | "
                     + (f'{r:.6f}' if r is not None else 'n/a') + ' |')
    lines += ['', '| Contrast | Mean | Min | Max | Positive | Intervals above zero | Intervals below zero |', '|---|---:|---:|---:|---:|---:|---:|']
    for name, s in summary.items():
        lines.append(f"| {name.replace('_', ' ')} | {s['mean']:+.6f} | {s['min']:+.6f} | {s['max']:+.6f} | {s['positive']}/{s['n']} | {s['intervals_above_zero']}/{s['n']} | {s['intervals_below_zero']}/{s['n']} |")
    args.out.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
