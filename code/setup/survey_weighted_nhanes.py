"""NHANES design-weighted survey contrasts (docs/GCRE_SURVEY_WEIGHTED_2026-11-16/PROTOCOL.md). No fitting."""
from __future__ import annotations
import glob
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'docs/GCRE_SURVEY_WEIGHTED_2026-11-16/PROTOCOL.md'
GRAPH = ROOT / '.local/nhanes-release-repair-20260914/benchmark_macro_release_repaired_v2.pt'
SRC = ROOT / 'output/gcre_survey_controls_20261115/nhanes'
OUT = ROOT / 'output/gcre_survey_weighted_20261116'
CYCLES = {'C': '0304', 'D': '0506', 'E': '0708', 'F': '0910', 'G': '1112', 'H': '1314', 'I': '1516', 'P': '1720'}
YEARS = 17.2


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def weights(seqn):
    rows = []; hashes = {}
    for c, d in CYCLES.items():
        tot = ROOT / f'data/{d}/dietary/' / ('P_DR1TOT.XPT' if c == 'P' else f'DR1TOT_{c}.XPT')
        demo = ROOT / f'data/{d}/demographic/' / ('P_DEMO.XPT' if c == 'P' else f'DEMO_{c}.XPT')
        t = pd.read_sas(tot, format='xport', encoding='latin1'); m = pd.read_sas(demo, format='xport', encoding='latin1')
        wcol = 'WTDRD1PP' if c == 'P' else 'WTDRD1'
        df = t[['SEQN', wcol]].merge(m[['SEQN', 'SDMVSTRA', 'SDMVPSU']], on='SEQN', how='left')
        df['w'] = df[wcol] * ((3.2 if c == 'P' else 2.0) / YEARS); df['cycle'] = c
        rows.append(df[['SEQN', 'w', 'SDMVSTRA', 'SDMVPSU', 'cycle']]); hashes[str(tot)] = sha(tot); hashes[str(demo)] = sha(demo)
    allw = pd.concat(rows).astype({'SEQN': int}).set_index('SEQN')
    sub = allw.reindex(seqn)
    return sub, hashes


def rao_wu(cluster, stratum, rng):
    """Replicate multipliers per user: within each stratum draw n_h - 1 PSUs with replacement, rescale by n_h/(n_h-1)."""
    mult = np.zeros(len(cluster))
    for h in np.unique(stratum):
        idx = np.flatnonzero(stratum == h); psus = np.unique(cluster[idx]); n = len(psus)
        if n < 2:
            mult[idx] = 1.0; continue
        draw = rng.choice(psus, size=n - 1, replace=True); cnt = {p: (draw == p).sum() for p in psus}
        mult[idx] = np.array([cnt[p] for p in cluster[idx]]) * n / (n - 1)
    return mult


def est(v, w, grp, G):
    macro = float(np.mean([np.average(v[grp == j], weights=w[grp == j]) for j in range(G)]))
    return macro, float(np.average(v, weights=w))


def main():
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    graph = torch.load(GRAPH, weights_only=False); seqn = graph['user']['node_id'].numpy().astype(int)
    W, hashes = weights(seqn)
    missing = int(W['w'].isna().sum() + (W['w'] == 0).sum()); assert not W['SDMVSTRA'].isna().any()
    OUT.mkdir(parents=True)
    w_all = W['w'].fillna(0).to_numpy(); strat = (W['cycle'] + '_' + W['SDMVSTRA'].astype(int).astype(str)).to_numpy()
    clus = np.array([a + '_' + str(int(b)) for a, b in zip(strat, W['SDMVPSU'].to_numpy())])
    per = []
    for d in sorted(SRC.glob('s*')):
        with np.load(d / 'conditioned/test_arrays.npz') as z:
            ca = {k: z[k].copy() for k in z.files}
        with np.load(d / 'blind/test_arrays.npz') as z:
            ba = {k: z[k].copy() for k in z.files}
        assert np.array_equal(ca['user_id'], ba['user_id'])
        uid = ca['user_id']; grp = ca['group']; G = int(grp.max()) + 1
        w = w_all[uid]; ok = w > 0; uid, grp, w = uid[ok], grp[ok], w[ok]
        sysa = {'conditioned': ca['reranker_conditioned|ndcg@20'][ok], 'conditioned_constant': ca['constant|ndcg@20'][ok],
                'blind': ba['reranker_blind|ndcg@20'][ok], 'blind_constant': ba['constant|ndcg@20'][ok], 'frequency': ba['reranker_frequency|ndcg@20'][ok]}
        rng = np.random.default_rng(12093029); reps = [rao_wu(clus[uid], strat[uid], rng) for _ in range(1000)]
        res = dict(seed=d.name, users=int(len(uid)), excluded_zero_weight=int((~ok).sum()), scores={}, contrasts={})
        for k, v in sysa.items():
            m, p = est(v, w, grp, G); res['scores'][k] = dict(weighted_macro=m, weighted_population=p, unweighted_macro=float(np.mean([v[grp == j].mean() for j in range(G)])))
        for name, (a, b) in {'conditioned_minus_blind': ('conditioned', 'blind'), 'conditioned_minus_frequency': ('conditioned', 'frequency'),
                             'frequency_minus_blind': ('frequency', 'blind'), 'conditioned_reranker_minus_constant': ('conditioned', 'conditioned_constant'),
                             'blind_reranker_minus_constant': ('blind', 'blind_constant')}.items():
            dl = sysa[a] - sysa[b]; m, p = est(dl, w, grp, G)
            bm = []; bp = []
            for r in reps:
                wr = w * r
                if any(wr[grp == j].sum() == 0 for j in range(G)):
                    continue
                x1, x2 = est(dl, wr, grp, G); bm.append(x1); bp.append(x2)
            res['contrasts'][name] = dict(weighted_macro=m, weighted_macro_ci99=[float(v) for v in np.quantile(bm, [.005, .995])],
                                          weighted_population=p, weighted_population_ci99=[float(v) for v in np.quantile(bp, [.005, .995])],
                                          unweighted_macro=float(np.mean([dl[grp == j].mean() for j in range(G)])), replicates=len(bm))
        per.append(res)
        (OUT / f'{d.name}.json').write_text(json.dumps(res, indent=2))
        print(d.name, {k: (round(v['weighted_macro'], 4), [round(z, 4) for z in v['weighted_macro_ci99']], round(v['weighted_population'], 4), round(v['unweighted_macro'], 4)) for k, v in res['contrasts'].items()}, flush=True)
    summ = dict(protocol=PROTOCOL, users_by_cycle=W['cycle'].value_counts().to_dict(), missing_or_zero_weight=missing, input_sha256=hashes | {str(GRAPH): sha(GRAPH)},
                source_sha256={'setup/survey_weighted_nhanes.py': sha(ROOT / 'setup/survey_weighted_nhanes.py'), PROTOCOL: sha(ROOT / PROTOCOL)}, contrasts={})
    for name in per[0]['contrasts']:
        e = {}
        for key in ('weighted_macro', 'weighted_population', 'unweighted_macro'):
            dl = np.array([p['contrasts'][name][key] for p in per]); e[key] = dict(mean=float(dl.mean()), min=float(dl.min()), max=float(dl.max()))
        for key in ('weighted_macro', 'weighted_population'):
            e[key]['intervals_above_zero'] = int(sum(p['contrasts'][name][key + '_ci99'][0] > 0 for p in per))
            e[key]['intervals_below_zero'] = int(sum(p['contrasts'][name][key + '_ci99'][1] < 0 for p in per))
        summ['contrasts'][name] = e
    summ['scores_mean'] = {k: {kk: float(np.mean([p['scores'][k][kk] for p in per])) for kk in per[0]['scores'][k]} for k in per[0]['scores']}
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ['contrasts'], indent=1))


if __name__ == '__main__':
    main()
