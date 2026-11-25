"""What predicts a group's conditioning gain? (docs/GCRE_GROUP_LIFT_2026-11-16/PROTOCOL.md). No fitting of recommenders."""
from __future__ import annotations
import glob
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import gcre_linear_axis as la

ROOT = la.ROOT; O = ROOT / 'output'; OUT = O / 'gcre_group_lift_20261116'
PROTOCOL = 'docs/GCRE_GROUP_LIFT_2026-11-16/PROTOCOL.md'
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))


def predictors(x_train, g_train, names):
    pooled = x_train.sum(0); out = {}
    for k, n in enumerate(names):
        rows = x_train[g_train == k]; c = rows.sum(0)
        cos = float(c @ pooled / (np.linalg.norm(c) * np.linalg.norm(pooled)))
        out[n] = dict(n_train=int(len(rows)), log10_n=float(np.log10(len(rows))), distinctness=1 - cos)
    return out


def recipe_axis(loader, seed):
    items, fam, groups, names = loader()[:4]
    x, parts, vocab, ok, counts = la.matrix(items, fam, groups, names, seed)
    return predictors(x[parts[0]], groups[parts[0]], names)


def main():
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    rows = []
    ax = O / 'gcre_axis_external_20261115'
    for corpus, loader, seed in (('cuisine10', lambda: la.load_indic('cuisine10'), 12093021), ('region14', lambda: la.load_indic('region14'), 12093021),
                                 ('yummly', la.load_yummly, 12093031)):
        gain = read(ax / corpus / 'summary.json')['conditioning_gain_by_group_mean']; pr = recipe_axis(loader, seed)
        rows += [dict(corpus=corpus, group=n, gain=gain[n], **pr[n]) for n in gain]
    import gcre_foodcom_external as fce
    fr = [read(f) for f in sorted(glob.glob(str(O / 'gcre_foodcom_external_20261116/s*/results.json')))]
    pr = recipe_axis(fce.load, 12093041)
    rows += [dict(corpus='foodcom', group=n, gain=float(np.mean([r['conditioning_gain_by_group'][n] for r in fr])), **pr[n]) for n in fr[0]['conditioning_gain_by_group']]
    import survey_gcre_controls as sc
    sv = read(O / 'gcre_survey_controls_20261115/summary.json')
    for ds in ('nnmb', 'nhanes'):
        x, g, val, test, meta = sc.load_data(ds, 42); names = meta['groups']; pr = predictors(x.astype(np.float64), g, names)
        gd = np.mean([p['contrasts']['conditioned_minus_blind']['group_delta'] for p in sv[ds]['per_split']], axis=0)
        rows += [dict(corpus=ds, group=str(n), gain=float(gd[k]), **pr[n]) for k, n in enumerate(names)]
    corpora = sorted({r['corpus'] for r in rows})
    y = np.array([r['gain'] for r in rows]); s = np.array([r['log10_n'] for r in rows]); d = np.array([r['distinctness'] for r in rows])
    cid = np.array([corpora.index(r['corpus']) for r in rows])
    def ols(idx):
        X = np.column_stack([np.eye(len(corpora))[cid[idx]], s[idx], d[idx]]); b = np.linalg.lstsq(X, y[idx], rcond=None)[0]
        return b[-2], b[-1]
    full = ols(np.arange(len(y))); rng = np.random.default_rng(12093029); bs = []
    for _ in range(2000):
        idx = np.concatenate([rng.choice(np.flatnonzero(cid == c), size=(cid == c).sum(), replace=True) for c in range(len(corpora))])
        if all(len(np.unique(d[idx][cid[idx] == c])) > 1 for c in range(len(corpora))):
            bs.append(ols(idx))
    bs = np.array(bs)
    per = {}
    for c, name in enumerate(corpora):
        m = cid == c
        per[name] = dict(groups=int(m.sum()), mean_gain=float(y[m].mean()), mean_distinctness=float(d[m].mean()),
                         spearman_gain_size=float(spearmanr(y[m], s[m])[0]), spearman_gain_distinctness=float(spearmanr(y[m], d[m])[0]))
    cm = spearmanr([per[n]['mean_gain'] for n in corpora], [per[n]['mean_distinctness'] for n in corpora])[0]
    res = dict(groups=len(rows), corpora=per,
               pooled_ols=dict(size_coef=float(full[0]), size_ci95=[float(v) for v in np.quantile(bs[:, 0], [.025, .975])],
                               distinctness_coef=float(full[1]), distinctness_ci95=[float(v) for v in np.quantile(bs[:, 1], [.025, .975])], bootstrap_draws=int(len(bs))),
               between_corpora_spearman_mean_gain_vs_mean_distinctness=float(cm), rows=rows)
    OUT.mkdir(parents=True); (OUT / 'results.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1))
    for r in sorted(rows, key=lambda r: (r['corpus'], -r['gain'])):
        print(r['corpus'], r['group'], round(r['gain'], 4), r['n_train'], round(r['distinctness'], 4))


if __name__ == '__main__':
    main()
