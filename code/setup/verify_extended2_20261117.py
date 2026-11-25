"""Replay verifiers for the studies that had none: LLM baseline, LLM prior, extra baselines, GCRE-2 axes, group lift,
typicality by region, deterministic refit. CPU; reads saved outputs. Each writes verification.json in its output folder."""
from __future__ import annotations
import argparse
import glob
import json
from pathlib import Path
import numpy as np
import torch
import gcre_linear_axis as la
import learned_fusion_experiment as run
import gcre_partition_data as pdata
from gcre_ridge_standardised import ndcg20

ROOT = la.ROOT; O = ROOT / 'output'; base = run.screen.base
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
same = lambda rep, ref, tol=1e-9: abs(rep['delta'] - ref['delta']) < tol and np.allclose(rep['ci99'], ref['ci99'], atol=tol)
macro = lambda v, g: float(np.mean([v[g == k].mean() for k in np.unique(g)]))


class C:
    def __init__(self):
        self.n = 0; self.fail = []

    def __call__(self, name, ok):
        self.n += 1
        if not ok:
            self.fail.append(name)


def llm_baseline(c):
    """Rebuild both LLM rankings from the raw replies with separate parsing code and a second metric implementation."""
    F = O / 'gcre_llm_baseline_20261116'; r = read(F / 'results.json'); rc = read(F / 'receipt.json'); c('receipt', rc['status'] == 'complete')
    seed = 12093021; x, g, fam, parts, vocab, audit = pdata.prepare(seed); train, val, test = parts
    tq, tt = base.queries(x[test], seed + 2000)
    B = base.ease_B(torch.as_tensor(x[train], dtype=torch.float64), rc['pooled_lambda']).numpy()
    with np.load(F / 'arrays.npz') as z:
        a = {k: z[k] for k in z.files}
    sample = a['sample']; q, t = tq[sample], tt[sample]; ease = q @ B
    c('ease array', np.allclose(ndcg20(ease, q, t), a['ease'], atol=1e-9))
    order = np.argsort(-np.where(q > 0, -np.inf, ease), axis=1, kind='stable')[:, :100]
    calls = {}
    for line in (F / 'calls.jsonl').read_text(encoding='utf-8').splitlines():
        rec = json.loads(line); calls[rec['key']] = rec
    c('1000 calls', len(calls) == 1000)
    for arm in ('none', 'cuisine'):
        sc = np.full(q.shape, -np.inf)
        for i, ti in enumerate(sample):
            rec = calls[f'{int(ti)}|{arm}']; alpha = rec['candidates_alpha']; picked = []
            try:
                raw = json.loads(rec['reply'])['ranking']
            except Exception:
                raw = []
            for e in raw if isinstance(raw, list) else []:
                try:
                    k = int(e)
                except Exception:
                    continue
                if 1 <= k <= len(alpha) and alpha[k - 1] not in picked:
                    picked.append(alpha[k - 1])
            picked = picked[:20]; ps = set(picked); rest = [j for j in order[i] if j not in ps]
            for pos, j in enumerate(picked + rest):
                sc[i, j] = 1000 - pos
            c(f'{arm} {i} candidates are the EASE top 100', set(alpha) == set(order[i].tolist())) if i < 25 else None
        c(f'{arm} array rebuilt from replies', np.allclose(ndcg20(sc, q, t), a[arm], atol=1e-9))
    for name, (u, v) in dict(primary_cuisine_minus_none=('cuisine', 'none'), none_minus_ease=('none', 'ease'), gcre_minus_cuisine=('gcre', 'cuisine'), cuisine_minus_ease=('cuisine', 'ease')).items():
        c(name, same(la.boot(a[u] - a[v], a['group'], a['family'], 10), r['contrasts'][name]))
    for k, v in r['macro'].items():
        c(f'macro {k}', abs(macro(a[k], a['group']) - v) < 1e-12)


def llm_prior(c):
    F = O / 'gcre_llm_prior_20261116'; s = read(F / 'summary.json'); c('receipt', read(F / 'receipt.json')['status'] == 'complete')
    with np.load(F / 'prior.npz') as z:
        P, cat = z['prior'], list(z['catalogue'])
    Q = np.full(P.shape, np.nan); pos = {n: i for i, n in enumerate(cat)}
    for line in (F / 'calls.jsonl').read_text(encoding='utf-8').splitlines():
        rec = json.loads(line); gi = base.GROUPS.index(rec['cuisine'])
        try:
            sc = json.loads(rec['reply'])['scores']
        except Exception:
            sc = {}
        for k, name in enumerate(rec['items']):
            try:
                Q[gi, pos[name]] = min(10, max(0, int(float(sc[str(k + 1)]))))
            except Exception:
                pass
    c('no missing scores', not np.isnan(Q).any()); c('prior table rebuilt from replies', np.array_equal(np.nan_to_num(Q, nan=-1), P))
    pairs = dict(Q1_llm_minus_blind=('llm', 'blind'), Q2_llm_minus_frequency=('llm', 'frequency'), Q3_both_minus_frequency=('both', 'frequency'), frequency_minus_blind=('frequency', 'blind'))
    for f in sorted(glob.glob(str(F / 'seed*.json'))):
        r = read(f)
        with np.load(F / f'seed{r["seed"]}_arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        for name, (u, v) in pairs.items():
            c(f'{r["seed"]} {name}', same(run.bootstrap(a[u] - a[v], a['group'], a['family']), r['contrasts'][name]))
        for k, v in r['macro'].items():
            c(f'{r["seed"]} macro {k}', abs(macro(a[k], a['group']) - v) < 1e-12)
        c(f'{r["seed"]} llm weight zero means identical arrays', (r['gamma_llm'] != 0) or np.array_equal(a['llm'], a['blind']))


def more_baselines(c):
    F = O / 'gcre_more_baselines_20261116'; c('receipt', read(F / 'receipt.json')['status'] == 'complete')
    for f in sorted(glob.glob(str(F / 'seed*.json'))):
        r = read(f); s = r['seed']
        with np.load(F / f'seed{s}_arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        with np.load(O / f'gcre_partitions_20261115/s{s}/conditioned/learned/test_arrays.npz') as z:
            c(f'{s} gcre = parent', np.array_equal(z['reranker|ndcg@20'], a['gcre']))
        for name, ref in r['contrasts'].items():
            u, v = name.split('_minus_'); c(f'{s} {name}', same(run.bootstrap(a[u] - a[v], a['group'], a['family']), ref))
        for k, v in r['macro'].items():
            c(f'{s} macro {k}', abs(macro(a[k], a['group']) - v) < 1e-12)


def gcre2_axes(c):
    pairs = dict(X1_Fnew_minus_Fctrl=('F_new', 'F_ctrl'), X2_Fnew_minus_SET=('F_new', 'SET'), X3_Fnew_minus_Lnew=('F_new', 'L_new'), X4_Lnew_minus_Lctrl=('L_new', 'L_ctrl'))
    for ax in ('region14', 'yummly', 'foodcom'):
        F = O / 'gcre2_axes_20261116' / ax; c(f'{ax} receipt', read(F / 'receipt.json')['status'] == 'complete')
        for f in sorted(glob.glob(str(F / 'seed*.json'))):
            r = read(f); s = r['seed']; c(f'{ax} {s} not a confirmatory split', s not in (12093031, 12093041))
            with np.load(F / f'seed{s}_arrays.npz') as z:
                a = {k: z[k] for k in z.files}
            for name, (u, v) in pairs.items():
                c(f'{ax} {s} {name}', same(la.boot(a[u] - a[v], a['group'], a['family'], r['groups']), r['contrasts'][name]))
            for k, v in r['macro'].items():
                c(f'{ax} {s} macro {k}', abs(macro(a[k], a['group']) - v) < 1e-12)


def group_lift(c):
    from scipy.stats import rankdata
    r = read(O / 'gcre_group_lift_20261116/results.json'); rows = r['rows']; c('71 rows', len(rows) == 71 == r['groups'])
    corp = sorted({x['corpus'] for x in rows}); y = np.array([x['gain'] for x in rows]); s = np.array([x['log10_n'] for x in rows]); d = np.array([x['distinctness'] for x in rows])
    D = np.zeros((len(rows), len(corp)))
    for i, x in enumerate(rows):
        D[i, corp.index(x['corpus'])] = 1
    Xd = np.column_stack([D, s, d]); beta = np.linalg.solve(Xd.T @ Xd, Xd.T @ y)                          # normal equations, not lstsq
    c('size coefficient', abs(beta[-2] - r['pooled_ols']['size_coef']) < 1e-9); c('distinctness coefficient', abs(beta[-1] - r['pooled_ols']['distinctness_coef']) < 1e-9)
    for name in corp:
        m = np.array([x['corpus'] == name for x in rows]); rho = lambda u, v: float(np.corrcoef(rankdata(u), rankdata(v))[0, 1])
        c(f'{name} spearman size', abs(rho(y[m], s[m]) - r['corpora'][name]['spearman_gain_size']) < 1e-9)
        c(f'{name} spearman distinctness', abs(rho(y[m], d[m]) - r['corpora'][name]['spearman_gain_distinctness']) < 1e-9)
        c(f'{name} mean gain', abs(y[m].mean() - r['corpora'][name]['mean_gain']) < 1e-12)
    c('size interval contains estimate', r['pooled_ols']['size_ci95'][0] <= beta[-2] <= r['pooled_ols']['size_ci95'][1])


def typicality(c):
    """Independent recomputation of every region's mean tilt (per-query loop, different code path); intervals are not redrawn."""
    r = read(O / 'gcre_typicality_regions_20261116/results.json'); items, fam, groups, names, _ = la.load_indic('region14')
    tc = {n: [] for n in names}; tb = {n: [] for n in names}; nt = {n: 0 for n in names}
    for seed in (12093021, 12093022, 12093023, 12093024, 12093025):
        x, parts, vocab, ok, counts = la.matrix(items, fam, groups, names, seed); tr, va, te = parts
        with np.load(O / f'gcre_axis_external_20261115/region14/seed{seed}_scores.npz') as z:
            q, t, sb, sc = z['query'], z['target'], z['blind_pooled'], z['conditioned_shrunk']
        for ri, name in enumerate(names):
            cnt = x[tr][groups[tr] == ri].sum(0); typ = set(sorted(range(len(cnt)), key=lambda j: (-cnt[j], j))[:50])
            for i in np.flatnonzero(groups[te] == ri):
                held = np.flatnonzero(t[i]); tshare = sum(j in typ for j in held) / len(held)
                for scores, store in ((sc, tc), (sb, tb)):
                    srt = sorted((j for j in range(len(cnt)) if q[i, j] == 0), key=lambda j: (-scores[i, j], j))[:20]
                    store[name].append(sum(j in typ for j in srt) / 20 - tshare)
                nt[name] += 1
    for name in names:
        c(f'{name} conditioned tilt', abs(np.mean(tc[name]) - r['regions'][name]['tilt_conditioned']) < 1e-9)
        c(f'{name} blind tilt', abs(np.mean(tb[name]) - r['regions'][name]['tilt_blind']) < 1e-9)
        c(f'{name} test count', nt[name] == r['regions'][name]['n_test_total'])
        ci = r['regions'][name]['ci99']; c(f'{name} interval contains estimate', ci[0] <= np.mean(tc[name]) <= ci[1])


def deterministic_refit(c):
    F = O / 'gcre_deterministic_refit_20261116'; c('receipt', read(F / 'receipt.json')['status'] == 'complete')
    pairs = dict(id_minus_blind=('id', 'blind'), profile_minus_id=('profile', 'id'), gcre_minus_id=('gcre', 'id'), mixed_minus_id_at_0_5=('mixed', 'id'))
    for f in sorted(glob.glob(str(F / 's*/results.json'))):
        r = read(f); s = r['seed']
        with np.load(Path(f).parent / 'arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        with np.load(O / f'gcre_partitions_20261115/s{s}/conditioned/learned/test_arrays.npz') as z:
            c(f'{s} gcre = parent', np.array_equal(z['reranker|ndcg@20'], a['gcre']))
        for name, (u, v) in pairs.items():
            c(f'{s} {name}', same(run.bootstrap(a[u] - a[v], a['group'], a['family']), r['contrasts'][name]))
        for k, v in r['macro'].items():
            c(f'{s} macro {k}', abs(macro(a[k], a['group']) - v) < 1e-12)


STUDIES = dict(llm_baseline=(llm_baseline, 'gcre_llm_baseline_20261116', 'both LLM rankings rebuilt from the raw replies with separate parsing and a second metric; EASE array and intervals replayed'),
               llm_prior=(llm_prior, 'gcre_llm_prior_20261116', 'prior table rebuilt from the raw replies; macros and intervals replayed'),
               more_baselines=(more_baselines, 'gcre_more_baselines_20261116', 'parent-array identity; macros and intervals replayed from saved per-query arrays'),
               gcre2_axes=(gcre2_axes, 'gcre2_axes_20261116', 'macros and intervals replayed; confirmatory splits confirmed unused'),
               group_lift=(group_lift, 'gcre_group_lift_20261116', 'regression and rank correlations recomputed with different code; bootstrap interval not redrawn'),
               typicality=(typicality, 'gcre_typicality_regions_20261116', 'every regional tilt recomputed per query with a different code path; intervals and p-values not redrawn'),
               deterministic_refit=(deterministic_refit, 'gcre_deterministic_refit_20261116', 'parent-array identity; macros and 50%-mask intervals replayed; checkpoints not re-scored'))


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('which', nargs='+', choices=list(STUDIES)); a = ap.parse_args()
    for w in a.which:
        fn, folder, scope = STUDIES[w]; dest = O / folder / 'verification.json'
        if dest.exists():
            raise SystemExit(f'Refusing overwrite {dest}')
        c = C(); fn(c); rep = dict(status='passed' if not c.fail else 'failed', checks=c.n, failures=c.fail[:30], scope=scope)
        if not c.fail:
            dest.write_text(json.dumps(rep, indent=2), encoding='utf-8')
        print(w, rep['status'], c.n, 'checks', c.fail[:6], flush=True)


if __name__ == '__main__':
    main()
