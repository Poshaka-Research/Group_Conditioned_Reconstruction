"""Typicality tilt per region on the 14-region axis (docs/GCRE_TYPICALITY_REGIONS_2026-11-16/PROTOCOL.md). No fitting."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import gcre_linear_axis as la

ROOT = la.ROOT; base = la.base
PROTOCOL = 'docs/GCRE_TYPICALITY_REGIONS_2026-11-16/PROTOCOL.md'
SRC = ROOT / 'output/gcre_axis_external_20261115/region14'
OUT = ROOT / 'output/gcre_typicality_regions_20261116'
SEEDS = [12093021, 12093022, 12093023, 12093024, 12093025]
BINS = [(0, 10, '1-10'), (10, 50, '11-50'), (50, 200, '51-200'), (200, 10 ** 9, '>200')]


def holm(ps):
    order = sorted(ps.items(), key=lambda kv: kv[1]); m = len(order); prev = 0; out = {}
    for i, (k, p) in enumerate(order):
        adj = max(prev, min(1.0, (m - i) * p)); prev = adj; out[k] = adj
    return out


def main():
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    items, fam, groups, names, inputs = la.load_indic('region14'); G = len(names)
    per = {n: dict(tilt_cond=[], tilt_blind=[], fam=[], n_train=[], n_test=[], list_bins=[], target_bins=[]) for n in names}
    for seed in SEEDS:
        x, parts, vocab, ok, counts = la.matrix(items, fam, groups, names, seed); tr, va, te = parts
        with np.load(SRC / f'seed{seed}_scores.npz') as z:
            q, t, sb, sc = z['query'], z['target'], z['blind_pooled'], z['conditioned_shrunk']
        with np.load(SRC / f'seed{seed}_arrays.npz') as z:
            assert np.array_equal(z['group'], groups[te]) and np.array_equal(z['family'], fam[te])
            assert np.allclose(base.metrics(sc, q, t)['ndcg@20'], z['conditioned_shrunk|ndcg@20'], atol=1e-9)
        ge = groups[te]; fe = fam[te]
        top = {k: np.argsort(-np.where(q > 0, -np.inf, s), axis=1, kind='stable')[:, :20] for k, s in (('blind', sb), ('cond', sc))}
        for r, name in enumerate(names):
            c = x[tr][groups[tr] == r].sum(0); rank = np.empty(len(c), int); rank[np.argsort(-c, kind='stable')] = np.arange(len(c))
            typ = rank < 50; i = np.flatnonzero(ge == r)
            tshare = (t[i] * typ[None]).sum(1) / t[i].sum(1)
            for k in ('cond', 'blind'):
                per[name]['tilt_' + k].append(typ[top[k][i]].mean(1) - tshare)
            per[name]['fam'].append(fe[i]); per[name]['n_train'].append(int((groups[tr] == r).sum())); per[name]['n_test'].append(int(len(i)))
            per[name]['list_bins'].append([float(((rank[top['cond'][i]] >= lo) & (rank[top['cond'][i]] < hi)).mean()) for lo, hi, _ in BINS])
            tb = [(t[i] * ((rank >= lo) & (rank < hi))[None]).sum() for lo, hi, _ in BINS]; per[name]['target_bins'].append([float(v / sum(tb)) for v in tb])
    res = {}; ps = {}
    for name, d in per.items():
        tc = np.concatenate(d['tilt_cond']); tb = np.concatenate(d['tilt_blind']); f = np.concatenate(d['fam'])
        u, inv = np.unique(f, return_inverse=True); num = np.bincount(inv, weights=tc, minlength=len(u)); den = np.bincount(inv, minlength=len(u)).astype(float)
        rng = np.random.default_rng(12093029); bs = np.empty(10000)
        for b in range(10000):
            ix = rng.integers(0, len(u), len(u)); bs[b] = num[ix].sum() / den[ix].sum()
        p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))); ps[name] = p
        res[name] = dict(tilt_conditioned=float(tc.mean()), tilt_blind=float(tb.mean()), ci99=[float(v) for v in np.quantile(bs, [.005, .995])], p_two_sided=p,
                         n_train_mean=float(np.mean(d['n_train'])), n_test_total=int(sum(d['n_test'])), n_test_per_split=d['n_test'], families=int(len(u)),
                         list_bins={b[2]: float(np.mean([v[j] for v in d['list_bins']])) for j, b in enumerate(BINS)},
                         target_bins={b[2]: float(np.mean([v[j] for v in d['target_bins']])) for j, b in enumerate(BINS)})
    adj = holm(ps)
    for name in res:
        res[name]['holm_p'] = adj[name]; res[name]['holm_reject_at_0.01'] = bool(adj[name] < .01)
    rho = spearmanr([res[n]['tilt_conditioned'] for n in names], [np.log10(res[n]['n_train_mean']) for n in names])
    summ = dict(regions=res, spearman_tilt_vs_log_size=dict(rho=float(rho[0]), p=float(rho[1])),
                regions_rejecting_positive=int(sum(v['holm_reject_at_0.01'] and v['tilt_conditioned'] > 0 for v in res.values())),
                mean_tilt_conditioned=float(np.mean([v['tilt_conditioned'] for v in res.values()])), mean_tilt_blind=float(np.mean([v['tilt_blind'] for v in res.values()])),
                input_sha256=inputs, note='pooled over five overlapping splits; descriptive inference')
    OUT.mkdir(parents=True); (OUT / 'results.json').write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding='utf-8')
    for n in sorted(names, key=lambda n: -res[n]['tilt_conditioned']):
        v = res[n]; print(f"{n:18s} cond {v['tilt_conditioned']:+.4f} blind {v['tilt_blind']:+.4f} ci {[round(z, 4) for z in v['ci99']]} holm {v['holm_p']:.4f} train {v['n_train_mean']:.0f} test {v['n_test_total']}")
    print({k: v for k, v in summ.items() if k not in ('regions', 'input_sha256')})


if __name__ == '__main__':
    main()
