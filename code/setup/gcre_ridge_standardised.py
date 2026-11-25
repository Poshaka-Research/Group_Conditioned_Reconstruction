"""Pooled-target versus zero-target local EASE under one shared regularisation grid."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import pyarrow.parquet as pq
import torch
import indic_completion as base
from gcre_refresh_families import merge_duplicate_families

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'output/gcre_refresh_20261028/duplicate_union_linear'
SNAPSHOT = ROOT / '.local/gcre-data-20261028-r2'
PROTOCOL = 'docs/GCRE_RIDGE_STANDARDISED_2026-11-15/PROTOCOL.md'
SOURCES = ['setup/gcre_ridge_standardised.py', 'setup/indic_completion.py', 'code/linear_bases.py',
           'code/gcre_refresh_families.py', PROTOCOL]
GRID = [(lam, mu) for lam in base.LAMS for mu in base.MUS]


def zero_target(x: torch.Tensor, lam: float, mu: float) -> torch.Tensor:
    return base.ease_region_shrunk_B(x, torch.zeros((x.shape[1], x.shape[1]), dtype=x.dtype), lam, mu)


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
    return float(np.mean([v[group == i].mean() for i in range(len(base.GROUPS))]))


def bootstrap(delta, group, family, draws=2000, seed=12093029):
    names, inv = np.unique(family, return_inverse=True)
    k = len(base.GROUPS)
    num = np.zeros((len(names), k)); den = np.zeros_like(num)
    np.add.at(num, (inv, group), delta); np.add.at(den, (inv, group), 1)
    rng = np.random.default_rng(seed); out = []
    for _ in range(draws):
        ix = rng.integers(0, len(names), len(names)); d = den[ix].sum(0)
        if (d > 0).all():
            out.append((num[ix].sum(0) / d).mean())
    return [float(v) for v in np.quantile(out, [.005, .995])], len(out)


def run(out: Path) -> None:
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    write = lambda p, v: p.write_text(json.dumps(v, indent=2, allow_nan=False), encoding='utf-8')
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required before fitting')
    if out.exists():
        raise SystemExit('Refusing overwrite')
    source = read(BASELINE / 'receipt.json')
    if source['status'] != 'complete':
        raise ValueError('Baseline not complete')
    for rel, digest in source['inputs'].items():
        if base.sha(SNAPSHOT / rel) != digest:
            raise ValueError('Snapshot hash mismatch')
    cw = BASELINE / 'duplicate_crosswalk_v1.parquet'
    if base.sha(cw) != source['crosswalk_sha256']:
        raise ValueError('Crosswalk hash mismatch')
    seeds = read(BASELINE / 'summary.json')['seeds']
    configs = {s: read(BASELINE / f'seed{s}.json') for s in seeds}
    receipt = dict(status='running', inputs=source['inputs'], crosswalk_sha256=source['crosswalk_sha256'],
                   source_hashes={p: base.sha(ROOT / p) for p in SOURCES},
                   baseline_config_hashes={str(s): base.sha(BASELINE / f'seed{s}.json') for s in seeds},
                   grid=dict(lambdas=base.LAMS, mus=base.MUS, settings_per_group=len(GRID)),
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                                    numpy=np.__version__, threads=4, device='cpu float64'),
                   scope='linear stage only; exploratory; overlapping previously inspected partitions')
    out.mkdir(parents=True); write(out / 'receipt.json', receipt); started = time.perf_counter()
    try:
        torch.set_num_threads(4)
        rows, items, old_family, _ = base.load_data(SNAPSHOT)
        family = merge_duplicate_families([r['recipe_id'] for r in rows], old_family,
                                          pq.read_table(cw, columns=['recipe_id', 'dup_cluster_id']).to_pylist())
        labels = np.array([base.GROUPS.index(r['Cuisine_orig']) for r in rows]); results = []
        for seed in seeds:
            cfg = configs[seed]; split = np.array([base.bucket(f, seed) for f in family])
            assert hashlib.sha256(split.astype('int8').tobytes()).hexdigest() == cfg['split_hash']
            support = Counter(i for j, it in enumerate(items) if split[j] == 0 for i in it)
            vocab = sorted(i for i, n in support.items() if n >= 5); vi = {v: i for i, v in enumerate(vocab)}
            x = np.zeros((len(rows), len(vocab)), dtype=np.float64)
            for j, it in enumerate(items):
                x[j, [vi[i] for i in it if i in vi]] = 1
            masks = [(split == s) & (x.sum(1) >= 2) for s in range(3)]
            assert [int(m.sum()) for m in masks] == cfg['split_counts']
            train = torch.from_numpy(x[masks[0]]); gt, gv, ge = (labels[m] for m in masks)
            vq, vt = base.queries(x[masks[1]], seed + 1000); tq, tt = base.queries(x[masks[2]], seed + 2000)
            lam_pool = cfg['selections']['pooled_lambda']; pool = base.ease_B(train, lam_pool)
            scores = {a: np.zeros_like(tq) for a in ('target', 'zero')}
            scores['pooled'] = tq @ pool.numpy(); groups = {}
            for gid, name in enumerate(base.GROUPS):
                xg = train[gt == gid]; iv = np.flatnonzero(gv == gid); ie = np.flatnonzero(ge == gid)
                rec = {}
                for arm in ('target', 'zero'):
                    best = -np.inf; curve = []
                    for lam, mu in GRID:
                        b = base.ease_region_shrunk_B(xg, pool, lam, mu) if arm == 'target' else zero_target(xg, lam, mu)
                        assert torch.isfinite(b).all() and b.shape == (len(vocab), len(vocab))
                        v = float(base.metrics(vq[iv] @ b.numpy(), vq[iv], vt[iv])['ndcg@20'].mean())
                        curve.append(dict(lam=lam, mu=mu, score=v))
                        if v > best:
                            best = v; chosen = b; choice = dict(lam=lam, mu=mu, score=v)
                    scores[arm][ie] = tq[ie] @ chosen.numpy()
                    rec[arm] = dict(selected=choice, curve=curve)
                groups[name] = rec
                print('SEED', seed, name, rec['target']['selected'], rec['zero']['selected'], flush=True)
            met = {a: base.metrics(s, tq, tt)['ndcg@20'] for a, s in scores.items()}
            assert np.isclose(base.macro(met['pooled'], ge), cfg['models']['pooled']['ndcg@20']['macro'], atol=1e-12, rtol=0)
            delta = met['target'] - met['zero']; fam_test = family[masks[2]]
            ci, draws = bootstrap(delta, ge, fam_test)
            for gid, name in enumerate(base.GROUPS):
                groups[name].update(n_test=int((ge == gid).sum()), n_train=int((gt == gid).sum()),
                                    ndcg_target=float(met['target'][ge == gid].mean()), ndcg_zero=float(met['zero'][ge == gid].mean()),
                                    delta=float(delta[ge == gid].mean()))
            result = dict(seed=seed, pooled_lambda=lam_pool, vocabulary=len(vocab), groups=groups,
                          macro=dict(target=base.macro(met['target'], ge), zero=base.macro(met['zero'], ge),
                                     pooled=base.macro(met['pooled'], ge)),
                          reference_saved_baseline=dict(local=cfg['models']['local']['ndcg@20']['macro'],
                                                        shrunk=cfg['models']['shrunk']['ndcg@20']['macro']),
                          delta_macro=base.macro(delta, ge), ci99=ci, draws=draws,
                          positive_groups=int(sum(groups[n]['delta'] > 0 for n in base.GROUPS)))
            results.append(result); write(out / f'seed{seed}.json', result)
            np.savez_compressed(out / f'seed{seed}_replay.npz', score_target=scores['target'], score_zero=scores['zero'],
                                query=tq, target=tt, group=ge, family=fam_test)
        d = np.array([r['delta_macro'] for r in results])
        write(out / 'summary.json', dict(seeds=seeds, mean_delta_macro=float(d.mean()), min=float(d.min()), max=float(d.max()),
                                         positive=int((d > 0).sum()), intervals_above_zero=int(sum(r['ci99'][0] > 0 for r in results)),
                                         macro_means={k: float(np.mean([r['macro'][k] for r in results])) for k in ('target', 'zero', 'pooled')},
                                         reference_means={k: float(np.mean([r['reference_saved_baseline'][k] for r in results])) for k in ('local', 'shrunk')},
                                         scope=receipt['scope']))
        for rel, digest in receipt['source_hashes'].items():
            assert base.sha(ROOT / rel) == digest
        for rel, digest in receipt['inputs'].items():
            assert base.sha(SNAPSHOT / rel) == digest
        receipt['status'] = 'complete'
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - started; write(out / 'receipt.json', receipt)
    print(json.dumps(read(out / 'summary.json'), indent=1))


def verify(out: Path) -> None:
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    dest = out / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing verification overwrite')
    checks = []
    def check(name, cond):
        if not cond:
            raise AssertionError(name)
        checks.append(name)
    receipt = read(out / 'receipt.json'); summary = read(out / 'summary.json')
    check('complete', receipt['status'] == 'complete')
    for rel, digest in receipt['source_hashes'].items():
        check('source ' + rel, base.sha(ROOT / rel) == digest)
    for rel, digest in receipt['inputs'].items():
        check('input ' + rel, base.sha(SNAPSHOT / rel) == digest)
    deltas = []
    for seed in summary['seeds']:
        r = read(out / f'seed{seed}.json')
        check(f'{seed} baseline config', base.sha(BASELINE / f'seed{seed}.json') == receipt['baseline_config_hashes'][str(seed)])
        with np.load(out / f'seed{seed}_replay.npz', allow_pickle=False) as z:
            q, t, g, fam = z['query'], z['target'], z['group'], z['family']
            mt = ndcg20(z['score_target'], q, t); mz = ndcg20(z['score_zero'], q, t)
        check(f'{seed} disjoint query/target', not np.any((q > 0) & (t > 0)))
        check(f'{seed} target macro', abs(macro(mt, g) - r['macro']['target']) < 1e-9)
        check(f'{seed} zero macro', abs(macro(mz, g) - r['macro']['zero']) < 1e-9)
        check(f'{seed} delta', abs(macro(mt - mz, g) - r['delta_macro']) < 1e-9)
        ci, _ = bootstrap(mt - mz, g, fam)
        check(f'{seed} interval', np.allclose(ci, r['ci99'], atol=1e-9, rtol=0))
        for gid, name in enumerate(base.GROUPS):
            gr = r['groups'][name]
            check(f'{seed} {name} delta', abs((mt - mz)[g == gid].mean() - gr['delta']) < 1e-9)
            check(f'{seed} {name} n', int((g == gid).sum()) == gr['n_test'])
            for arm in ('target', 'zero'):
                curve = gr[arm]['curve']
                check(f'{seed} {name} {arm} grid', [(c['lam'], c['mu']) for c in curve] == GRID)
                check(f'{seed} {name} {arm} first max', gr[arm]['selected'] == max(curve, key=lambda c: c['score']))
            for ct, cz in zip(gr['target']['curve'], gr['zero']['curve']):
                if ct['mu'] == 0:
                    check(f'{seed} {name} mu0 parity lam{ct["lam"]}', abs(ct['score'] - cz['score']) < 1e-12)
        deltas.append(r['delta_macro'])
    check('summary mean', abs(float(np.mean(deltas)) - summary['mean_delta_macro']) < 1e-12)
    dest.write_text(json.dumps(dict(status='passed', check_count=len(checks),
                                    scope='Saved-score replay with a second metric implementation; no refit',
                                    verification_source_sha256=base.sha(Path(__file__).resolve())), indent=2), encoding='utf-8')
    print(json.dumps(dict(status='passed', checks=len(checks))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--verify', action='store_true')
    a = ap.parse_args()
    (verify if a.verify else run)(a.out.resolve())
