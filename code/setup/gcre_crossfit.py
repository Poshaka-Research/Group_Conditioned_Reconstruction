"""Non-overlapping five-fold cross-fitting (docs/GCRE_CROSSFIT_2026-11-16/PROTOCOL.md)."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import gcre_linear_axis as la
import gcre_set_extensions as se

ROOT = la.ROOT; base = se.base; sha = base.sha
PROTOCOL = 'docs/GCRE_CROSSFIT_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_crossfit.py', 'setup/gcre_linear_axis.py', 'setup/gcre_set_extensions.py', 'code/set_profile_model.py', PROTOCOL]
OUT = ROOT / 'output/gcre_crossfit_20261116'
SALT = 12093051; G = 10


def fold_of(f):
    return int.from_bytes(hashlib.sha256(f'{SALT}|{f}'.encode()).digest()[:8], 'big') * 5 // 2 ** 64


def build(items, fam, k):
    fold = np.array([fold_of(f) for f in fam]); split = np.where(fold == k, 2, np.where(fold == (k + 1) % 5, 1, 0))
    support = Counter(i for j, it in enumerate(items) if split[j] == 0 for i in it)
    vocab = sorted(i for i, n in support.items() if n >= 5); vi = {v: i for i, v in enumerate(vocab)}
    x = np.zeros((len(items), len(vocab)), dtype=np.float64)
    for j, it in enumerate(items):
        x[j, [vi[i] for i in it if i in vi]] = 1
    keep = x.sum(1) >= 2
    parts = [np.flatnonzero(keep & (split == s)) for s in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert not set(fam[parts[a]]) & set(fam[parts[b]])
    return x, parts, vocab


def linear(x, parts, groups, vq, vt, tq, tt):
    tr, va, te = parts; xt = torch.from_numpy(x[tr]); gt, gv, ge = groups[tr], groups[va], groups[te]
    best = -np.inf
    for lam in la.LAMS:
        b = base.ease_B(xt.clone(), lam); v = la.macro_g(base.metrics(vq @ b.numpy(), vq, vt)['ndcg@20'], gv, G)
        if v > best:
            best = v; pool = b; lam_pool = lam
    freq = np.stack([x[tr][gt == k].sum(0) for k in range(G)]); fv, ft = freq[gv], freq[ge]
    pv, pt = vq @ pool.numpy(), tq @ pool.numpy(); sv = np.zeros_like(vq); st = np.zeros_like(tq)
    for k in range(G):
        xg = xt[torch.from_numpy(gt == k)]; iv = np.flatnonzero(gv == k); ie = np.flatnonzero(ge == k)
        bv = float(base.metrics(vq[iv] @ pool.numpy(), vq[iv], vt[iv])['ndcg@20'].mean()); ch = pool
        for mu in la.MUS:
            b = base.ease_region_shrunk_B(xg, pool, lam_pool, mu); v = float(base.metrics(vq[iv] @ b.numpy(), vq[iv], vt[iv])['ndcg@20'].mean())
            if v > bv:
                bv = v; ch = b
        sv[iv] = vq[iv] @ ch.numpy(); st[ie] = tq[ie] @ ch.numpy()
    def pick(s_v, s_t):
        gm = max(la.GAMMAS, key=lambda c: la.macro_g(base.metrics(la.mix(s_v, vq, fv, c), vq, vt)['ndcg@20'], gv, G))
        return la.mix(s_t, tq, ft, gm)
    sy = {'lin_blind': pt, 'lin_freq': pick(pv, pt), 'lin_cond': st, 'lin_cond_freq': pick(sv, st)}
    return {k: base.metrics(v, tq, tt)['ndcg@20'] for k, v in sy.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
    if a.verify:
        return verify()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    items, fam, groups, names, inputs = la.load_indic('cuisine10')
    OUT.mkdir(parents=True)
    receipt = dict(status='running', recipes=len(items), input_sha256=inputs, source_hashes={p: sha(ROOT / p) for p in SOURCES},
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__, gpu=torch.cuda.get_device_name(0)))
    se.save(OUT / 'receipt.json', receipt); t0 = time.perf_counter()
    try:
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True, warn_only=True)
        for k in range(5):
            d = OUT / f'fold{k}'; d.mkdir()
            x, parts, vocab = build(items, fam, k); tr, va, te = parts
            vq, vt = base.queries(x[va], SALT + 1000); tq, tt = base.queries(x[te], SALT + 2000 + k)
            nd = linear(x, parts, groups, vq, vt, tq, tt)
            xf = x.astype(np.float32); cond = se.Cond(xf[tr], groups[tr], G)
            for kind in ('blind', 'id', 'profile'):
                for i in (901, 902):
                    m = se.fit(kind, xf[tr], groups[tr], cond, vq.astype(np.float32), vt.astype(np.float32), groups[va], groups[va], i, SALT + k, d / f'set_{kind}_{i}', G)
                    s = se.predict(m, kind, tq.astype(np.float32), groups[te], cond); np.save(d / f'set_scores_{kind}_{i}.npy', s.astype(np.float32))
                    nd[f'set_{kind}_{i}'] = base.metrics(s, tq, tt)['ndcg@20']
                s = np.mean([np.load(d / f'set_scores_{kind}_{i}.npy') for i in (901, 902)], axis=0)
                nd[f'set_{kind}'] = base.metrics(s, tq, tt)['ndcg@20']
            np.savez_compressed(d / 'arrays.npz', group=groups[te], family=fam[te], **nd)
            np.savez_compressed(d / 'queries.npz', query=tq, target=tt)
            print('FOLD', k, len(te), {kk: round(la.macro_g(v, groups[te], G), 4) for kk, v in nd.items()}, flush=True)
        summ = analyse()
        se.save(OUT / 'summary.json', summ)
        for rel, h in receipt['source_hashes'].items():
            assert sha(ROOT / rel) == h
        receipt['status'] = 'complete'
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - t0; se.save(OUT / 'receipt.json', receipt)
    print(json.dumps(summ, indent=1)[:5000])


PAIRS = {'linear_conditioned_minus_blind': ('lin_cond', 'lin_blind'), 'linear_condfreq_minus_frequency': ('lin_cond_freq', 'lin_freq'),
         'set_id_minus_blind': ('set_id', 'set_blind'), 'set_profile_minus_blind': ('set_profile', 'set_blind'), 'set_profile_minus_id': ('set_profile', 'set_id')}


def analyse():
    arr = []
    for k in range(5):
        with np.load(OUT / f'fold{k}/arrays.npz') as z:
            arr.append({kk: z[kk].copy() for kk in z.files})
    cat = {kk: np.concatenate([a[kk] for a in arr]) for kk in arr[0]}
    assert len(set(cat['family'])) == len(np.unique(cat['family'])) and sum(len(a['group']) for a in arr) == len(cat['group'])
    out = dict(test_recipes=int(len(cat['group'])), macro_pooled={kk: la.macro_g(v, cat['group'], G) for kk, v in cat.items() if kk not in ('group', 'family')},
               pooled={}, per_fold={}, by_init={})
    for name, (a, b) in PAIRS.items():
        out['pooled'][name] = la.boot(cat[a] - cat[b], cat['group'], cat['family'], G)
        out['per_fold'][name] = [la.boot(f[a] - f[b], f['group'], f['family'], G) for f in arr]
        if a.startswith('set') and b.startswith('set'):
            out['by_init'][name] = {str(i): la.macro_g(cat[f'{a}_{i}'] - cat[f'{b}_{i}'], cat['group'], G) for i in (901, 902)}
    return out


def verify():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    rc = json.loads((OUT / 'receipt.json').read_text()); assert rc['status'] == 'complete'
    s = json.loads((OUT / 'summary.json').read_text()); rep = analyse(); n = 0
    for name in PAIRS:
        assert np.allclose(rep['pooled'][name]['ci99'], s['pooled'][name]['ci99'], atol=1e-12); n += 1
    from gcre_ridge_standardised import ndcg20
    for k in range(5):
        with np.load(OUT / f'fold{k}/arrays.npz') as z, np.load(OUT / f'fold{k}/queries.npz') as q:
            for kind in ('blind', 'id', 'profile'):
                sc = np.mean([np.load(OUT / f'fold{k}/set_scores_{kind}_{i}.npy') for i in (901, 902)], axis=0)
                assert np.allclose(ndcg20(sc, q['query'], q['target']), z[f'set_{kind}'], atol=1e-6); n += 1
    dest.write_text(json.dumps(dict(status='passed', checks=n, scope='pooled interval replay; second-metric replay of every set-model arm from saved scores'), indent=2))
    print('verification passed', n)


if __name__ == '__main__':
    main()
