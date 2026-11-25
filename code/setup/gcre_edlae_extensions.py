"""Study L-E: extensions of group-shrunk EDLAE (docs/GCRE_EDLAE_EXTENSIONS_2026-11-16/PROTOCOL.md). CPU."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
import gcre_linear_axis as la
import gcre_linear_upgrades as lu

ROOT = la.ROOT; base = lu.base; nd = lu.nd
PROTOCOL = 'docs/GCRE_EDLAE_EXTENSIONS_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_edlae_extensions.py', 'setup/gcre_linear_upgrades.py', 'setup/gcre_linear_axis.py', PROTOCOL]
OUT = ROOT / 'output/gcre_edlae_extensions_20261116'
LU_OUT = ROOT / 'output/gcre_linear_upgrades_20261116'
SEEDS = [12093021, 12093022, 12093023, 12093024, 12093025]
XIS = [0, .05, .1, .2, .5]; ALPHAS = [0, .1, .2, .3, .4, .5]; BETAS = [0, .25, .5, .75, 1]; NUS = [0, 1, 10, 100, 1000]
write = lambda p, v: p.write_text(json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False, default=float), encoding='utf-8')
display = lambda i: i.split('::', 1)[1].replace('_', ' ').replace('-', ' ')


def lamv(Gm, lam, p):
    return lam + (p / (1 - p)) * torch.diagonal(Gm)


def solve_targets(Gm, lv, targets):
    """diag(B)=0; minimise ||X-XB||^2 + B'diag(lv)B + sum_w w||B-T||^2."""
    tot = sum(w for w, _ in targets)
    Minv = torch.linalg.inv(Gm + torch.diag(lv + tot))
    R = Gm.clone()
    for w, T in targets:
        if w > 0:
            R = R + w * T
    Bf = Minv @ R
    return Bf - Minv * (torch.diagonal(Bf) / torch.diagonal(Minv))[None, :]


def solve_relaxed(Gm, lv, mu, B0, xi):
    """diag(B) <= xi (RDLAE, Moon et al. 2023 Eqs. 23-25) with shrinkage mu||B-B0||^2 (agent-derived; KKT checked here)."""
    Minv = torch.linalg.inv(Gm + torch.diag(lv + mu))
    Bf = Minv @ (Gm + mu * B0 if (mu > 0 and B0 is not None) else Gm)
    nu = torch.clamp((torch.diagonal(Bf) - xi) / torch.diagonal(Minv), min=0)
    B = Bf - Minv * nu[None, :]
    assert float(torch.diagonal(B).max()) <= xi + 1e-8
    return B


def embeddings(names):
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-Embedding-0.6B', padding_side='left', local_files_only=True)
    model = AutoModel.from_pretrained('Qwen/Qwen3-Embedding-0.6B', local_files_only=True).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(names), 64):
            b = tok(names[i:i + 64], padding=True, truncation=True, max_length=32, return_tensors='pt')
            h = model(**b).last_hidden_state[:, -1]
            out.append(torch.nn.functional.normalize(h, dim=1).float().numpy())
    return np.concatenate(out)


def semantic_S(vocab, emb_index, E, k=20):
    V = np.stack([E[emb_index[display(v)]] for v in vocab]); cos = V @ V.T; np.fill_diagonal(cos, -np.inf)
    S = np.zeros_like(cos); top = np.argsort(-cos, axis=1)[:, :k]
    np.put_along_axis(S, top, np.maximum(0, np.take_along_axis(cos, top, 1)), 1)
    return torch.from_numpy(S.astype(np.float64))


def one(items, fam, groups, names, seed, axis, emb_index, E):
    x, parts, vocab, ok, counts = la.matrix(items, fam, groups, names, seed); G = len(names); tr, va, te = parts
    vq, vt = base.queries(x[va], seed + 1000); tq, tt = base.queries(x[te], seed + 2000)
    gt, gv, ge = groups[tr], groups[va], groups[te]; fe = fam[te]
    X = torch.from_numpy(x[tr]); Gall = X.T @ X
    Gs = {k: X[torch.from_numpy(gt == k)].T @ X[torch.from_numpy(gt == k)] for k in range(G)}
    mval = lambda sc: lu.macro_val(sc, vq, vt, gv, G)
    def groupfit(fitk, pool):
        chosen = {}
        for k in range(G):
            iv = np.flatnonzero(gv == k); bestv = float(nd(vq[iv] @ pool.numpy(), vq[iv], vt[iv]).mean()); ch = pool
            for mu in la.MUS:
                b = fitk(k, mu); v = float(nd(vq[iv] @ b.numpy(), vq[iv], vt[iv]).mean())
                if v > bestv:
                    bestv = v; ch = b
            chosen[k] = ch
        return chosen
    # E0 reference
    lam, p = max(((l_, p_) for l_ in la.LAMS for p_ in lu.PS), key=lambda lp: mval(vq @ lu.solve(Gall, *lp).numpy()))
    pool0 = lu.solve(Gall, lam, p)
    e0 = groupfit(lambda k, mu: lu.solve(Gs[k], lam, p, mu, pool0), pool0)
    met = {'E0': nd(lu.apply(e0, tq, ge), tq, tt), 'pooled_edlae': nd(tq @ pool0.numpy(), tq, tt)}
    with np.load(LU_OUT / f'{axis}/seed{seed}_arrays.npz') as z:
        assert np.allclose(met['E0'], z['L3b_group_dlae'], atol=1e-9), 'E0 does not reproduce study L'
    info = dict(lam=lam, p=p)
    lvA = lamv(Gall, lam, p)
    # E1 relaxed diagonal
    xi = max(XIS, key=lambda s: mval(vq @ solve_relaxed(Gall, lvA, 0, None, s).numpy())); info['E1_xi'] = xi
    pool1 = solve_relaxed(Gall, lvA, 0, None, xi)
    e1 = groupfit(lambda k, mu: solve_relaxed(Gs[k], lamv(Gs[k], lam, p), mu, pool1, xi), pool1)
    met['E1'] = nd(lu.apply(e1, tq, ge), tq, tt); met['pooled_E1'] = nd(tq @ pool1.numpy(), tq, tt)
    # E2 DAN pooled (code formulation), groups shrink toward it in raw space
    dI = torch.from_numpy(x[tr].sum(0)); dU = torch.from_numpy(x[tr].sum(1))
    def dan(a, b):
        Gb = X.T @ (X * (dU ** -b)[:, None]); Bb = solve_relaxed(Gb, lam + (p / (1 - p)) * dI, 0, None, 0.0)
        W = (dI ** a)[:, None] * Bb * (dI ** -a)[None, :]; W.fill_diagonal_(0); return W
    ab = max(((a, b) for a in ALPHAS for b in BETAS), key=lambda t: mval(vq @ dan(*t).numpy())); info['E2_alpha_beta'] = ab
    pool2 = dan(*ab)
    e2 = groupfit(lambda k, mu: lu.solve(Gs[k], lam, p, mu, pool2), pool2)
    met['E2'] = nd(lu.apply(e2, tq, ge), tq, tt); met['pooled_E2'] = nd(tq @ pool2.numpy(), tq, tt)
    # E3 semantic second target
    S = semantic_S(vocab, emb_index, E)
    nu = max(NUS, key=lambda n: mval(vq @ solve_targets(Gall, lvA, [(n, S)]).numpy())); info['E3_nu'] = nu
    pool3 = solve_targets(Gall, lvA, [(nu, S)])
    e3 = groupfit(lambda k, mu: solve_targets(Gs[k], lamv(Gs[k], lam, p), [(mu, pool3), (nu, S)]), pool3)
    met['E3'] = nd(lu.apply(e3, tq, ge), tq, tt); met['pooled_E3'] = nd(tq @ pool3.numpy(), tq, tt)
    contr = {f'{k}_minus_E0': la.boot(met[k] - met['E0'], ge, fe, G) for k in ('E1', 'E2', 'E3')}
    contr.update({f'{k}_minus_pooled_edlae': la.boot(met[k] - met['pooled_edlae'], ge, fe, G) for k in ('pooled_E1', 'pooled_E2', 'pooled_E3')})
    res = dict(seed=seed, axis=axis, macro={k: la.macro_g(v, ge, G) for k, v in met.items()}, contrasts=contr, info=info)
    return res, dict(group=ge, family=fe, **met)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--axis', choices=['cuisine10', 'region14'], required=True); a = ap.parse_args()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    out = OUT / a.axis
    if out.exists():
        raise SystemExit('Refusing overwrite')
    items, fam, groups, names, inputs = la.load_indic(a.axis); out.mkdir(parents=True)
    rc = dict(status='running', axis=a.axis, input_sha256=inputs, source_hashes={p: base.sha(ROOT / p) for p in SOURCES}); write(out / 'receipt.json', rc); t0 = time.perf_counter()
    try:
        torch.set_num_threads(8)
        cache = OUT / 'embeddings_qwen3_0.6b.npz'
        allnames = sorted({display(i) for it in items for i in it})
        if cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                cn = list(z['names']); E = z['E']
            missing = [n for n in allnames if n not in set(cn)]
            if missing:
                E = np.vstack([E, embeddings(missing)]); cn = cn + missing; np.savez_compressed(cache, names=np.array(cn), E=E)
        else:
            cn = allnames; E = embeddings(cn); np.savez_compressed(cache, names=np.array(cn), E=E)
        emb_index = {n: i for i, n in enumerate(cn)}
        rc['embedding_cache_sha256'] = base.sha(cache); rc['embedding_model'] = 'Qwen/Qwen3-Embedding-0.6B (local, last-token pooling, L2-normalised)'
        recs = []
        for seed in SEEDS:
            r, arr = one(items, fam, groups, names, seed, a.axis, emb_index, E); recs.append(r)
            write(out / f'seed{seed}.json', r); np.savez_compressed(out / f'seed{seed}_arrays.npz', **arr)
            print('SEED', seed, {k: round(v, 4) for k, v in r['macro'].items()}, r['info'], flush=True)
        summ = {k: dict(mean=float(np.mean([r['contrasts'][k]['delta'] for r in recs])), above=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in recs)),
                        below=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in recs))) for k in recs[0]['contrasts']}
        summ['macro_means'] = {k: float(np.mean([r['macro'][k] for r in recs])) for k in recs[0]['macro']}
        write(out / 'summary.json', summ)
        for rel, h in rc['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        rc['status'] = 'complete'
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; write(out / 'receipt.json', rc)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
