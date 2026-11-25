"""Study L: linear-stage upgrades from the literature scan (docs/GCRE_LINEAR_UPGRADES_2026-11-16/PROTOCOL.md). CPU only."""
from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import torch
import gcre_linear_axis as la
import indic_completion as base

ROOT = la.ROOT
PROTOCOL = 'docs/GCRE_LINEAR_UPGRADES_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_linear_upgrades.py', 'setup/gcre_linear_axis.py', 'setup/indic_completion.py', PROTOCOL]
OUT = ROOT / 'output/gcre_linear_upgrades_20261116'
AXIS_OUT = ROOT / 'output/gcre_axis_external_20261115'
SEEDS = [12093021, 12093022, 12093023, 12093024, 12093025]
L1_LAMBDAS = [0, .1, .25, .5, .75, .9]; ETAS = [0, .05, .1, .25, .5, 1]; PS = [.1, .25, .33, .5, .67]; WS = [1, 5, 25]
KAPPAS = [.1, 1, 10, 100, 1000, 10000]
nd = lambda s, q, t: base.metrics(s, q, t)['ndcg@20']


def solve(Gm, lam, p=0.0, mu=0.0, B0=None):
    """argmin ||X-XB||^2 + B'diag(Lam)B + mu||B-B0||^2 s.t. diag(B)=0, Lam = lam + p/(1-p) diag(G). Torch float64."""
    d = torch.diagonal(Gm)
    lamv = lam + (p / (1 - p)) * d if p > 0 else torch.full_like(d, float(lam))
    P = torch.linalg.inv(Gm + torch.diag(lamv + mu))
    R = Gm + mu * B0 if (B0 is not None and mu > 0) else Gm
    PR = P @ R
    gamma = torch.diagonal(PR) / torch.diagonal(P)
    return PR - P * gamma[None, :]


def macro_val(scores, q, t, g, G):
    return la.macro_g(nd(scores, q, t), g, G)


def group_select(Gs, pool, lam, p, vq, vt, gv, G, mus=la.MUS):
    """Per-group mu chosen on that group's validation queries; pool kept unless strictly better (the cond rule)."""
    chosen = {}
    for k in range(G):
        iv = np.flatnonzero(gv == k); bestv = float(nd(vq[iv] @ pool.numpy(), vq[iv], vt[iv]).mean()); ch = pool
        for mu in mus:
            b = solve(Gs[k], lam, p, mu, pool); v = float(nd(vq[iv] @ b.numpy(), vq[iv], vt[iv]).mean())
            if v > bestv:
                bestv = v; ch = b
        chosen[k] = ch
    return chosen


def apply(chosen, q, g):
    out = np.zeros_like(q)
    for k, B in chosen.items():
        i = np.flatnonzero(g == k); out[i] = q[i] @ B.numpy()
    return out


def calibrate(scores, q, typ_of_query, target, lam):
    """Greedy Steck-style re-ranking of the top 100 toward a binary typical-share target; returns rank scores."""
    n = len(q); s = np.where(q > 0, -np.inf, scores); top = np.argsort(-s, axis=1, kind='stable')[:, :100]
    sv = np.take_along_axis(s, top, 1); lo = sv.min(1, keepdims=True); hi = sv.max(1, keepdims=True); sn = (sv - lo) / np.maximum(hi - lo, 1e-12)
    ist = np.take_along_axis(typ_of_query, top, 1).astype(float)
    taken = np.zeros_like(sn, bool); cnt = np.zeros(n); rel = np.zeros(n); order = np.zeros((n, 20), int); eps = .01
    t = np.clip(target, eps, 1 - eps)[:, None]
    for step in range(20):
        qshare = np.clip((cnt[:, None] + ist) / (step + 1), eps, 1 - eps)
        kl = t * np.log(t / qshare) + (1 - t) * np.log((1 - t) / (1 - qshare))
        obj = (1 - lam) * (rel[:, None] + sn) - lam * kl
        obj[taken] = -np.inf; c = obj.argmax(1)
        order[:, step] = c; taken[np.arange(n), c] = True; cnt += ist[np.arange(n), c]; rel += sn[np.arange(n), c]
    out = np.full(scores.shape, -np.inf); items = np.take_along_axis(top, order, 1)
    np.put_along_axis(out, items, 1000.0 - np.arange(20)[None, :], 1)
    return out


def one(items, fam, groups, names, seed, axis):
    rec, arrays, (tq, tt, systems) = la.one_seed(items, fam, groups, names, seed, False)
    with np.load(AXIS_OUT / f'{axis}/seed{seed}_arrays.npz') as z:
        assert np.allclose(arrays['blind_pooled|ndcg@20'], z['blind_pooled|ndcg@20'], atol=1e-9)
        assert np.allclose(arrays['conditioned_shrunk|ndcg@20'], z['conditioned_shrunk|ndcg@20'], atol=1e-9)
    x, parts, vocab, ok, counts = la.matrix(items, fam, groups, names, seed); G = len(names); tr, va, te = parts
    vq, vt = base.queries(x[va], seed + 1000); assert np.array_equal(base.queries(x[te], seed + 2000)[0], tq)
    gt, gv, ge = groups[tr], groups[va], groups[te]; fe = fam[te]; N = len(tr)
    X = torch.from_numpy(x[tr]); Gall = X.T @ X
    Gs = {k: X[torch.from_numpy(gt == k)].T @ X[torch.from_numpy(gt == k)] for k in range(G)}
    lam0 = rec['pooled_lambda']; pool = base.ease_B(X.clone(), lam0)
    assert torch.allclose(solve(Gall, lam0), pool, atol=1e-8), 'solver does not reproduce base.ease_B'
    k0 = 0; mu0 = 10.0; xg = X[torch.from_numpy(gt == k0)]
    assert torch.allclose(solve(Gs[k0], lam0, 0, mu0, pool), base.ease_region_shrunk_B(xg, pool, lam0, mu0), atol=1e-7), 'shrunk solver mismatch'
    cond_sel = {}
    for k in range(G):
        mu = rec['selections'][names[k]]['mu']; cond_sel[k] = pool if mu is None else base.ease_region_shrunk_B(X[torch.from_numpy(gt == k)], pool, lam0, mu)
    cond_v = apply(cond_sel, vq, gv); cond_t = apply(cond_sel, tq, ge)
    assert np.allclose(cond_t, systems['conditioned_shrunk'], atol=1e-8)
    met = {'blind': nd(systems['blind_pooled'], tq, tt), 'cond': nd(cond_t, tq, tt)}; info = dict(pooled_lambda=lam0)
    cnt_tr = x[tr].sum(0)
    # ---- L1 calibration (cuisine10 only)
    if axis == 'cuisine10':
        typ = np.zeros((G, x.shape[1]), bool)
        for k in range(G):
            typ[k, np.argsort(-x[tr][gt == k].sum(0), kind='stable')[:50]] = True
        tv = np.array([(vt[gv == k] * typ[k]).sum() / vt[gv == k].sum() for k in range(G)])      # validation target share per group
        head = np.zeros(x.shape[1], bool); head[np.argsort(-cnt_tr, kind='stable')[:int(np.ceil(.2 * x.shape[1]))]] = True
        def beyond(sc, q, t, g):
            top = np.argsort(-np.where(q > 0, -np.inf, sc), axis=1, kind='stable')[:, :20]
            share = typ[g][np.arange(len(g))[:, None], top].mean(1); tail_t = t * (~head)[None]; has = tail_t.sum(1) > 0
            tail = np.take_along_axis(tail_t, top, 1).sum(1)[has] / tail_t.sum(1)[has]
            return dict(typical_share=float(share.mean()), coverage=float(len(np.unique(top)) / x.shape[1]), tail_recall=float(tail.mean()))
        target_typ_test = float(np.mean([(tt[i] * typ[ge[i]]).sum() / tt[i].sum() for i in range(len(ge))]))
        curve = {}; base_v = macro_val(cond_v, vq, vt, gv, G); sel = 0
        for lam in L1_LAMBDAS:
            cv = calibrate(cond_v, vq, typ[gv], tv[gv], lam); ct = calibrate(cond_t, tq, typ[ge], tv[ge], lam)
            vv = macro_val(cv, vq, vt, gv, G); tn = nd(ct, tq, tt)
            curve[str(lam)] = dict(val_ndcg=vv, test_ndcg=la.macro_g(tn, ge, G), **beyond(ct, tq, tt, ge))
            if base_v - vv <= .002:
                sel = lam; met['L1_calibrated'] = tn
        info['L1'] = dict(selected_lambda=sel, curve=curve, test_target_typical_share=target_typ_test, uncalibrated=beyond(cond_t, tq, tt, ge),
                          validation_target_share_by_group={names[k]: float(tv[k]) for k in range(G)})
    # ---- L2 frequency + PMI
    def pmi_scores(q, g, eta, pooled):
        out = np.zeros_like(q)
        for k in ([None] if pooled else range(G)):
            rows = x[tr] if pooled else x[tr][gt == k]; n = len(rows); c = rows.sum(0); C = rows.T @ rows
            pmi = np.log((C + 1) * n / np.outer(c + 1, c + 1)); np.fill_diagonal(pmi, 0)
            idx = np.arange(len(q)) if pooled else np.flatnonzero(g == k)
            out[idx] = np.log1p(c)[None] + eta * (q[idx] @ pmi)
        return out
    for pooled, tag in ((False, 'L2_freq_pmi'), (True, 'L2_pooled_pmi')):
        best = max(ETAS, key=lambda e: macro_val(pmi_scores(vq, gv, e, pooled), vq, vt, gv, G))
        met[tag] = nd(pmi_scores(tq, ge, best, pooled), tq, tt); info[tag + '_eta'] = best
    # ---- L3 DLAE-style
    bestp = max(((lam, p) for lam in la.LAMS for p in PS), key=lambda lp: macro_val(vq @ solve(Gall, *lp).numpy(), vq, vt, gv, G))
    dpool = solve(Gall, *bestp); met['L3a_pooled_dlae'] = nd(tq @ dpool.numpy(), tq, tt); info['L3_lambda_p'] = bestp
    dsel = group_select(Gs, dpool, bestp[0], bestp[1], vq, vt, gv, G); met['L3b_group_dlae'] = nd(apply(dsel, tq, ge), tq, tt)
    # ---- L4 label columns
    oh = np.eye(G)[gt]
    def l4(lam, w):
        Xa = torch.from_numpy(np.hstack([x[tr], w * oh])); return base.ease_B(Xa, lam)
    def l4_scores(B, q, g, w):
        qa = np.hstack([q, w * np.eye(G)[g]]); return (qa @ B.numpy())[:, :x.shape[1]]
    best4 = None; bv = -np.inf
    for lam in la.LAMS:
        for w in WS:
            B = l4(lam, w); v = macro_val(l4_scores(B, vq, gv, w), vq, vt, gv, G)
            if v > bv:
                bv = v; best4 = (lam, w); B4 = B
    met['L4_label_columns'] = nd(l4_scores(B4, tq, ge, best4[1]), tq, tt); info['L4_lambda_w'] = best4
    # ---- L5 empirical-Bayes mu
    prof = lambda c, n: np.log1p(c) / np.log1p(n)
    pp = prof(cnt_tr, N); cos = {k: float(np.dot(prof(x[tr][gt == k].sum(0), (gt == k).sum()), pp) /
                                    (np.linalg.norm(prof(x[tr][gt == k].sum(0), (gt == k).sum())) * np.linalg.norm(pp))) for k in range(G)}
    for variant in ('L5a_eb_size', 'L5b_eb_size_cos'):
        def fit(kappa):
            return {k: solve(Gs[k], lam0, 0, kappa * N / (gt == k).sum() * (cos[k] if variant == 'L5b_eb_size_cos' else 1.0), pool) for k in range(G)}
        kb = max(KAPPAS, key=lambda kp: macro_val(apply(fit(kp), vq, gv), vq, vt, gv, G))
        met[variant] = nd(apply(fit(kb), tq, ge), tq, tt); info[variant + '_kappa'] = kb
    contr = {f'{k}_minus_cond': la.boot(v - met['cond'], ge, fe, G) for k, v in met.items() if k not in ('cond', 'blind')}
    contr.update({f'{k}_minus_blind': la.boot(met[k] - met['blind'], ge, fe, G) for k in ('cond', 'L2_freq_pmi', 'L2_pooled_pmi', 'L3a_pooled_dlae', 'L4_label_columns')})
    sizes = {k: int((gt == k).sum()) for k in range(G)}; small = sorted(sizes, key=sizes.get)[:3]
    small_d = {k: {names[g_]: float((met[k] - met['cond'])[ge == g_].mean()) for g_ in small} for k in met if k.startswith('L5') or k.startswith('L3b') or k.startswith('L4')}
    res = dict(seed=seed, axis=axis, macro={k: la.macro_g(v, ge, G) for k, v in met.items()}, contrasts=contr, info=info, small_groups=small_d)
    return res, dict(group=ge, family=fe, **met)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--axis', choices=['cuisine10', 'region14'], required=True); a = ap.parse_args()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    out = OUT / a.axis
    if out.exists():
        raise SystemExit('Refusing overwrite')
    items, fam, groups, names, inputs = la.load_indic(a.axis); out.mkdir(parents=True)
    write = lambda p, v: p.write_text(json.dumps(v, indent=2, allow_nan=False, ensure_ascii=False, default=float), encoding='utf-8')
    rc = dict(status='running', axis=a.axis, input_sha256=inputs, source_hashes={p: base.sha(ROOT / p) for p in SOURCES},
              environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__)); write(out / 'receipt.json', rc); t0 = time.perf_counter()
    try:
        torch.set_num_threads(8); recs = []
        for seed in SEEDS:
            r, arr = one(items, fam, groups, names, seed, a.axis); recs.append(r)
            write(out / f'seed{seed}.json', r); np.savez_compressed(out / f'seed{seed}_arrays.npz', **arr)
            print('SEED', seed, {k: round(v, 4) for k, v in r['macro'].items()}, flush=True)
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
