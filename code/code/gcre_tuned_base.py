"""Candidate generation and blending anchored on validation-selected fusion weights."""
from __future__ import annotations
import numpy as np
from learned_recipe_fusion import WEIGHTS, inputs

FIXED = (.5, .25, .25)


def select_weights(rr: np.ndarray, query: np.ndarray, target: np.ndarray, group: np.ndarray,
                   metric_fn, macro_fn) -> tuple[np.ndarray, list[dict]]:
    """First maximum over the quarter-simplex of macro NDCG@20; mirrors constant fusion."""
    curve = [dict(weights=w.tolist(), score=float(macro_fn(metric_fn(rr @ w, query, target)['ndcg@20'], group)))
             for w in WEIGHTS]
    best = max(curve, key=lambda c: c['score'])
    return np.array(best['weights']), curve


def tuned_pack(scores: list, query: np.ndarray, group: np.ndarray, train: np.ndarray,
               train_group: np.ndarray, weights, dtype=np.float64) -> dict:
    """Rebuild the 31 candidate features for the top-100 pool of rr @ weights.

    dtype=np.float32 with FIXED weights reproduces ``inputs`` exactly; np.float64
    matches how constant fusion computes its scores.
    """
    p = inputs(scores, query, group, train, train_group)     # validates; rr [n,m,3], qf [n,13]
    w = np.asarray(weights, dtype=dtype)
    if w.shape != (3,) or (w < 0).any() or not np.isclose(w.sum(), 1):
        raise ValueError('weights must be three non-negative numbers summing to one')
    eligible = query == 0; n = len(query); rr = p['rr']; qf = p['qf']
    generator = rr @ w                                        # [n, m]
    ids = np.argsort(-np.where(eligible, generator, -np.inf), axis=1, kind='stable')[:, :100]
    zs = []
    for score in scores:
        count = eligible.sum(1, keepdims=True)
        mean = np.where(eligible, score, 0).sum(1, keepdims=True) / count
        std = np.sqrt(np.where(eligible, (score - mean) ** 2, 0).sum(1, keepdims=True) / count)
        zs.append(np.where(eligible, (score - mean) / np.maximum(std, 1e-8), 0))
    zs = np.stack(zs, axis=2).astype(np.float32)
    pop = np.log1p(train.sum(0)) / np.log1p(len(train))
    gp = np.stack([np.log1p(train[train_group == g].sum(0)) / np.log1p(max(1, (train_group == g).sum())) for g in range(10)])
    r = np.arange(n)[:, None]
    cf = np.concatenate([rr[r, ids, :] * 60, zs[r, ids, :], np.broadcast_to(qf[:, None, :], (n, 100, qf.shape[1])),
                         np.broadcast_to(pop, (n, len(pop)))[r, ids, None], gp[group[:, None], ids, None],
                         np.broadcast_to(np.eye(10)[group, None, :], (n, 100, 10))], axis=2).astype(np.float32)
    assert cf.shape == (n, 100, 31) and ids.shape == (n, 100)
    return dict(rr=rr, qf=qf, candidate_features=cf, candidate_ids=ids, group=group, query=query,
                generator=generator, weights=w)


def tuned_scores(model, pack: dict, eta: float) -> np.ndarray:
    """Blend classifier ranks with the pack's own generator order; background keeps that order."""
    if not 0 <= eta <= 1:
        raise ValueError('Invalid blend')
    ids = pack['candidate_ids']; n = len(ids)
    out = pack['generator'].astype(np.float64) - 1            # all negative: at most 1/61 - 1
    position = np.arange(1, 101)[None, :]
    if eta == 0:
        inside = np.broadcast_to(1 / (60 + position), (n, 100)).copy()
    else:
        prob = model.predict_proba(pack['candidate_features'].reshape(n * 100, -1))[:, 1].reshape(n, 100)
        order = np.argsort(-prob, axis=1, kind='stable'); rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(position, rank.shape), axis=1)
        inside = (1 - eta) / (60 + position) + eta / (60 + rank)
    np.put_along_axis(out, ids, inside, axis=1)
    return out
