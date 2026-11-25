"""Common candidate pool and candidate features at arbitrary item IDs (plan task W1)."""
from __future__ import annotations
import numpy as np
from learned_recipe_fusion import inputs

FIXED = np.array([.5, .25, .25])


def ranks(score: np.ndarray, query: np.ndarray) -> np.ndarray:
    """1-based rank of every eligible item; observed items get rank m+1 and never enter a pool."""
    eligible = query == 0
    order = np.argsort(-np.where(eligible, score, -np.inf), axis=1, kind='stable')
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(1, query.shape[1] + 1), query.shape), axis=1)
    return np.where(eligible, rank, query.shape[1] + 1)


def common_pool(rank_a: np.ndarray, rank_b: np.ndarray, query: np.ndarray, size: int = 100):
    eligible = query == 0
    s = np.where(eligible, 1 / (60 + rank_a) + 1 / (60 + rank_b), -np.inf)
    ids = np.argsort(-s, axis=1, kind='stable')[:, :size]
    assert np.all(np.take_along_axis(eligible, ids, axis=1)), 'observed item in pool'
    return ids, np.where(eligible, s, 0.0)


def features_at(scores: list, query: np.ndarray, group: np.ndarray, train: np.ndarray, train_group: np.ndarray,
                ids: np.ndarray, mode: str) -> np.ndarray:
    """The 31 inputs() features gathered at `ids`; mode in {'conditioned', 'frequency', 'blind'}."""
    if mode not in ('conditioned', 'frequency', 'blind'):
        raise ValueError(mode)
    p = inputs(scores, query, group, train, train_group)
    eligible = query == 0; n = len(query); rows = np.arange(n)[:, None]
    zs = []
    for score in scores:
        count = eligible.sum(1, keepdims=True)
        mean = np.where(eligible, score, 0).sum(1, keepdims=True) / count
        std = np.sqrt(np.where(eligible, (score - mean) ** 2, 0).sum(1, keepdims=True) / count)
        zs.append(np.where(eligible, (score - mean) / np.maximum(std, 1e-8), 0))
    zs = np.stack(zs, axis=2).astype(np.float32)
    pop = np.log1p(train.sum(0)) / np.log1p(len(train))
    gp = np.stack([np.log1p(train[train_group == g].sum(0)) / np.log1p(max(1, (train_group == g).sum())) for g in range(10)])
    qf = p['qf']; k = ids.shape[1]
    cf = np.concatenate([p['rr'][rows, ids, :] * 60, zs[rows, ids, :], np.broadcast_to(qf[:, None, :], (n, k, qf.shape[1])),
                         np.broadcast_to(pop, (n, len(pop)))[rows, ids, None], gp[group[:, None], ids, None],
                         np.broadcast_to(np.eye(10)[group, None, :], (n, k, 10))], axis=2).astype(np.float32)
    if mode == 'frequency':
        cf[:, :, 21:31] = 0
    elif mode == 'blind':
        cf[:, :, 20:31] = 0
    assert cf.shape == (n, k, 31)
    return cf


def pool_scores(model, cf: np.ndarray, ids: np.ndarray, background: np.ndarray, eta: float) -> np.ndarray:
    """Inside the pool blend pool order with classifier rank; outside keep the pool score order."""
    if not 0 <= eta <= 1:
        raise ValueError('Invalid blend')
    n, k = ids.shape; position = np.arange(1, k + 1)[None, :]
    out = background.astype(np.float64) - 1
    if eta == 0:
        inside = np.broadcast_to(1 / (60 + position), (n, k)).copy()
    else:
        prob = model.predict_proba(cf.reshape(n * k, -1))[:, 1].reshape(n, k)
        order = np.argsort(-prob, axis=1, kind='stable'); rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(position, rank.shape), axis=1)
        inside = (1 - eta) / (60 + position) + eta / (60 + rank)
    np.put_along_axis(out, ids, inside, axis=1)
    return out
