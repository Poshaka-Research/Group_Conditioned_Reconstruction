"""learned_recipe_fusion with the candidate-pool size K as a parameter. K = 100 reproduces the original exactly."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from learned_recipe_fusion import WEIGHTS, macro_weights  # noqa: F401  (re-exported)


def inputs(scores, query, group, train, train_group, K=100):
    if query.ndim != 2 or train.ndim != 2 or train.shape[1] != query.shape[1]:
        raise ValueError('Query and training matrices must have aligned item dimensions')
    for name, ids, rows in (('group', group, len(query)), ('train_group', train_group, len(train))):
        if (not isinstance(ids, np.ndarray) or ids.shape != (rows,) or not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= 10))):
            raise ValueError(f'{name} must contain one integer cuisine ID in [0, 9] per row')
    eligible = query == 0
    if not (eligible.sum(1) >= K).all():
        raise ValueError(f'Need {K} eligible candidates')
    rr = []; zs = []; tops = []; features = [np.log1p(query.sum(1))]
    for score in scores:
        if score.shape != query.shape or not np.isfinite(score).all():
            raise ValueError('Invalid scores')
        order = np.argsort(-np.where(eligible, score, -np.inf), axis=1, kind='stable')
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(np.arange(1, query.shape[1] + 1), query.shape), axis=1)
        rr.append(np.where(eligible, 1 / (60 + rank), 0))
        count = eligible.sum(1, keepdims=True)
        mean = np.where(eligible, score, 0).sum(1, keepdims=True) / count
        std = np.sqrt(np.where(eligible, (score - mean) ** 2, 0).sum(1, keepdims=True) / count)
        z = np.where(eligible, (score - mean) / np.maximum(std, 1e-8), 0)
        zs.append(z); top = order[:, :20]; tops.append(top)
        topz = np.take_along_axis(z, top, axis=1)
        p = np.exp(topz - topz.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        features += [topz[:, 0] - topz[:, 1], topz[:, 0] - topz[:, -1], -(p * np.log(np.maximum(p, 1e-30))).sum(1)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        features.append((tops[i][:, :, None] == tops[j][:, None, :]).any(2).mean(1))
    pop = np.log1p(train.sum(0)) / np.log1p(len(train))
    gp = np.stack([np.log1p(train[train_group == g].sum(0)) / np.log1p(max(1, (train_group == g).sum())) for g in range(10)])
    rr = np.stack(rr, axis=2).astype(np.float32); zs = np.stack(zs, axis=2).astype(np.float32)
    qf = np.stack(features, axis=1).astype(np.float32)
    generator = rr @ np.array([.5, .25, .25], dtype=np.float32)
    ids = np.argsort(-np.where(eligible, generator, -np.inf), axis=1, kind='stable')[:, :K]
    r = np.arange(len(query))[:, None]
    cf = np.concatenate([rr[r, ids, :] * 60, zs[r, ids, :], np.broadcast_to(qf[:, None, :], (len(query), K, qf.shape[1])),
                         np.broadcast_to(pop, (len(query), len(pop)))[r, ids, None], gp[group[:, None], ids, None],
                         np.broadcast_to(np.eye(10)[group, None, :], (len(query), K, 10))], axis=2).astype(np.float32)
    return dict(rr=rr, qf=qf, candidate_features=cf, candidate_ids=ids, group=group, query=query)


def fit_reranker(pack, target, leaves, iterations):
    ids = pack['candidate_ids']; K = ids.shape[1]; y = np.take_along_axis(target, ids, axis=1).reshape(-1)
    weight = np.repeat(macro_weights(pack['group']), K)
    return HistGradientBoostingClassifier(max_leaf_nodes=leaves, max_iter=iterations, learning_rate=.05, l2_regularization=10, early_stopping=False,
                                          random_state=12093002).fit(pack['candidate_features'].reshape(len(y), -1), y, sample_weight=weight)


def rerank_scores(model, pack, eta):
    if not 0 <= eta <= 1:
        raise ValueError('Invalid blend')
    ids = pack['candidate_ids']; n, K = ids.shape
    prob = model.predict_proba(pack['candidate_features'].reshape(n * K, -1))[:, 1].reshape(n, K)
    order = np.argsort(-prob, axis=1, kind='stable'); rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(1, K + 1), rank.shape), axis=1)
    inside = (1 - eta) / (60 + np.arange(1, K + 1)[None, :]) + eta / (60 + rank)
    out = pack['rr'] @ np.array([.5, .25, .25]) - 1
    np.put_along_axis(out, ids, inside, axis=1)
    return out
