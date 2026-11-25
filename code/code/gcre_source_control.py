"""Source-separated group-blind controls for the GCRE recipe pipeline.

Cuisine labels may be used externally for macro weighting and model selection;
these adapters never provide them as prediction features. Ingredient and source
signals can still correlate with cuisine, so blindness is to the explicit ID.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import numpy as np
import torch
from masked_set_ranker import MaskedSetRanker
from learned_recipe_fusion import inputs


class BlindMaskedSetRanker(MaskedSetRanker):
    """Parameter-matched ranker that uses one shared trainable bias/gate row."""

    def forward(self, query: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        # Construct IDs without consulting group values, preserving device and shape.
        blind = torch.zeros(query.shape[0], dtype=torch.long, device=query.device)
        return super().forward(query, blind)


def blind_inputs(scores: list, query: np.ndarray, group: np.ndarray,
                 train: np.ndarray, train_group: np.ndarray) -> dict:
    """Keep true query IDs only for macro weighting, never in feature columns.

    Callers must use only `gate_features(pack, cuisine=False)` for prediction:
    `pack['group']` is intentionally retained for stratified weights/reporting.
    """
    for name, labels, n in (('group', group, len(query)), ('train_group', train_group, len(train))):
        if (not isinstance(labels, np.ndarray) or labels.shape != (n,) or
                not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels >= 10))):
            raise ValueError(f'{name} must contain one integer cuisine ID in [0, 9] per row')
    pack = inputs(scores, query, np.zeros(len(query), dtype=np.int64), train,
                  np.zeros(len(train), dtype=np.int64))
    features = pack['candidate_features']
    if features.shape[-1] != 31:
        raise ValueError('Expected the original 31 candidate features')
    # 19 = global popularity; 20 = group popularity; 21:31 = group one-hot.
    features[:, :, 20:31] = 0
    pack['group'] = group.copy()
    return pack


def fit_pooled_ease(train: np.ndarray, val: tuple[np.ndarray, np.ndarray],
                    val_group: np.ndarray, lambdas: Sequence[float],
                    ease_fn: Callable, metric_fn: Callable, macro_fn: Callable
                    ) -> tuple[np.ndarray, float, list[float]]:
    """Fit only pooled matrices; select lambda by labelled validation macro NDCG.

    Returned single matrix must be applied to every group. No group-specific
    matrix is fitted, selected, or required for prediction.
    """
    if len(lambdas) == 0:
        raise ValueError('At least one lambda is required')
    tx = torch.from_numpy(train.astype(np.float64))
    q, target = val
    scores, matrices = [], []
    for lam in lambdas:
        matrix = ease_fn(tx, lam).numpy()
        scores.append(float(macro_fn(metric_fn(q @ matrix, q, target)['ndcg@20'], val_group)))
        matrices.append(matrix)
    best = int(np.argmax(scores))
    return matrices[best], lambdas[best], scores
