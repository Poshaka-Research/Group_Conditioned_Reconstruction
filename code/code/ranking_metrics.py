"""Binary user-food ranking metrics, version binary-distinct-v1.

Repeated consumption events identify one relevant food. Predictions receive a
binary gain only on their first occurrence; later repetitions keep their rank
but earn no extra gain. Empty targets have zero recall and NDCG. Precision uses
the requested K, including for short slates. Candidate masking is the caller's
responsibility and does not change the target set.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch

METRIC_VERSION = "binary-distinct-v1"


def distinct_relevance_counts(ground_truth: Sequence[Iterable[int]], *, device=None) -> torch.Tensor:
    """Count distinct relevant item IDs for each user, independent of events."""
    return torch.tensor([len({int(i) for i in items}) for items in ground_truth],
                        dtype=torch.float32, device=device)


def binary_metrics_from_hits(hits: torch.Tensor, n_relevant: torch.Tensor, k: int) -> dict:
    """Return per-user tensors for binary gains and distinct target counts.

    `hits` has shape (users, ranks), with at most one gain per predicted item.
    Matrix top-k produces unique item IDs, so its binary membership matrix
    already meets this contract. `n_relevant` counts distinct IDs, not events.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if hits.ndim != 2 or n_relevant.ndim != 1 or hits.shape[0] != n_relevant.numel():
        raise ValueError("expected hits (users, ranks) and n_relevant (users,)")
    gains = hits[:, :k].to(dtype=torch.float32)
    counts = n_relevant.to(device=gains.device, dtype=gains.dtype)
    discounts = 1.0 / torch.log2(torch.arange(2, k + 2, device=gains.device, dtype=gains.dtype))
    correct = gains.sum(1)
    dcg = (gains * discounts[:gains.shape[1]]).sum(1)
    ideal_length = counts.clamp(min=0, max=k).long()
    cumulative = torch.cat((discounts.new_zeros(1), discounts.cumsum(0)))
    idcg = cumulative[ideal_length]
    return {
        "recall": torch.where(counts > 0, correct / counts.clamp_min(1), torch.zeros_like(correct)),
        "precision": correct / k,
        "ndcg": torch.where(idcg > 0, dcg / idcg.clamp_min(1), torch.zeros_like(dcg)),
        "n_relevant": counts,
    }


def binary_ranking_metrics(order_items: Iterable[int], relevant: Iterable[int], k: int) -> dict:
    """Scalar companion for slate evaluators, with the same binary semantics."""
    if k <= 0:
        raise ValueError("k must be positive")
    truth = {int(i) for i in relevant}
    seen = set()
    correct, dcg = 0, 0.0
    for rank, item in enumerate(order_items, start=1):
        if rank > k:
            break
        item = int(item)
        if item in truth and item not in seen:
            correct += 1
            dcg += 1.0 / math.log2(rank + 1)
        seen.add(item)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(truth), k) + 1))
    return {"recall": correct / len(truth) if truth else 0.0,
            "precision": correct / k, "ndcg": dcg / idcg if idcg else 0.0,
            "n_relevant": len(truth)}
