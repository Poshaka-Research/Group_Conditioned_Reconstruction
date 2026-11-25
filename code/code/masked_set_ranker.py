"""Small permutation-invariant masked rankers; experimental, no novelty claim."""
import torch
from torch import nn


class MaskedSetRanker(nn.Module):
    def __init__(self, items, groups, arm, dim=32):
        super().__init__()
        if arm not in ('linear', 'set', 'bias', 'conditioned'):
            raise ValueError(arm)
        self.arm = arm
        if arm == 'linear':
            self.linear = nn.Linear(items, items)
        else:
            self.embedding = nn.Parameter(torch.randn(items, dim) * 0.1)
            self.hidden = nn.Sequential(nn.Linear(2*dim, 64), nn.Tanh(), nn.Dropout(0.1))
            self.output = nn.Linear(64, items)
            if arm in ('bias', 'conditioned'):
                self.group_bias = nn.Embedding(groups, items)
                nn.init.zeros_(self.group_bias.weight)
            if arm == 'conditioned':
                self.gate = nn.Embedding(groups, dim)
                nn.init.zeros_(self.gate.weight)

    def forward(self, query, group):
        if self.arm == 'linear':
            return self.linear(query)
        n = query.sum(1, keepdim=True).clamp_min(1)
        summed = query @ self.embedding
        # Sum of elementwise products over distinct observed ingredient pairs.
        pairs = (summed.square() - query @ self.embedding.square()) * 0.5
        pairs = pairs / (n*(n-1)*0.5).clamp_min(1)
        if self.arm == 'conditioned':
            pairs = pairs * (1 + torch.tanh(self.gate(group)))
        scores = self.output(self.hidden(torch.cat((summed/n, pairs), 1)))
        if self.arm in ('bias', 'conditioned'):
            scores = scores + self.group_bias(group)
        return scores


def masked_loss(scores, query, target):
    if torch.any((query > 0) & (target > 0)) or torch.any(target.sum(1) == 0):
        raise ValueError('Targets must be nonempty and disjoint from inputs')
    logp = scores.masked_fill(query.bool(), -1e9).log_softmax(1)
    return -(logp * target).sum(1).div(target.sum(1)).mean()
