"""Profile-conditioned set-completion model: the group enters only through its training frequency profile, via shared parameters."""
from __future__ import annotations
import torch
from torch import nn
from set_transformer_baseline import SetCompletion


def profile(counts: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """log(1 + c) / log(1 + n), rows = groups or queries; n >= 1."""
    return torch.log1p(counts.clamp_min(0)) / torch.log1p(n.clamp_min(1).to(counts.dtype))[:, None]


class ProfileSetCompletion(SetCompletion):
    def __init__(self, items: int, dim: int = 64, heads: int = 4, dropout: float = .1):
        super().__init__(items, 1, False, dim, heads, dropout)
        self.penc = nn.Sequential(nn.Linear(items, dim), nn.ReLU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.penc[2].weight); nn.init.zeros_(self.penc[2].bias)
        self.pscale = nn.Parameter(torch.zeros(1)); self.pgain = nn.Parameter(torch.zeros(items))

    def forward(self, query: torch.Tensor, prof: torch.Tensor) -> torch.Tensor:
        b, m = query.shape
        assert m == self.items and prof.shape == (b, m)
        counts = query.sum(1).long(); L = int(max(1, counts.max()))
        order = torch.argsort(-query, dim=1, stable=True)[:, :L]
        pad = torch.arange(L, device=query.device)[None, :] >= counts[:, None]
        h = self.emb(torch.where(pad, torch.full_like(order, self.items), order))
        pad_eff = pad.clone(); pad_eff[counts == 0, 0] = False
        for blk in self.blocks:
            h = blk(h, pad_eff)
        pooled, _ = self.pool(self.seed.expand(b, -1, -1), h, h, key_padding_mask=pad_eff, need_weights=False)
        z = pooled[:, 0] + self.penc(prof)
        logits = self.out(z) + (self.pscale + self.pgain) * prof
        assert logits.shape == (b, m)
        return logits
