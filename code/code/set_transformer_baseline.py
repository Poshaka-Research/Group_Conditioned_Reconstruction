"""Attention-based set-completion baseline (Set Transformer style; Lee et al., ICML 2019). Our implementation."""
from __future__ import annotations
import torch
from torch import nn


class SAB(nn.Module):
    """Self-attention block: MHA + residual + LayerNorm, then FFN + residual + LayerNorm."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.att = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(dim); self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))

    def forward(self, h: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        a, _ = self.att(h, h, h, key_padding_mask=pad, need_weights=False)
        h = self.ln1(h + a)
        return self.ln2(h + self.ff(h))


class SetCompletion(nn.Module):
    def __init__(self, items: int, groups: int, conditioned: bool, dim: int = 64, heads: int = 4, dropout: float = .1):
        super().__init__()
        self.items = items; self.conditioned = conditioned
        self.emb = nn.Embedding(items + 1, dim, padding_idx=items)
        self.blocks = nn.ModuleList([SAB(dim, heads, dropout), SAB(dim, heads, dropout)])
        self.seed = nn.Parameter(torch.randn(1, 1, dim) * .1)
        self.pool = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out = nn.Linear(dim, items)
        if conditioned:
            self.gemb = nn.Embedding(groups, dim); nn.init.zeros_(self.gemb.weight)
            self.gbias = nn.Embedding(groups, items); nn.init.zeros_(self.gbias.weight)

    def forward(self, query: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
        b, m = query.shape
        assert m == self.items
        counts = query.sum(1).long(); L = int(max(1, counts.max()))
        order = torch.argsort(-query, dim=1, stable=True)[:, :L]                       # observed items first
        pad = torch.arange(L, device=query.device)[None, :] >= counts[:, None]          # [B, L]
        idx = torch.where(pad, torch.full_like(order, self.items), order)
        h = self.emb(idx)                                                               # [B, L, D]
        empty = counts == 0
        pad_eff = pad.clone(); pad_eff[empty, 0] = False                                # keep one slot for empty sets
        for blk in self.blocks:
            h = blk(h, pad_eff)
        pooled, _ = self.pool(self.seed.expand(b, -1, -1), h, h, key_padding_mask=pad_eff, need_weights=False)
        z = pooled[:, 0]                                                                # [B, D]
        if self.conditioned:
            z = z + self.gemb(group)
        logits = self.out(z)                                                            # [B, m]
        if self.conditioned:
            logits = logits + self.gbias(group)
        assert logits.shape == (b, m)
        return logits
