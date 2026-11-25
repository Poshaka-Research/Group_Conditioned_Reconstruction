"""RecipeMind-style baseline, reimplemented from the published architecture (docs/GCRE_RECIPEMIND_2026-11-17/PROTOCOL.md)."""
from __future__ import annotations
import argparse
import json
import math
import time
import numpy as np
import torch
from torch import nn
import gcre_set_extensions as se
import gcre_partition_data as pdata

ROOT = se.ROOT; base = se.base; DEV = se.DEV; run = se.run; O = ROOT / 'output'
PROTOCOL = 'docs/GCRE_RECIPEMIND_2026-11-17/PROTOCOL.md'
SOURCES = ['setup/gcre_recipemind_style.py', 'setup/gcre_set_extensions.py', PROTOCOL]
OUT = O / 'gcre_recipemind_20261117'
nd = lambda s, q, t: base.metrics(s, q, t)['ndcg@20']
CORR = math.sqrt(math.log(0.2) / -2.0)


class MAB(nn.Module):
    def __init__(self, dim=128, heads=8):
        super().__init__(); self.att = nn.MultiheadAttention(dim, heads, batch_first=True); self.n1 = nn.LayerNorm(dim); self.n2 = nn.LayerNorm(dim)
        self.rff = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU())

    def forward(self, x, y, pad):                                   # x attends over y
        a, _ = self.att(x, y, y, key_padding_mask=pad, need_weights=False); h = self.n1(x + a); return self.n2(h + self.rff(h))


class RecipeMindStyle(nn.Module):
    def __init__(self, items, groups, cond):
        super().__init__(); self.items, self.cond = items, cond
        self.vec = nn.Embedding(items + groups + 1, 300, padding_idx=items + groups)          # items, cuisine tokens, pad
        self.mlp = nn.Sequential(nn.Linear(300, 128), nn.Dropout(.025), nn.ReLU(), nn.Linear(128, 128), nn.Dropout(.025), nn.ReLU())
        self.pmx = nn.ModuleList([MAB() for _ in range(3)]); self.sab = nn.ModuleList([MAB() for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(256, 128), nn.Dropout(.025), nn.ReLU(), nn.Linear(128, 1))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)

    def encode_set(self, idx, pad):
        return self.mlp(self.vec(idx)) * (~pad).unsqueeze(2)

    def forward(self, idx, pad, cand):
        """idx [B, L] set element ids (pad = items+groups), pad [B, L] bool, cand [B] -> [B] affinity."""
        eQ = self.encode_set(idx, pad); eA = self.mlp(self.vec(cand)).unsqueeze(1); m = (~pad).unsqueeze(2)
        for pmx, sab in zip(self.pmx, self.sab):
            eA = pmx(eA, eQ, pad); eQ = sab(eQ, eQ, pad) * m
        return self.head(torch.cat([eA[:, 0], (eQ * m).sum(1)], 1)).squeeze(1)


def set_tensor(q_rows, g_rows, items, groups, cond):
    """Padded id matrix for multi-hot rows; appends the cuisine token when conditioned."""
    B = q_rows.shape[0]; cnt = q_rows.sum(1).long(); L = int(cnt.max()) + (1 if cond else 0); padid = items + groups
    order = torch.argsort(-q_rows, dim=1, stable=True)[:, :max(1, int(cnt.max()))]; ar = torch.arange(order.shape[1], device=q_rows.device)[None]
    idx = torch.where(ar < cnt[:, None], order, torch.full_like(order, padid))
    if cond:
        idx = torch.cat([(items + g_rows.long())[:, None], idx], 1)
    return idx, idx == padid


def spmi(Xc, MS, a, sizes):
    """sPMIr for sets given as multi-hot MS [B, m] and candidates a [B], counted over the rows of Xc."""
    R = Xc.shape[0]; inS = (Xc @ MS.T) == sizes[None, :]                              # [n, B] recipe contains S
    rS = inS.sum(0).float(); hasA = Xc[:, a] > 0; rA = hasA.sum(0).float(); rSA = (inS & hasA).sum(0).float()
    return torch.log(rSA.clamp_min(1e-12) / (rS * rA / R + torch.sqrt(torch.maximum(rS, rA)) * CORR))


def score_all(model, q, g, items, groups, cond, bs=64):
    """Affinity of every item to each query set; [n, items]."""
    model.eval(); out = np.zeros(q.shape, np.float32); allc = torch.arange(items, device=DEV)
    with torch.no_grad():
        for i in range(0, len(q), bs):
            qb = torch.as_tensor(q[i:i + bs], dtype=torch.float32, device=DEV); gb = torch.as_tensor(g[i:i + bs], device=DEV)
            idx, pad = set_tensor(qb, gb, items, groups, cond); B, L = idx.shape
            s = model(idx.repeat_interleave(items, 0), pad.repeat_interleave(items, 0), allc.repeat(B))
            out[i:i + bs] = s.view(B, items).cpu().numpy()
    return out


def fit(x, g, vq, vt, vg, cond, init, salt):
    items, G = x.shape[1], 10; torch.manual_seed(init); model = RecipeMindStyle(items, G, cond).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    X = torch.as_tensor(x, dtype=torch.float32, device=DEV); tg = torch.as_tensor(g, device=DEV); Xg = [X[tg == k] for k in range(G)]
    gen = torch.Generator(device=DEV).manual_seed(salt * 10000 + init); rng = np.random.default_rng(salt * 10000 + init)
    vs = rng.choice(len(vq), size=min(1000, len(vq)), replace=False); vqs, vts, vgs = vq[vs], vt[vs], vg[vs]
    best = -np.inf; stale = 0; state = None; ep = 0
    for ep in range(30):
        model.train()
        for _ in range(8):
            for ids in torch.randperm(len(x), device=DEV, generator=gen).split(1024):
                full = X[ids]; nitem = full.sum(1); n = torch.minimum(torch.randint(2, 5, (len(ids),), device=DEV, generator=gen).float(), nitem)
                rank = torch.rand(full.shape, device=DEV, generator=gen).masked_fill(full == 0, 2).argsort(1).argsort(1)
                sub = full * (rank < n[:, None]); a = (full * (rank == 0)).argmax(1); MS = sub.clone(); MS[torch.arange(len(ids)), a] = 0
                keep = MS.sum(1) >= 1; MS, a, gb = MS[keep], a[keep], tg[ids][keep]; sizes = MS.sum(1)
                if cond:
                    y = torch.empty(len(a), device=DEV)
                    for k in torch.unique(gb).tolist():
                        mk = gb == k; y[mk] = spmi(Xg[k], MS[mk], a[mk], sizes[mk])
                else:
                    y = spmi(X, MS, a, sizes)
                idx, pad = set_tensor(MS, gb, items, G, cond)
                loss = torch.sqrt(nn.functional.mse_loss(model(idx, pad, a), y))
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
        v = base.macro(nd(score_all(model, vqs, vgs, items, G, cond), vqs, vts), vgs)
        if v > best:
            best = v; stale = 0; state = {k: t_.detach().clone() for k, t_ in model.state_dict().items()}
        elif ep > 10:
            stale += 1
        if stale >= 5:
            break
    model.load_state_dict(state); return model, best, ep + 1


def one(seed):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); gv, ge = g[val], g[test]; met = {}; info = {}
    for cond in (False, True):
        name = 'rm_cond' if cond else 'rm_blind'; t0 = time.perf_counter()
        fits = [fit(x[tr], g[tr], vq, vt, gv, cond, i, seed) for i in (901, 902)]
        met[name] = nd(np.mean([score_all(m, tq, ge, x.shape[1], 10, cond) for m, _, _ in fits], axis=0), tq, tt)
        info[name] = dict(validation=[b for _, b, _ in fits], epochs=[e for _, _, e in fits], seconds=time.perf_counter() - t0)
        print('FIT', seed, name, round(base.macro(met[name], ge), 4), info[name], flush=True)
    with np.load(O / f'gcre_set_transformer_20261115/s{seed}/test_arrays.npz') as z:
        assert np.array_equal(z['family'], fam[test]) and np.array_equal(z['group'], ge); met['gcre'] = z['gcre|ndcg@20'].copy(); met['set_cond'] = z['set_conditioned|ndcg@20'].copy()
    b = lambda d_: run.bootstrap(d_, ge, fam[test])
    c = dict(rm_cond_minus_rm_blind=b(met['rm_cond'] - met['rm_blind']), rm_blind_minus_gcre=b(met['rm_blind'] - met['gcre']), rm_cond_minus_gcre=b(met['rm_cond'] - met['gcre']),
             rm_cond_minus_set_cond=b(met['rm_cond'] - met['set_cond']))
    np.savez_compressed(OUT / f'seed{seed}_arrays.npz', group=ge, family=fam[test], **met)
    return dict(seed=seed, macro={k: base.macro(v, ge) for k, v in met.items()}, contrasts=c, info=info)


def verify():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0; assert json.loads((OUT / 'receipt.json').read_text())['status'] == 'complete'
    for s in pdata.SEEDS:
        r = json.loads((OUT / f'seed{s}.json').read_text())
        with np.load(OUT / f'seed{s}_arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        with np.load(O / f'gcre_partitions_20261115/s{s}/conditioned/learned/test_arrays.npz') as z:
            assert np.array_equal(z['reranker|ndcg@20'], a['gcre']); n += 1
        for name, ref in r['contrasts'].items():
            u, v = name.split('_minus_'); rep = run.bootstrap(a[u] - a[v], a['group'], a['family'])
            assert abs(rep['delta'] - ref['delta']) < 1e-9 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-9), (s, name); n += 1
        for k, v in r['macro'].items():
            assert abs(base.macro(a[k], a['group']) - v) < 1e-12; n += 1
    dest.write_text(json.dumps(dict(status='passed', checks=n, scope='parent-array identity, macro and interval replay from saved per-query arrays'), indent=2)); print('verification passed', n)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
    if a.verify:
        return verify()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True); torch.set_num_threads(4)
    rc = dict(status='running', source_hashes={p: base.sha(ROOT / p) for p in SOURCES}); se.save(OUT / 'receipt.json', rc); t0 = time.perf_counter(); rs = []
    try:
        for s in pdata.SEEDS:
            r = one(s); rs.append(r); se.save(OUT / f'seed{s}.json', r); print('SEED', s, {k: round(v, 4) for k, v in r['macro'].items()}, flush=True)
        summ = dict(macro={k: float(np.mean([r['macro'][k] for r in rs])) for k in rs[0]['macro']},
                    contrasts={k: dict(mean=float(np.mean([r['contrasts'][k]['delta'] for r in rs])), above=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in rs)),
                                       below=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in rs))) for k in rs[0]['contrasts']})
        se.save(OUT / 'summary.json', summ)
        for rel, h in rc['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        rc['status'] = 'complete'
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; se.save(OUT / 'receipt.json', rc)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
