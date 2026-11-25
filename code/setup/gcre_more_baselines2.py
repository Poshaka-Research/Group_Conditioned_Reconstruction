"""RecVAE and DiffRec-style baselines (docs/GCRE_MORE_BASELINES2_2026-11-17/PROTOCOL.md). Our implementations, adapted to masked completion."""
from __future__ import annotations
import argparse
import copy
import json
import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import gcre_set_extensions as se
import gcre_partition_data as pdata
from masked_set_ranker import masked_loss

ROOT = se.ROOT; base = se.base; DEV = se.DEV; run = se.run; O = ROOT / 'output'
PROTOCOL = 'docs/GCRE_MORE_BASELINES2_2026-11-17/PROTOCOL.md'
SOURCES = ['setup/gcre_more_baselines2.py', 'setup/gcre_set_extensions.py', PROTOCOL]
OUT = O / 'gcre_more_baselines2_20261117'
nd = lambda s, q, t: base.metrics(s, q, t)['ndcg@20']
LOG2PI = math.log(2 * math.pi)


def log_norm(z, mu, logvar):
    return -0.5 * (logvar + LOG2PI + (z - mu) ** 2 / logvar.exp())


class RecVAE(nn.Module):
    def __init__(self, V, G, cond):
        super().__init__(); self.cond, self.G = cond, G; d_in = V + (G if cond else 0)
        self.l1 = nn.Linear(d_in, 600); self.n1 = nn.LayerNorm(600); self.l2 = nn.Linear(600, 600); self.n2 = nn.LayerNorm(600)
        self.mu = nn.Linear(600, 200); self.lv = nn.Linear(600, 200); self.dec = nn.Linear(200, V)
        self.old = None                                                   # previous-epoch encoder for the composite prior

    def _inp(self, q, g, drop):
        h = F.normalize(q, dim=1)
        if drop:
            h = F.dropout(h, .5, self.training)
        return torch.cat([h, F.one_hot(g.long(), self.G).float()], 1) if self.cond else h

    def encode(self, q, g, drop=True):
        h = self._inp(q, g, drop); h1 = self.n1(F.silu(self.l1(h))); h2 = self.n2(F.silu(self.l2(h1) + h1))
        return self.mu(h2), self.lv(h2)

    def forward(self, q, g):
        mu, lv = self.encode(q, g); z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if self.training else mu
        return self.dec(z), mu, lv, z

    def kl(self, q, g, mu, lv, z):
        with torch.no_grad():
            if self.old is not None:
                om, ol = self.old.encode(q, g, drop=False)
            else:
                om, ol = torch.zeros_like(mu), torch.zeros_like(lv)
        comps = torch.stack([log_norm(z, torch.zeros_like(z), torch.zeros_like(z)) + math.log(3 / 20), log_norm(z, om, ol) + math.log(3 / 4),
                             log_norm(z, torch.zeros_like(z), torch.full_like(z, 10.0)) + math.log(1 / 10)], -1)
        return (log_norm(z, mu, lv) - torch.logsumexp(comps, -1)).sum(1)


class DiffDen(nn.Module):
    def __init__(self, V, G, cond, T=5):
        super().__init__(); self.cond, self.G, self.T = cond, G, T
        self.temb = nn.Embedding(T + 1, 16); self.l1 = nn.Linear(V + 16 + (G if cond else 0), 600); self.l2 = nn.Linear(600, V)

    def forward(self, xt, t, g):
        h = [F.normalize(xt, dim=1), self.temb(t)]
        if self.cond:
            h.append(F.one_hot(g.long(), self.G).float())
        return self.l2(torch.tanh(self.l1(torch.cat(h, 1))))


def predict(m, kind, q, g):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(q), 1024):
            tq = torch.as_tensor(q[i:i + 1024], dtype=torch.float32, device=DEV); tg = torch.as_tensor(g[i:i + 1024], device=DEV)
            out.append((m(tq, tg)[0] if kind == 'recvae' else m(tq, torch.zeros(len(tq), dtype=torch.long, device=DEV), tg)).cpu().numpy())
    return np.concatenate(out)


def fit(kind, x, g, vq, vt, vg, G, cond, hp, init, salt):
    torch.manual_seed(init); m = (RecVAE(x.shape[1], G, cond) if kind == 'recvae' else DiffDen(x.shape[1], G, cond)).to(DEV)
    tx = torch.as_tensor(x, dtype=torch.float32, device=DEV); tg = torch.as_tensor(g, device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(salt * 10000 + init); best = -np.inf; stale = 0; state = None; ep = 0
    if kind == 'recvae':
        enc = [p for n, p in m.named_parameters() if not n.startswith('dec')]; dec = list(m.dec.parameters())
        oe = torch.optim.Adam(enc, lr=1e-3); od = torch.optim.Adam(dec, lr=1e-3)
    else:
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        betas = torch.linspace(hp * 1e-2, hp * 2e-1, m.T, device=DEV); abar = torch.cat([torch.ones(1, device=DEV), torch.cumprod(1 - betas, 0)])
    def batches():
        for ids in torch.randperm(len(x), device=DEV, generator=gen).split(256):
            full = tx[ids]; rand = torch.rand(full.shape, device=DEV, generator=gen).masked_fill(full == 0, 2)
            yield full * (rand.argsort(1).argsort(1) < (full.sum(1) // 2)[:, None]), full, tg[ids]
    for ep in range(200):
        m.train()
        if kind == 'recvae':
            for phase, optimiser, reps in (('enc', oe, 3), ('dec', od, 1)):
                for _ in range(reps):
                    for q, full, gb in batches():
                        logits, mu, lv, z = m(q, gb)
                        loss = masked_loss(logits, q, full - q) + (hp * q.sum(1) * m.kl(q, gb, mu, lv, z)).mean() / max(1.0, float(q.sum(1).mean())) if phase == 'enc' \
                            else masked_loss(logits, q, full - q)
                        optimiser.zero_grad(set_to_none=True); loss.backward(); optimiser.step()
            m.old = copy.deepcopy(m).eval(); m.old.old = None
            for p_ in m.old.parameters():
                p_.requires_grad_(False)
        else:
            for q, full, gb in batches():
                t = torch.randint(1, m.T + 1, (len(q),), device=DEV, generator=gen); a = abar[t][:, None]
                xt = a.sqrt() * q + (1 - a).sqrt() * torch.randn(q.shape, device=DEV, generator=gen)
                loss = F.mse_loss(m(xt, t, gb), full); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        v = base.macro(nd(predict(m, kind, vq, vg), vq, vt), vg)
        if v > best:
            best = v; stale = 0; state = {k: t_.detach().clone() for k, t_ in m.state_dict().items() if not k.startswith('old.')}
        else:
            stale += 1
        if stale >= 20:
            break
    m.old = None; m.load_state_dict(state); return m, best, ep + 1


def one(seed):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); G = 10; gv, ge = g[val], g[test]
    xtr = x[tr].astype(np.float32); gtr = g[tr]; met = {}; info = {}
    for kind, grid in (('recvae', [0.005, 0.01]), ('diff', [0.01, 0.1])):
        for cond in (False, True):
            name = f"{kind}_{'cond' if cond else 'blind'}"; best = None
            for hp in grid:
                mods = [fit(kind, xtr, gtr, vq, vt, gv, G, cond, hp, i, seed) for i in (901, 902)]
                v = base.macro(nd(np.mean([predict(m, kind, vq, gv) for m, _, _ in mods], axis=0), vq, vt), gv)
                if best is None or v > best[0]:
                    best = (v, hp, mods)
            info[name] = dict(hyperparameter=best[1], validation=best[0], epochs=[e for _, _, e in best[2]])
            met[name] = nd(np.mean([predict(m, kind, tq, ge) for m, _, _ in best[2]], axis=0), tq, tt)
            print('FIT', seed, name, round(base.macro(met[name], ge), 4), info[name], flush=True)
    with np.load(O / f'gcre_partitions_20261115/s{seed}/conditioned/learned/test_arrays.npz') as z:
        assert np.array_equal(z['family'], fam[test]) and np.array_equal(z['group'], ge); met['gcre'] = z['reranker|ndcg@20'].copy()
    b = lambda d_: run.bootstrap(d_, ge, fam[test])
    c = {f'{k}_minus_gcre': b(v - met['gcre']) for k, v in met.items() if k != 'gcre'}
    c['recvae_cond_minus_blind'] = b(met['recvae_cond'] - met['recvae_blind']); c['diff_cond_minus_blind'] = b(met['diff_cond'] - met['diff_blind'])
    np.savez_compressed(OUT / f'seed{seed}_arrays.npz', group=ge, family=fam[test], **met)
    return dict(seed=seed, macro={k: base.macro(v, ge) for k, v in met.items()}, contrasts=c, info=info)


PAIRS = {'recvae_cond_minus_blind': ('recvae_cond', 'recvae_blind'), 'diff_cond_minus_blind': ('diff_cond', 'diff_blind')}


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
            x_, y_ = PAIRS.get(name, (name[:-len('_minus_gcre')], 'gcre')); rep = run.bootstrap(a[x_] - a[y_], a['group'], a['family'])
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
                                       below=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in rs))) for k in rs[0]['contrasts']},
                    hyperparameters={k: [r['info'][k]['hyperparameter'] for r in rs] for k in rs[0]['info']})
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
