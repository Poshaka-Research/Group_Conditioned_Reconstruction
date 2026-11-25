"""Cascaded cross-attention scorer trained for completion (docs/GCRE_RECIPEMIND_2026-11-17/PROTOCOL_COMPLETION_TRAINED.md)."""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
import gcre_recipemind_style as rm

se = rm.se; base = rm.base; run = rm.run; pdata = rm.pdata; ROOT = rm.ROOT; O = rm.O; DEV = rm.DEV; nd = rm.nd
PROTOCOL = 'docs/GCRE_RECIPEMIND_2026-11-17/PROTOCOL_COMPLETION_TRAINED.md'
SOURCES = ['setup/gcre_crossattn_completion.py', 'setup/gcre_recipemind_style.py', 'setup/gcre_set_extensions.py', PROTOCOL]
OUT = O / 'gcre_crossattn_completion_20261117'


def fit(x, g, vq, vt, vg, cond, init, salt):
    items, G = x.shape[1], 10; torch.manual_seed(init); model = rm.RecipeMindStyle(items, G, cond).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X = torch.as_tensor(x, dtype=torch.float32, device=DEV); tg = torch.as_tensor(g, device=DEV).long()
    gen = torch.Generator(device=DEV).manual_seed(salt * 10000 + init); rng = np.random.default_rng(salt * 10000 + init)
    vs = rng.choice(len(vq), size=min(1000, len(vq)), replace=False); vqs, vts, vgs = vq[vs], vt[vs], vg[vs]
    best = -np.inf; stale = 0; state = None; ep = 0
    for ep in range(60):
        model.train()
        for ids in torch.randperm(len(x), device=DEV, generator=gen).split(256):
            full = X[ids]; rand = torch.rand(full.shape, device=DEV, generator=gen).masked_fill(full == 0, 2)
            q = full * (rand.argsort(1).argsort(1) < (full.sum(1) // 2)[:, None]); tgt = full - q
            keep = q.sum(1) >= 1; q, tgt, gb = q[keep], tgt[keep], tg[ids][keep]; B = len(q)
            pos = torch.argsort(-(tgt * 2 + torch.rand(tgt.shape, device=DEV, generator=gen)), dim=1)[:, :16]      # hidden items first, then random fill
            neg = torch.randint(0, items, (B, 80), device=DEV, generator=gen); cand = torch.cat([pos, neg], 1); C = cand.shape[1]
            y = tgt.gather(1, cand); valid = q.gather(1, cand) == 0
            idx, pad = rm.set_tensor(q, gb, items, G, cond)
            logit = model(idx.repeat_interleave(C, 0), pad.repeat_interleave(C, 0), cand.reshape(-1)).view(B, C)
            loss = nn.functional.binary_cross_entropy_with_logits(logit[valid], y[valid])
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
        v = base.macro(nd(rm.score_all(model, vqs, vgs, items, G, cond), vqs, vts), vgs)
        if v > best:
            best = v; stale = 0; state = {k: t_.detach().clone() for k, t_ in model.state_dict().items()}
        else:
            stale += 1
        if stale >= 8:
            break
    model.load_state_dict(state); return model, best, ep + 1


def one(seed):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); gv, ge = g[val], g[test]; met = {}; info = {}
    for cond in (False, True):
        name = 'ca_cond' if cond else 'ca_blind'; t0 = time.perf_counter(); m, b, e = fit(x[tr], g[tr], vq, vt, gv, cond, 901, seed)
        met[name] = nd(rm.score_all(m, tq, ge, x.shape[1], 10, cond), tq, tt); info[name] = dict(validation=b, epochs=e, seconds=time.perf_counter() - t0)
        print('FIT', seed, name, round(base.macro(met[name], ge), 4), info[name], flush=True)
        del m; torch.cuda.empty_cache()                                    # free the fitted model before the next fit (the first run ran out of GPU memory here)
    with np.load(O / f'gcre_set_transformer_20261115/s{seed}/test_arrays.npz') as z:
        assert np.array_equal(z['family'], fam[test]) and np.array_equal(z['group'], ge); met['gcre'] = z['gcre|ndcg@20'].copy(); met['set_cond'] = z['set_conditioned|ndcg@20'].copy()
    b = lambda d_: run.bootstrap(d_, ge, fam[test])
    c = dict(ca_cond_minus_ca_blind=b(met['ca_cond'] - met['ca_blind']), ca_blind_minus_gcre=b(met['ca_blind'] - met['gcre']), ca_cond_minus_gcre=b(met['ca_cond'] - met['gcre']),
             ca_cond_minus_set_cond=b(met['ca_cond'] - met['set_cond']))
    np.savez_compressed(OUT / f'seed{seed}_arrays.npz', group=ge, family=fam[test], **met)
    return dict(seed=seed, macro={k: base.macro(v, ge) for k, v in met.items()}, contrasts=c, info=info)


def verify():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    n = 0; rc = json.loads((OUT / 'receipt.json').read_text()); assert rc['status'] == 'complete'
    for rel, h in rc['source_hashes'].items():
        assert base.sha(ROOT / rel) == h, rel; n += 1
    rs = []
    for s in pdata.SEEDS:
        r = json.loads((OUT / f'seed{s}.json').read_text()); rs.append(r)
        with np.load(OUT / f'seed{s}_arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        with np.load(O / f'gcre_partitions_20261115/s{s}/conditioned/learned/test_arrays.npz') as z:
            assert np.array_equal(z['reranker|ndcg@20'], a['gcre']); n += 1
        for name, ref in r['contrasts'].items():
            u, v = name.split('_minus_'); rep = run.bootstrap(a[u] - a[v], a['group'], a['family'])
            assert abs(rep['delta'] - ref['delta']) < 1e-9 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-9), (s, name); n += 1
        for k, v in r['macro'].items():
            assert abs(float(np.mean([a[k][a['group'] == j].mean() for j in np.unique(a['group'])])) - v) < 1e-12; n += 1
    summ = json.loads((OUT / 'summary.json').read_text())
    for k, v in summ['macro'].items():
        assert abs(np.mean([r['macro'][k] for r in rs]) - v) < 1e-12; n += 1
    dest.write_text(json.dumps(dict(status='passed', checks=n, scope='source hashes, parent-array identity, macro and interval replay from saved per-query arrays; models not refitted'), indent=2)); print('verification passed', n)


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
        rc['status'] = 'complete'; print(json.dumps(summ, indent=1))
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; se.save(OUT / 'receipt.json', rc)


if __name__ == '__main__':
    main()
