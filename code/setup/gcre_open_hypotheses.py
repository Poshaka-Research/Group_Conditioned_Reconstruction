"""Two open hypotheses on the set model (docs/GCRE_OPEN_HYPOTHESES_2026-11-17/PROTOCOL.md): H1 many-group transfer, H2 publisher adversary."""
from __future__ import annotations
import argparse
import json
import time
from collections import Counter
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
import gcre_set_extensions as se
import gcre_partition_data as pdata
import gcre_linear_axis as la
from masked_set_ranker import masked_loss
from set_transformer_baseline import SetCompletion

ROOT = se.ROOT; base = se.base; DEV = se.DEV; run = se.run; O = ROOT / 'output'
PROTOCOL = 'docs/GCRE_OPEN_HYPOTHESES_2026-11-17/PROTOCOL.md'
SOURCES = ['setup/gcre_open_hypotheses.py', 'setup/gcre_set_extensions.py', 'code/set_transformer_baseline.py', 'code/set_profile_model.py', PROTOCOL]
OUT = O / 'gcre_open_hypotheses_20261117'
nd = lambda s, q, t: base.metrics(s, q, t)['ndcg@20']


def publishers(audit):
    tab = pq.read_table(pdata.SNAPSHOT / 'data/corpus/recipes_structured.parquet', columns=['recipe_id', 'SourceSite']).to_pydict()
    m = {str(r): s for r, s in zip(tab['recipe_id'], tab['SourceSite'])}
    return np.array([m[str(r)] for r in audit['recipe_ids']], dtype=object)


def h1(out):
    seed = 12093021
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); pub = publishers(audit)
    cc = Counter(zip(g[tr], pub[tr])); labels = [f'{c}|{p}' if cc[(c, p)] >= 50 else f'{c}|other' for c, p in zip(g, pub)]
    names = sorted(set(labels)); cell = np.array([names.index(l) for l in labels]); C = len(names); cell_cuisine = np.array([int(n.split('|')[0]) for n in names])
    e2 = json.loads((O / 'gcre_set_extensions_20261116/e2/s12093021/results.json').read_text()); e2b = json.loads((O / 'gcre_set_extensions_20261116/e2b/heldout/results.json').read_text())
    res = dict(cells=C, cells_per_cuisine={base.GROUPS[k]: int((cell_cuisine == k).sum()) for k in range(10)}, cuisines={})
    for k in range(10):
        name = base.GROUPS[k]; gm = cell.copy(); gm[g == k] = C                      # every row of the held-out cuisine -> unknown
        cond = se.Cond(x[tr], gm[tr], C)
        model = se.fit('profile', x[tr], gm[tr], cond, vq, vt, g[val], gm[val], 901, seed + k, out / f'heldout_{k}', C)
        ik = np.flatnonzero(g[test] == k); qk, tk = tq[ik], tt[ik]; fk = fam[test][ik]; trk = tr[g[tr] == k]
        variants = {'unknown': cond.full(np.full(len(ik), C))}
        for s_ in (10, 50, 200):
            pick = np.random.default_rng(12093029 + s_).choice(trk, size=min(s_, len(trk)), replace=False)
            variants[f'support_{s_}'] = cond.from_counts(x[pick].sum(0), len(pick)).expand(len(ik), -1)
        variants['full'] = cond.from_counts(x[trk].sum(0), len(trk)).expand(len(ik), -1)
        ndv = {v: nd(se.predict(model, 'profile', qk, None, cond, p), qk, tk) for v, p in variants.items()}; z0 = np.zeros(len(ik), int)
        res['cuisines'][name] = dict(ndcg={v: float(a.mean()) for v, a in ndv.items()}, training_groups=int(len(np.unique(gm[tr])) - 1),
                                     contrasts={f'{v}_minus_unknown': la.boot(ndv[v] - ndv['unknown'], z0, fk, 1) for v in ndv if v != 'unknown'},
                                     e2={v: e2[name]['contrasts'][f'{v}_minus_unknown']['delta'] for v in ('support_10', 'support_50', 'support_200', 'full')},
                                     e2b={v: e2b[name]['contrasts'][f'{v}_minus_unknown']['delta'] for v in ('support_10', 'support_50', 'support_200', 'full')})
        np.savez_compressed(out / f'heldout_{k}_arrays.npz', family=fk, **ndv)
        print('H1', name, res['cuisines'][name]['training_groups'], {v: round(float(a.mean()), 4) for v, a in ndv.items()}, flush=True)
    summ = {v: dict(mean=float(np.mean([c['contrasts'][f'{v}_minus_unknown']['delta'] for c in res['cuisines'].values()])),
                    above=int(sum(c['contrasts'][f'{v}_minus_unknown']['ci99'][0] > 0 for c in res['cuisines'].values())),
                    below=int(sum(c['contrasts'][f'{v}_minus_unknown']['ci99'][1] < 0 for c in res['cuisines'].values())),
                    e2_mean=float(np.mean([c['e2'][v] for c in res['cuisines'].values()])), e2b_mean=float(np.mean([c['e2b'][v] for c in res['cuisines'].values()])))
            for v in ('support_10', 'support_50', 'support_200', 'full')}
    res['summary'] = summ; se.save(out / 'results.json', res); print(json.dumps(summ, indent=1)); return res


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha; return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


class AdvSet(SetCompletion):
    def __init__(self, items, groups, n_pub, dim=64):
        super().__init__(items, groups, True, dim); self.pub = nn.Linear(dim, n_pub)

    def rep(self, query, group):
        b, m = query.shape; counts = query.sum(1).long(); L = int(max(1, counts.max()))
        order = torch.argsort(-query, dim=1, stable=True)[:, :L]; pad = torch.arange(L, device=query.device)[None, :] >= counts[:, None]
        h = self.emb(torch.where(pad, torch.full_like(order, self.items), order)); pe = pad.clone(); pe[counts == 0, 0] = False
        for blk in self.blocks:
            h = blk(h, pe)
        pooled, _ = self.pool(self.seed.expand(b, -1, -1), h, h, key_padding_mask=pe, need_weights=False)
        return pooled[:, 0] + self.gemb(group)

    def forward(self, query, group, alpha=None):
        z = self.rep(query, group); logits = self.out(z) + self.gbias(group)
        return logits if alpha is None else (logits, self.pub(GradReverse.apply(z, alpha)))


def pred(m, q, g, rep=False):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(q), 512):
            a = torch.as_tensor(q[i:i + 512], dtype=torch.float32, device=DEV); b = torch.as_tensor(g[i:i + 512], device=DEV).long()
            out.append((m.rep(a, b) if rep else m(a, b)).cpu().numpy())
    return np.concatenate(out)


def fit_adv(x, g, p, vq, vt, vg, n_pub, alpha, init, salt):
    torch.manual_seed(init); m = AdvSet(x.shape[1], 10, n_pub).to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.0001)
    tx = torch.as_tensor(x, dtype=torch.float32, device=DEV); tg = torch.as_tensor(g, device=DEV).long(); tp = torch.as_tensor(p, device=DEV).long()
    gen = torch.Generator(device=DEV).manual_seed(salt * 10000 + init); best = -np.inf; stale = 0; state = None
    for epoch in range(300):
        m.train()
        for ids in torch.randperm(len(x), device=DEV, generator=gen).split(256):
            full = tx[ids]; rand = torch.rand(full.shape, device=DEV, generator=gen).masked_fill(full == 0, 2)
            q = full * (rand.argsort(1).argsort(1) < (full.sum(1) // 2)[:, None]); logits, pl = m(q, tg[ids], alpha)
            loss = masked_loss(logits, q, full - q) + nn.functional.cross_entropy(pl, tp[ids])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        v = base.macro(nd(pred(m, vq, vg), vq, vt), vg)
        if v > best:
            best = v; stale = 0; state = {k: t_.detach().clone() for k, t_ in m.state_dict().items()}
        else:
            stale += 1
        if epoch >= 49 and stale >= 25:
            break
    m.load_state_dict(state); return m, best


def h2(out):
    from sklearn.linear_model import LogisticRegression
    rs = []
    for seed in pdata.SEEDS:
        x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); pub = publishers(audit); gv, ge = g[val], g[test]; fe = fam[test]
        pc = Counter(pub[tr]); classes = sorted(p for p, n in pc.items() if n >= 100); cidx = {p: i for i, p in enumerate(classes)}; other = len(classes)
        pid = np.array([cidx.get(p, other) for p in pub]); rare = pid[test] == other
        rq, _ = base.queries(x[tr], seed + 3000)                                           # fixed half-masks of training rows for the probe
        std = []
        for i in (901, 902):
            mm = AdvSet(x.shape[1], 10, other + 1).to(DEV); sd = torch.load(O / f'gcre_set_transformer_20261115/s{seed}/conditioned_{i}.pt', map_location=DEV)
            missing = mm.load_state_dict(sd, strict=False); assert set(missing.missing_keys) == {'pub.weight', 'pub.bias'}; std.append(mm)
        with np.load(O / f'gcre_set_transformer_20261115/s{seed}/test_arrays.npz') as z:
            blind = z['set_blind|ndcg@20'].copy(); saved_id = z['set_conditioned|ndcg@20'].copy()
        def evaluate(mods):
            n = nd(np.mean([pred(mm, tq, ge) for mm in mods], axis=0), tq, tt)
            ztr = np.mean([pred(mm, rq, g[tr], rep=True) for mm in mods], axis=0); zte = np.mean([pred(mm, tq, ge, rep=True) for mm in mods], axis=0)
            acc = float(LogisticRegression(max_iter=300, C=1.0).fit(ztr, pid[tr]).score(zte, pid[test])); return n, acc
        n_std, acc_std = evaluate(std); assert np.allclose(n_std, saved_id, atol=1e-5), 'standard model does not reproduce its saved array'
        major = float(np.bincount(pid[test]).max() / len(test)); b = lambda d_, m_=None: run.bootstrap(d_ if m_ is None else d_[m_], ge if m_ is None else ge[m_], fe if m_ is None else fe[m_])
        r = dict(seed=seed, publisher_classes=other + 1, majority_rate=major, rare_slice_test=int(rare.sum()), standard=dict(macro=base.macro(n_std, ge), probe_accuracy=acc_std,
                 rare_gain_over_blind=float(base.macro((n_std - blind)[rare], ge[rare]))), adversarial={})
        arrays = dict(group=ge, family=fe, rare=rare, standard=n_std, blind=blind)
        for alpha in (0.1, 1.0):
            mods = [fit_adv(x[tr], g[tr], pid[tr], vq, vt, gv, other + 1, alpha, i, seed)[0] for i in (901, 902)]; n_adv, acc_adv = evaluate(mods)
            r['adversarial'][str(alpha)] = dict(macro=base.macro(n_adv, ge), probe_accuracy=acc_adv, rare_gain_over_blind=float(base.macro((n_adv - blind)[rare], ge[rare])),
                                                adv_minus_standard=b(n_adv - n_std), adv_minus_standard_rare=b(n_adv - n_std, rare))
            arrays[f'adv_{alpha}'] = n_adv
            print('H2', seed, alpha, round(r['adversarial'][str(alpha)]['macro'], 4), 'std', round(r['standard']['macro'], 4), 'probe', round(acc_adv, 3), 'vs', round(acc_std, 3), 'major', round(major, 3), flush=True)
        np.savez_compressed(out / f'seed{seed}_arrays.npz', **arrays); se.save(out / f'seed{seed}.json', r); rs.append(r)
    summ = dict(standard={k: float(np.mean([r['standard'][k] for r in rs])) for k in ('macro', 'probe_accuracy', 'rare_gain_over_blind')}, majority_rate=float(np.mean([r['majority_rate'] for r in rs])))
    for a in ('0.1', '1.0'):
        summ[f'alpha_{a}'] = dict(macro=float(np.mean([r['adversarial'][a]['macro'] for r in rs])), probe_accuracy=float(np.mean([r['adversarial'][a]['probe_accuracy'] for r in rs])),
                                  rare_gain_over_blind=float(np.mean([r['adversarial'][a]['rare_gain_over_blind'] for r in rs])),
                                  adv_minus_standard=dict(mean=float(np.mean([r['adversarial'][a]['adv_minus_standard']['delta'] for r in rs])),
                                                          above=int(sum(r['adversarial'][a]['adv_minus_standard']['ci99'][0] > 0 for r in rs)),
                                                          below=int(sum(r['adversarial'][a]['adv_minus_standard']['ci99'][1] < 0 for r in rs))))
    se.save(out / 'summary.json', summ); print(json.dumps(summ, indent=1)); return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('part', choices=['h1', 'h2']); a = ap.parse_args()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    out = OUT / a.part
    if out.exists():
        raise SystemExit('Refusing overwrite')
    out.mkdir(parents=True); torch.set_num_threads(4); torch.use_deterministic_algorithms(True, warn_only=True)
    rc = dict(status='running', part=a.part, source_hashes={p: base.sha(ROOT / p) for p in SOURCES}); se.save(out / 'receipt.json', rc); t0 = time.perf_counter()
    try:
        (h1 if a.part == 'h1' else h2)(out)
        for rel, h in rc['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        rc['status'] = 'complete'
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; se.save(out / 'receipt.json', rc)


if __name__ == '__main__':
    main()
