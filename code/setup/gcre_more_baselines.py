"""Additional matched baselines and qualitative examples (docs/GCRE_MORE_BASELINES_2026-11-16/PROTOCOL.md)."""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import gcre_set_extensions as se
import gcre_partition_data as pdata
import gcre_linear_upgrades as lu
from masked_set_ranker import masked_loss

ROOT = se.ROOT; base = se.base; DEV = se.DEV; run = se.run; nd = lu.nd
PROTOCOL = 'docs/GCRE_MORE_BASELINES_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_more_baselines.py', 'setup/gcre_set_extensions.py', PROTOCOL]
OUT = ROOT / 'output/gcre_more_baselines_20261116'
O = ROOT / 'output'
write = se.save


class MultAE(nn.Module):
    def __init__(self, V, G, cond, vae):
        super().__init__(); self.cond, self.vae, self.G = cond, vae, G
        self.enc = nn.Linear(V + (G if cond else 0), 600); self.mu = nn.Linear(600, 200); self.lv = nn.Linear(600, 200) if vae else None
        self.dec1 = nn.Linear(200, 600); self.dec2 = nn.Linear(600, V); self.drop = nn.Dropout(.5)

    def forward(self, q, g):
        h = self.drop(F.normalize(q, dim=1))
        if self.cond:
            h = torch.cat([h, F.one_hot(g.long(), self.G).float()], 1)
        h = torch.tanh(self.enc(h)); mu = self.mu(h); kl = torch.zeros((), device=q.device)
        if self.vae:
            lv = self.lv(h); kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            z = mu + torch.randn_like(mu) * (0.5 * lv).exp() if self.training else mu
        else:
            z = mu
        return self.dec2(torch.tanh(self.dec1(z))), kl


def predict(m, q, g):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(q), 1024):
            out.append(m(torch.as_tensor(q[i:i + 1024], dtype=torch.float32, device=DEV), torch.as_tensor(g[i:i + 1024], device=DEV))[0].cpu().numpy())
    return np.concatenate(out)


def fit_ae(x, g, vq, vt, vg, G, cond, vae, beta_max, init, salt):
    torch.manual_seed(init); m = MultAE(x.shape[1], G, cond, vae).to(DEV); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    tx = torch.as_tensor(x, dtype=torch.float32, device=DEV); tg = torch.as_tensor(g, device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(salt * 10000 + init); best = -np.inf; stale = 0; state = None; ep = 0
    for ep in range(200):
        m.train(); beta = beta_max * min(1.0, ep / 50)
        for ids in torch.randperm(len(x), device=DEV, generator=gen).split(256):
            full = tx[ids]; rand = torch.rand(full.shape, device=DEV, generator=gen).masked_fill(full == 0, 2)
            q = full * (rand.argsort(1).argsort(1) < (full.sum(1) // 2)[:, None])
            logits, kl = m(q, tg[ids]); loss = masked_loss(logits, q, full - q) + beta * kl
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        v = base.macro(nd(predict(m, vq, vg), vq, vt), vg)
        if v > best:
            best = v; stale = 0; state = {k: t.detach().clone() for k, t in m.state_dict().items()}
        else:
            stale += 1
        if stale >= 20:
            break
    m.load_state_dict(state); return m, best, ep + 1


def itemknn(Xtr, k):
    G_ = Xtr.T @ Xtr; n = np.sqrt(np.diag(G_)) + 1e-12; S = G_ / n[:, None] / n[None, :]; np.fill_diagonal(S, 0)
    if k is not None:
        thr = -np.sort(-S, axis=0)[min(k, S.shape[0] - 1) - 1][None, :]; S = np.where(S >= thr, S, 0)
    return S


def run_partition(seed):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); G = 10; gv, ge = g[val], g[test]
    Xtr = x[train].astype(np.float64); mval = lambda sc: base.macro(nd(sc, vq, vt), gv)
    met = {}; info = {}
    # popularity
    cnt = Xtr.sum(0); met['pop_pooled'] = nd(np.broadcast_to(cnt, tq.shape).astype(float), tq, tt)
    gc = np.stack([Xtr[g[train] == k].sum(0) for k in range(G)]); met['pop_group'] = nd(gc[ge].astype(float), tq, tt)
    # ItemKNN pooled and group-blended
    ks = [20, 50, 100, 200, None]; kb = max(ks, key=lambda k: mval(vq @ itemknn(Xtr, k))); Sp = itemknn(Xtr, kb); info['knn_k'] = kb
    met['knn_pooled'] = nd(tq @ Sp, tq, tt)
    Sg = {k: itemknn(Xtr[g[train] == k], kb) for k in range(G)}
    def knn_g(q, gq, w):
        out = np.zeros_like(q, dtype=float)
        for k in range(G):
            i = np.flatnonzero(gq == k); out[i] = q[i] @ ((1 - w) * Sp + w * Sg[k])
        return out
    wb = max([0, .25, .5, .75, 1], key=lambda w: mval(knn_g(vq, gv, w))); info['knn_w'] = wb; met['knn_group'] = nd(knn_g(tq, ge, wb), tq, tt)
    # Mult-DAE / Mult-VAE
    xtr = x[tr].astype(np.float32); gtr = g[tr]
    for vae in (False, True):
        for cond in (False, True):
            name = ('vae' if vae else 'dae') + ('_cond' if cond else '_blind')
            betas = [.1, .2, .5] if vae else [0.0]; best = None
            for bm in betas:
                mods = [fit_ae(xtr, gtr, vq, vt, gv, G, cond, vae, bm, i, seed) for i in (901, 902)]
                v = mval(np.mean([predict(m, vq, gv) for m, _, _ in mods], axis=0))
                if best is None or v > best[0]:
                    best = (v, bm, mods)
            info[name] = dict(beta_max=best[1], epochs=[e for _, _, e in best[2]])
            met[name] = nd(np.mean([predict(m, tq, ge) for m, _, _ in best[2]], axis=0), tq, tt)
            print('AE', seed, name, round(base.macro(met[name], ge), 4), info[name], flush=True)
    # references
    with np.load(O / f'gcre_partitions_20261115/s{seed}/conditioned/learned/test_arrays.npz') as z:
        assert np.array_equal(z['family'], fam[test]) and np.array_equal(z['group'], ge)
        met['gcre'] = z['reranker|ndcg@20'].copy(); met['constant'] = z['constant|ndcg@20'].copy()
    with np.load(O / f'gcre_set_transformer_20261115/s{seed}/test_arrays.npz') as z:
        met['set_blind'] = z['set_blind|ndcg@20'].copy(); met['set_cond'] = z['set_conditioned|ndcg@20'].copy()
    with np.load(O / f'gcre_dlae_followup_20261116/A/A_seed{seed}.npz') as z:
        assert np.array_equal(z['family'], fam[test]); met['edlae_group'] = z['l3b'].copy()
    b = lambda d: run.bootstrap(d, ge, fam[test])
    contr = {f'{k}_minus_gcre': b(v - met['gcre']) for k, v in met.items() if k != 'gcre'}
    for fam_ in (('pop_group', 'pop_pooled'), ('knn_group', 'knn_pooled'), ('dae_cond', 'dae_blind'), ('vae_cond', 'vae_blind'), ('set_cond', 'set_blind')):
        contr[f'{fam_[0]}_minus_{fam_[1]}'] = b(met[fam_[0]] - met[fam_[1]])
    res = dict(seed=seed, macro={k: base.macro(v, ge) for k, v in met.items()}, contrasts=contr, info=info)
    np.savez_compressed(OUT / f'seed{seed}_arrays.npz', group=ge, family=fam[test], **met)
    return res


def qualitative():
    import gcre_beyond_accuracy as ba
    import gcre_dlae_followup as df
    seed = 12093021
    x, g, fam, parts, vocab, paudit = pdata.prepare(seed); train, val, test = parts
    vq, vt = base.queries(x[val], seed + 1000); tq, tt = base.queries(x[test], seed + 2000); gv, ge = g[val], g[test]
    sc = ba.rebuild(seed, x, g, fam, train, test, tq, tt)
    Xtr = torch.from_numpy(x[train].astype(np.float64))
    lam = max(lu.la.LAMS, key=lambda l_: base.macro(nd(vq @ base.ease_B(Xtr.clone(), l_).numpy(), vq, vt), gv))
    pooled = tq @ base.ease_B(Xtr.clone(), lam).numpy()
    def selfn(fn, k):
        if k is None:
            return lu.macro_val(fn(vq, gv), vq, vt, gv, 10)
        i = np.flatnonzero(gv == k); return float(nd(fn(vq[i], gv[i]), vq[i], vt[i]).mean())
    pool, chosen, best = df.dlae_fit(Xtr, g[train], 10, selfn); edl = lu.apply(chosen, tq, ge)
    gnd = nd(sc['complete_gcre'], tq, tt); name = lambda j: vocab[j].split('::', 1)[1].replace('_', ' ')
    def top(s, i):
        s = np.where(tq[i] > 0, -np.inf, s[i]); return [int(j) for j in np.argsort(-s, kind='stable')[:10]]
    ex = []
    for k in range(10):
        idx = np.flatnonzero(ge == k); med = np.median(gnd[idx]); i = int(idx[np.argmin(np.abs(gnd[idx] - med))])
        held = set(np.flatnonzero(tt[i]).tolist())
        row = dict(cuisine=base.GROUPS[k], observed=[name(j) for j in np.flatnonzero(tq[i])], held_out=[name(j) for j in sorted(held)],
                   gcre_ndcg20=float(gnd[i]))
        for lab, s in (('pooled_ease', pooled), ('gcre_blind', sc['blind_reranker']), ('complete_gcre', sc['complete_gcre']), ('group_edlae', edl)):
            t = top(s, i); row[lab] = [name(j) + (' ✓' if j in held else '') for j in t]; row[lab + '_hits@10'] = sum(j in held for j in t)
        ex.append(row)
    write(OUT / 'qualitative_examples.json', ex)
    lines = ['# Qualitative examples (partition 12093021; one test recipe per cuisine, the one closest to the cuisine median NDCG@20 of complete GCRE)', '',
             'A check mark (✓) marks a held-out ingredient. Top 10 suggestions shown.', '']
    for r in ex:
        lines += [f"## {r['cuisine']} (complete GCRE NDCG@20 = {r['gcre_ndcg20']:.3f})", f"- Observed: {', '.join(r['observed'])}", f"- Held out: {', '.join(r['held_out'])}"]
        for lab in ('pooled_ease', 'gcre_blind', 'complete_gcre', 'group_edlae'):
            lines.append(f"- {lab} ({r[lab + '_hits@10']} hits): {', '.join(r[lab])}")
        lines.append('')
    (OUT / 'QUALITATIVE_EXAMPLES.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True); torch.set_num_threads(8); torch.use_deterministic_algorithms(True, warn_only=True)
    rc = dict(status='running', source_hashes={p: base.sha(ROOT / p) for p in SOURCES}); write(OUT / 'receipt.json', rc); t0 = time.perf_counter()
    try:
        qualitative(); print('qualitative written', flush=True)
        rs = []
        for s in pdata.SEEDS:
            r = run_partition(s); rs.append(r); write(OUT / f'seed{s}.json', r)
            print('SEED', s, {k: round(v, 4) for k, v in r['macro'].items()}, flush=True)
        summ = dict(macro={k: float(np.mean([r['macro'][k] for r in rs])) for k in rs[0]['macro']},
                    contrasts={k: dict(mean=float(np.mean([r['contrasts'][k]['delta'] for r in rs])), above=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in rs)),
                                       below=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in rs))) for k in rs[0]['contrasts']})
        write(OUT / 'summary.json', summ)
        for rel, h in rc['source_hashes'].items():
            assert base.sha(ROOT / rel) == h
        rc['status'] = 'complete'
    except BaseException as exc:
        rc.update(status='failed', error=repr(exc)); raise
    finally:
        rc['seconds'] = time.perf_counter() - t0; write(OUT / 'receipt.json', rc)
    print(json.dumps(summ, indent=1)[:4000])


if __name__ == '__main__':
    main()
