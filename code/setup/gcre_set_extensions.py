"""Set-model extensions E1-E5 (docs/GCRE_SET_EXTENSIONS_2026-11-16/PROTOCOL.md)."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import contextlib
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
import gcre_partition_data as pdata
import learned_fusion_experiment as run
import gcre_linear_axis as la
import gcre_sensitivity as sens
from masked_set_ranker import masked_loss
from set_transformer_baseline import SetCompletion
from set_profile_model import ProfileSetCompletion, profile
from gcre_ridge_standardised import ndcg20

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'docs/GCRE_SET_EXTENSIONS_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_set_extensions.py', 'code/set_profile_model.py', 'code/set_transformer_baseline.py', 'code/masked_set_ranker.py',
           'setup/gcre_partition_data.py', 'setup/gcre_linear_axis.py', PROTOCOL]
OUT = ROOT / 'output/gcre_set_extensions_20261116'
SET_OUT = ROOT / 'output/gcre_set_transformer_20261115'
AXIS_OUT = ROOT / 'output/gcre_axis_external_20261115'
base = run.screen.base; sha = base.sha; DEV = run.DEVICE
YUMMLY_SEEDS = [12093032, 12093033, 12093034, 12093035]


class Cond:
    """Group information for one model kind: ids for blind/id, profiles for profile."""

    def __init__(self, x_tr, g_tr, G):
        self.G = G
        C = np.zeros((G + 1, x_tr.shape[1])); n = np.zeros(G + 1)
        for k in range(G):
            C[k] = x_tr[g_tr == k].sum(0); n[k] = (g_tr == k).sum()
        C[G] = x_tr.sum(0); n[G] = len(x_tr)                       # index G = unknown group (pooled)
        self.C = torch.as_tensor(C, dtype=torch.float32, device=DEV); self.n = torch.as_tensor(n, dtype=torch.float32, device=DEV)

    def full(self, g):
        g = torch.as_tensor(g, device=DEV)
        return profile(self.C[g], self.n[g])

    def loo(self, g, rows):
        return profile(self.C[g] - rows, self.n[g] - 1)

    def from_counts(self, counts, n):
        c = torch.as_tensor(counts, dtype=torch.float32, device=DEV)[None]
        return profile(c, torch.as_tensor([n], dtype=torch.float32, device=DEV))


def make(kind, m, G):
    return ProfileSetCompletion(m) if kind == 'profile' else SetCompletion(m, G, kind == 'id')


def predict(model, kind, q, g, cond, prof=None):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(q), 512):
            tq = torch.as_tensor(q[i:i + 512], dtype=torch.float32, device=DEV)
            if kind == 'profile':
                p = prof[i:i + 512] if prof is not None else cond.full(g[i:i + 512])
                out.append(model(tq, p).cpu().numpy())
            else:
                out.append(model(tq, torch.as_tensor(np.minimum(g[i:i + 512], model_groups(model) - 1), device=DEV)).cpu().numpy())
    return np.concatenate(out)


def model_groups(model):
    return model.gemb.num_embeddings if getattr(model, 'conditioned', False) else 1


def fit(kind, x, g, cond, vq, vt, vg_eval, vg_cond, init, salt, path, G, mixed=False, vprof=None):
    torch.manual_seed(init); m = x.shape[1]; model = make(kind, m, G).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    tx = torch.as_tensor(x, dtype=torch.float32, device=DEV); tg = torch.as_tensor(g, device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(salt * 10000 + init)
    best = -np.inf; stale = 0; curve = []; started = time.perf_counter(); state = None
    for epoch in range(300):
        model.train(); order = torch.randperm(len(x), device=DEV, generator=gen)
        for ids in order.split(256):
            full = tx[ids]; rand = torch.rand(full.shape, device=DEV, generator=gen).masked_fill(full == 0, 2)
            rank = rand.argsort(1).argsort(1); nn_ = full.sum(1)
            if mixed:
                f = .2 + .6 * torch.rand(len(ids), device=DEV, generator=gen)
                k = torch.minimum(torch.clamp(torch.floor(f * nn_), min=1), nn_ - 1)
            else:
                k = nn_ // 2
            q = full * (rank < k[:, None])
            gb = tg[ids]
            logits = model(q, cond.loo(gb, full)) if kind == 'profile' else model(q, gb)
            loss = masked_loss(logits, q, full - q)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        score = base.macro(base.metrics(predict(model, kind, vq, vg_cond, cond, vprof), vq, vt)['ndcg@20'], vg_eval); curve.append(score)
        if score > best:
            best = score; stale = 0; state = {k_: v.detach().cpu().clone() for k_, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch >= 49 and stale >= 25:
            break
    model.load_state_dict(state); torch.save(state, path.with_suffix('.pt'))
    info = dict(kind=kind, mixed=mixed, init=init, epochs=len(curve), best_epoch=int(np.argmax(curve) + 1), validation_curve=curve,
                seconds=time.perf_counter() - started, checkpoint_sha256=sha(path.with_suffix('.pt')))
    path.with_suffix('.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('FIT', path.parent.name, path.name, info['epochs'], 'epochs best', round(best, 5), round(info['seconds'], 1), 's', flush=True)
    return model


def save(p, o):
    p.write_text(json.dumps(o, indent=2, allow_nan=False, ensure_ascii=False), encoding='utf-8')


def partition(seed):
    x, g, fam, parts, vocab, audit = pdata.prepare(seed); train, val, test = parts
    vq, vt = base.queries(x[val], seed + 1000); tq, tt = base.queries(x[test], seed + 2000)
    tr = train[x[train].sum(1) >= 2]
    return x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit


def e1(seed, out):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = partition(seed)
    cond = Cond(x[tr], g[tr], 10)
    models = [fit('profile', x[tr], g[tr], cond, vq, vt, g[val], g[val], i, seed, out / f'profile_{i}', 10) for i in (901, 902)]
    s = np.mean([predict(mm, 'profile', tq, g[test], cond) for mm in models], axis=0)
    prof = base.metrics(s, tq, tt)['ndcg@20']
    with np.load(SET_OUT / f's{seed}/test_arrays.npz') as z:
        assert np.array_equal(z['family'], fam[test]) and np.array_equal(z['group'], g[test])
        ref = {k: z[k].copy() for k in ('set_blind|ndcg@20', 'set_conditioned|ndcg@20', 'gcre|ndcg@20')}
    b = lambda d: run.bootstrap(d, g[test], fam[test])
    c = {'E1a_profile_minus_id': b(prof - ref['set_conditioned|ndcg@20']), 'E1b_profile_minus_blind': b(prof - ref['set_blind|ndcg@20']),
         'E1c_gcre_minus_profile': b(ref['gcre|ndcg@20'] - prof)}
    np.savez_compressed(out / 'arrays.npz', profile=prof, group=g[test], family=fam[test], **{k.replace('|', '__'): v for k, v in ref.items()})
    np.savez_compressed(out / 'scores.npz', profile=s.astype(np.float32), query=tq, target=tt)
    res = dict(seed=seed, macro=dict(profile=base.macro(prof, g[test]), **{k: base.macro(v, g[test]) for k, v in ref.items()}), contrasts=c)
    save(out / 'results.json', res); return res


def e2(seed, out):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = partition(seed)
    with np.load(SET_OUT / f's{seed}/test_arrays.npz') as z:
        ref_id = z['set_conditioned|ndcg@20'].copy(); ref_blind = z['set_blind|ndcg@20'].copy()
    res = {}
    for k in range(10):
        name = base.GROUPS[k]; gm = g.copy(); gm[g == k] = 10
        cond = Cond(x[tr], gm[tr], 10)                         # k's rows are counted only in the pooled unknown row
        model = fit('profile', x[tr], gm[tr], cond, vq, vt, g[val], gm[val], 901, seed + k, out / f'heldout_{k}', 10)
        ik = np.flatnonzero(g[test] == k); qk, tk = tq[ik], tt[ik]; fk = fam[test][ik]
        variants = {'unknown': cond.full(np.full(len(ik), 10))}
        trk = tr[g[tr] == k]
        for s_ in (10, 50, 200):
            rng = np.random.default_rng(12093029 + s_); pick = rng.choice(trk, size=min(s_, len(trk)), replace=False)
            variants[f'support_{s_}'] = cond.from_counts(x[pick].sum(0), len(pick)).expand(len(ik), -1)
        variants['full'] = cond.from_counts(x[trk].sum(0), len(trk)).expand(len(ik), -1)
        nd = {}; sc = {}
        for v, p in variants.items():
            sc[v] = predict(model, 'profile', qk, None, cond, p); nd[v] = base.metrics(sc[v], qk, tk)['ndcg@20']
        z0 = np.zeros(len(ik), int)
        res[name] = dict(n_test=int(len(ik)), n_train=int(len(trk)), ndcg={v: float(a.mean()) for v, a in nd.items()},
                         id_conditioned_reference=float(ref_id[ik].mean()), blind_reference=float(ref_blind[ik].mean()),
                         contrasts={f'{v}_minus_unknown': la.boot(nd[v] - nd['unknown'], z0, fk, 1) for v in nd if v != 'unknown'})
        np.savez_compressed(out / f'heldout_{k}_arrays.npz', family=fk, **nd)
        np.savez_compressed(out / f'heldout_{k}_scores.npz', query=qk, target=tk, **{v: a.astype(np.float32) for v, a in sc.items()})
        print('E2', name, {v: round(float(a.mean()), 4) for v, a in nd.items()}, 'id', round(float(ref_id[ik].mean()), 4), flush=True)
    save(out / 'results.json', res); return res


def e3(seed, out):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = partition(seed)
    cond = Cond(x[tr], g[tr], 10)
    mixed = [fit('id', x[tr], g[tr], cond, vq, vt, g[val], g[val], i, seed, out / f'mixed_id_{i}', 10, mixed=True) for i in (901, 902)]
    def load(name, cond_):
        mods = []
        for i in (901, 902):
            mm = SetCompletion(x.shape[1], 10, cond_).to(DEV); mm.load_state_dict(torch.load(SET_OUT / f's{seed}/{name}_{i}.pt', map_location=DEV)); mods.append(mm)
        return mods
    half_id = load('conditioned', True); half_blind = load('blind', False)
    res = {}; arrays = {}
    for frac in (0.25, 0.5, 0.75):
        if frac == 0.5:
            q, t = tq, tt; keep = np.ones(len(test), bool)
        else:
            q, t, keep = sens.masks(x[test], frac, seed + 2000); q, t = q[keep], t[keep]
        gg = g[test][keep]; ff = fam[test][keep]
        sc = lambda mods: np.mean([predict(mm, 'id', q, gg, cond) for mm in mods], axis=0)
        nd = {k: base.metrics(sc(mods), q, t)['ndcg@20'] for k, mods in (('mixed_id', mixed), ('half_id', half_id), ('half_blind', half_blind))}
        b = lambda d: run.bootstrap(d, gg, ff)
        res[str(frac)] = dict(n=int(keep.sum()), macro={k: base.macro(v, gg) for k, v in nd.items()},
                              contrasts={'E3_mixed_minus_half_id': b(nd['mixed_id'] - nd['half_id']),
                                         'mixed_id_minus_half_blind': b(nd['mixed_id'] - nd['half_blind']),
                                         'half_id_minus_half_blind': b(nd['half_id'] - nd['half_blind'])})
        for k, v in nd.items():
            arrays[f'{frac}__{k}'] = v
        arrays[f'{frac}__group'] = gg; arrays[f'{frac}__family'] = ff
        print('E3', seed, frac, {k: round(v, 4) for k, v in res[str(frac)]['macro'].items()}, flush=True)
    np.savez_compressed(out / 'arrays.npz', **arrays)
    half_check = res['0.5']['macro']['half_id']
    with np.load(SET_OUT / f's{seed}/test_arrays.npz') as z:
        res['saved_half_id_macro'] = base.macro(z['set_conditioned|ndcg@20'], z['group'])
    res['half_id_rescored_macro'] = half_check
    save(out / 'results.json', res); return res


_AXIS = {}


def e4(axis, seed, out):
    if axis not in _AXIS:
        _AXIS[axis] = la.load_yummly() if axis == 'yummly' else la.load_indic(axis)
    items, fam, groups, names, inputs = _AXIS[axis]
    x, parts, vocab, ok, counts = la.matrix(items, fam, groups, names, seed); x = x.astype(np.float32)
    tr, va, te = parts; G = len(names)
    vq, vt = base.queries(x[va], seed + 1000); tq, tt = base.queries(x[te], seed + 2000)
    cond = Cond(x[tr], groups[tr], G); nd = {}
    for kind in ('blind', 'id', 'profile'):
        mods = [fit(kind, x[tr], groups[tr], cond, vq, vt, groups[va], groups[va], i, seed, out / f'{kind}_{i}', G) for i in (901, 902)]
        s = np.mean([predict(mm, kind, tq, groups[te], cond) for mm in mods], axis=0)
        nd[kind] = base.metrics(s, tq, tt)['ndcg@20']
        np.save(out / f'scores_{kind}.npy', s.astype(np.float32))
    np.savez_compressed(out / 'queries.npz', query=tq, target=tt)
    with np.load(AXIS_OUT / f'{axis}/seed{seed}_arrays.npz') as z:
        assert np.array_equal(z['group'], groups[te]) and np.array_equal(z['family'], fam[te])
        lin = z['conditioned_shrunk|ndcg@20'].copy(); linb = z['blind_pooled|ndcg@20'].copy()
    ge = groups[te]; fe = fam[te]
    c = {'E4a_id_minus_blind': la.boot(nd['id'] - nd['blind'], ge, fe, G), 'E4b_profile_minus_blind': la.boot(nd['profile'] - nd['blind'], ge, fe, G),
         'E4c_id_minus_linear_conditioned': la.boot(nd['id'] - lin, ge, fe, G), 'profile_minus_id': la.boot(nd['profile'] - nd['id'], ge, fe, G)}
    np.savez_compressed(out / 'arrays.npz', group=ge, family=fe, linear_conditioned=lin, linear_blind=linb, **nd)
    res = dict(axis=axis, seed=seed, groups=G, vocabulary=len(vocab), macro={k: la.macro_g(v, ge, G) for k, v in nd.items()} | dict(linear_conditioned=la.macro_g(lin, ge, G), linear_blind=la.macro_g(linb, ge, G)),
               contrasts=c, by_group_id_minus_blind={names[k]: float((nd['id'] - nd['blind'])[ge == k].mean()) for k in range(G)})
    save(out / 'results.json', res)
    print('E4', axis, seed, {k: round(v, 4) for k, v in res['macro'].items()}, {k: round(v['delta'], 4) for k, v in c.items()}, flush=True)
    return res


def e5(seed, out):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = partition(seed)
    cond = Cond(x[tr], g[tr], 10); torch.use_deterministic_algorithms(True)
    sc = []; params = []; secs = []
    with sdpa_kernel(SDPBackend.MATH):
        for rep in (1, 2):
            t0 = time.perf_counter()
            mm = fit('id', x[tr], g[tr], cond, vq, vt, g[val], g[val], 901, seed, out / f'math_rep{rep}', 10)
            secs.append(time.perf_counter() - t0); sc.append(predict(mm, 'id', tq, g[test], cond))
            params.append(torch.cat([p.detach().flatten().cpu() for p in mm.parameters()]))
    saved = SetCompletion(x.shape[1], 10, True).to(DEV); saved.load_state_dict(torch.load(SET_OUT / f's{seed}/conditioned_901.pt', map_location=DEV))
    s_saved = predict(saved, 'id', tq, g[test], cond)
    res = dict(seed=seed, bit_identical_parameters=bool(torch.equal(params[0], params[1])), bit_identical_scores=bool(np.array_equal(sc[0], sc[1])),
               max_abs_score_diff_reps=float(np.abs(sc[0] - sc[1]).max()), seconds=secs,
               macro_reps=[base.macro(base.metrics(s, tq, tt)['ndcg@20'], g[test]) for s in sc],
               macro_saved_nondeterministic=base.macro(base.metrics(s_saved, tq, tt)['ndcg@20'], g[test]),
               max_abs_score_diff_vs_saved=float(np.abs(sc[0] - s_saved).max()))
    save(out / 'results.json', res); print('E5', res, flush=True); return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('study', choices=['e1', 'e2', 'e3', 'e4', 'e5']); ap.add_argument('--axis', choices=['region14', 'yummly'])
    a = ap.parse_args()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    jobs = {'e1': [(s, None) for s in pdata.SEEDS], 'e2': [(12093021, None)], 'e3': [(s, None) for s in pdata.SEEDS], 'e5': [(12093021, None)],
            'e4': [(s, a.axis) for s in (YUMMLY_SEEDS if a.axis == 'yummly' else pdata.SEEDS)]}[a.study]
    torch.set_num_threads(4)
    if a.study != 'e5':
        torch.use_deterministic_algorithms(True, warn_only=True)
    for seed, axis in jobs:
        out = OUT / (f'{a.study}_{axis}' if axis else a.study) / f's{seed}'
        if out.exists():
            raise SystemExit(f'Refusing overwrite {out}')
        out.mkdir(parents=True)
        receipt = dict(status='running', study=a.study, axis=axis, seed=seed, source_hashes={p: sha(ROOT / p) for p in SOURCES},
                       environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                                        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
        save(out / 'receipt.json', receipt); t0 = time.perf_counter()
        try:
            fn = {'e1': e1, 'e2': e2, 'e3': e3, 'e5': e5}.get(a.study)
            res = e4(axis, seed, out) if a.study == 'e4' else fn(seed, out)
            for rel, h in receipt['source_hashes'].items():
                assert sha(ROOT / rel) == h
            receipt['status'] = 'complete'
        except BaseException as exc:
            receipt.update(status='failed', error=repr(exc)); raise
        finally:
            receipt['seconds'] = time.perf_counter() - t0; save(out / 'receipt.json', receipt)
        if a.study in ('e1',):
            print('RESULT', seed, {k: round(v, 4) for k, v in res['macro'].items()}, {k: (round(v['delta'], 4), [round(z, 4) for z in v['ci99']]) for k, v in res['contrasts'].items()}, flush=True)


if __name__ == '__main__':
    main()
