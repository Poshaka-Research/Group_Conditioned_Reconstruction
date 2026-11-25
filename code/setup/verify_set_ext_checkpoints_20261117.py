"""Checkpoint re-scoring verifier for set extensions E3 and E2b (plan task B5, the part the replay verifier could not do).

setup/verify_set_extensions_20261116.py took the E3 and E2b per-query arrays as given, because their model scores were not saved.
The checkpoints were saved, so this script loads them, scores the test queries again on the CPU, and compares the per-query
NDCG@20 with the saved arrays. The original scores came from the GPU, so small numerical differences are expected.

Tolerances, fixed before the first run:
  group/family arrays and query counts   exact
  checkpoint sha256 (where recorded)     exact
  macro (or mean) NDCG@20                |rescored - saved| < 5e-4
  per-query NDCG@20                      mean absolute difference < 1e-3
No model is refitted. Writes output/gcre_set_extensions_20261116/verification_checkpoints.json and refuses to overwrite it."""
from __future__ import annotations
import json
import numpy as np
import torch
import gcre_set_extensions as se
import gcre_partition_data as pdata
import gcre_sensitivity as sens
from set_transformer_baseline import SetCompletion
from set_profile_model import ProfileSetCompletion

se.DEV = 'cpu'                                                    # CPU only; se.predict and se.Cond read this global at call time
base = se.base; O = se.OUT; DEST = O / 'verification_checkpoints.json'
MACRO_TOL, QUERY_TOL = 5e-4, 1e-3


def main():
    if DEST.exists():
        raise SystemExit('Refusing overwrite')
    torch.set_num_threads(8); fails = []; n = 0; worst = dict(macro=0.0, query_mean_abs=0.0, query_max_abs=0.0)

    def c(name, ok):
        nonlocal n
        n += 1
        if not ok:
            fails.append(name); print('FAIL', name, flush=True)

    def close(name, new, old, new_macro, old_macro):
        d = np.abs(new - old); worst['macro'] = max(worst['macro'], abs(new_macro - old_macro))
        worst['query_mean_abs'] = max(worst['query_mean_abs'], float(d.mean())); worst['query_max_abs'] = max(worst['query_max_abs'], float(d.max()))
        c(f'{name} macro', abs(new_macro - old_macro) < MACRO_TOL); c(f'{name} per-query', float(d.mean()) < QUERY_TOL)

    def load(model, path):
        model.load_state_dict(torch.load(path, map_location='cpu')); return model.to('cpu')

    # E3: mixed-fraction conditioned model, two initialisations, three test mask fractions, five partitions
    for seed in pdata.SEEDS:
        x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); d = O / f'e3/s{seed}'; cond = se.Cond(x[tr], g[tr], 10)
        mods = []
        for i in (901, 902):
            info = json.loads((d / f'mixed_id_{i}.json').read_text()); c(f'E3 {seed} checkpoint {i} sha', base.sha(d / f'mixed_id_{i}.pt') == info['checkpoint_sha256'])
            mods.append(load(SetCompletion(x.shape[1], 10, True), d / f'mixed_id_{i}.pt'))
        with np.load(d / 'arrays.npz') as z:
            a = {k: z[k] for k in z.files}
        for frac in (0.25, 0.5, 0.75):
            if frac == 0.5:
                q, t = tq, tt; keep = np.ones(len(test), bool)
            else:
                q, t, keep = sens.masks(x[test], frac, seed + 2000); q, t = q[keep], t[keep]
            gg = g[test][keep]; ff = fam[test][keep]
            c(f'E3 {seed} {frac} group', np.array_equal(a[f'{frac}__group'], gg)); c(f'E3 {seed} {frac} family', np.array_equal(a[f'{frac}__family'], ff))
            nd = base.metrics(np.mean([se.predict(m, 'id', q, gg, cond) for m in mods], axis=0), q, t)['ndcg@20']; old = a[f'{frac}__mixed_id']
            close(f'E3 {seed} {frac} mixed_id', nd, old, base.macro(nd, gg), base.macro(old, gg))
        print('E3', seed, 'done', dict(worst), flush=True)

    # E2b in distribution: profile model with sampled supports, two initialisations, five partitions
    for seed in pdata.SEEDS:
        x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); d = O / f'e2b/indist/s{seed}'; cond = se.Cond(x[tr], g[tr], 10)
        mods = [load(ProfileSetCompletion(x.shape[1]), d / f'profile_sampled_{i}.pt') for i in (901, 902)]
        nd = base.metrics(np.mean([se.predict(m, 'profile', tq, g[test], cond) for m in mods], axis=0), tq, tt)['ndcg@20']
        with np.load(d / 'arrays.npz') as z:
            old = z['sampled'].copy()
        c(f'E2b indist {seed} count', len(old) == len(nd)); close(f'E2b indist {seed}', nd, old, base.macro(nd, g[test]), base.macro(old, g[test]))
        print('E2b indist', seed, 'done', dict(worst), flush=True)

    # E2b held-out group: ten models (one per held-out cuisine), five profile variants each, partition 12093021
    seed = 12093021; x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); d = O / 'e2b/heldout'
    for k in range(10):
        gm = g.copy(); gm[g == k] = 10; cond = se.Cond(x[tr], gm[tr], 10); model = load(ProfileSetCompletion(x.shape[1]), d / f'heldout_{k}.pt')
        ik = np.flatnonzero(g[test] == k); qk, tk = tq[ik], tt[ik]; trk = tr[g[tr] == k]
        variants = {'unknown': cond.full(np.full(len(ik), 10))}
        for s_ in (10, 50, 200):
            pick = np.random.default_rng(12093029 + s_).choice(trk, size=min(s_, len(trk)), replace=False)
            variants[f'support_{s_}'] = cond.from_counts(x[pick].sum(0), len(pick)).expand(len(ik), -1)
        variants['full'] = cond.from_counts(x[trk].sum(0), len(trk)).expand(len(ik), -1)
        with np.load(d / f'heldout_{k}_arrays.npz') as z:
            a = {v: z[v] for v in z.files}
        c(f'E2b heldout {k} family', np.array_equal(a['family'], fam[test][ik]))
        for v, p in variants.items():
            nd = base.metrics(se.predict(model, 'profile', qk, None, cond, p), qk, tk)['ndcg@20']; close(f'E2b heldout {k} {v}', nd, a[v], float(nd.mean()), float(a[v].mean()))
    print('E2b heldout done', dict(worst), flush=True)

    out = dict(status='passed' if not fails else 'failed', checks=n, failures=fails, tolerances=dict(macro=MACRO_TOL, per_query_mean_abs=QUERY_TOL), worst_observed=worst,
               scope='E3 mixed-fraction models (10 checkpoints) and E2b profile models (10 in-distribution + 10 held-out checkpoints) re-scored on the CPU and '
                     'compared with the saved per-query NDCG@20 arrays; no model refitted; the E3 half-mask reference models belong to the set-model study')
    DEST.write_text(json.dumps(out, indent=2)); print('verification', out['status'], n, worst)
    if fails:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
