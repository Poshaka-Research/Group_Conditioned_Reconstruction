"""Deterministic refit of the set models behind the manuscript's numbers (docs/GCRE_DETERMINISTIC_REFIT_2026-11-16/PROTOCOL.md)."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
import time
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
import gcre_set_extensions as se
import gcre_partition_data as pdata
import gcre_sensitivity as sens

ROOT = se.ROOT; base = se.base; run = se.run; O = ROOT / 'output'
PROTOCOL = 'docs/GCRE_DETERMINISTIC_REFIT_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_deterministic_refit.py', 'setup/gcre_set_extensions.py', 'code/set_transformer_baseline.py', 'code/set_profile_model.py', PROTOCOL]
OUT = O / 'gcre_deterministic_refit_20261116'
nd = lambda s, q, t: base.metrics(s, q, t)['ndcg@20']


def one(seed, out):
    x, g, fam, train, val, test, tr, vq, vt, tq, tt, audit = se.partition(seed); gv, ge = g[val], g[test]; fe = fam[test]
    cond = se.Cond(x[tr], g[tr], 10); mods = {}
    for name, kind, mixed in (('blind', 'blind', False), ('id', 'id', False), ('profile', 'profile', False), ('mixed', 'id', True)):
        mods[name] = (kind, [se.fit(kind, x[tr], g[tr], cond, vq, vt, gv, gv, i, seed, out / f'{name}_{i}', 10, mixed=mixed) for i in (901, 902)])
    score = lambda name, q, gg: np.mean([se.predict(m, mods[name][0], q, gg, cond) for m in mods[name][1]], axis=0)
    met = {n: nd(score(n, tq, ge), tq, tt) for n in mods}
    with np.load(O / f'gcre_set_transformer_20261115/s{seed}/test_arrays.npz') as z:
        saved = dict(blind=z['set_blind|ndcg@20'].copy(), id=z['set_conditioned|ndcg@20'].copy()); gcre = z['gcre|ndcg@20'].copy()
    with np.load(O / f'gcre_set_extensions_20261116/e1/s{seed}/arrays.npz') as z:
        saved['profile'] = z['profile'].copy()
    with np.load(O / f'gcre_set_extensions_20261116/e3/s{seed}/arrays.npz') as z:
        saved['mixed'] = z['0.5__mixed_id'].copy()
    b = lambda d_, gg=ge, ff=fe: run.bootstrap(d_, gg, ff)
    c = dict(id_minus_blind=b(met['id'] - met['blind']), profile_minus_id=b(met['profile'] - met['id']), gcre_minus_id=b(gcre - met['id']),
             mixed_minus_id_at_0_5=b(met['mixed'] - met['id']))
    for frac in (0.25, 0.75):
        q, t, keep = sens.masks(x[test], frac, seed + 2000); q, t = q[keep], t[keep]; gg, ff = ge[keep], fe[keep]
        c[f'mixed_minus_id_at_{frac}'] = b(nd(score('mixed', q, gg), q, t) - nd(score('id', q, gg), q, t), gg, ff)
    res = dict(seed=seed, macro={n: base.macro(v, ge) for n, v in met.items()}, saved_macro={n: base.macro(v, ge) for n, v in saved.items()},
               gcre_macro=base.macro(gcre, ge), contrasts=c)
    res['difference_from_saved'] = {n: res['macro'][n] - res['saved_macro'][n] for n in met}
    np.savez_compressed(out / 'arrays.npz', group=ge, family=fe, gcre=gcre, **met)
    return res


def main():
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True); torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    rc = dict(status='running', source_hashes={p: base.sha(ROOT / p) for p in SOURCES}, gpu=torch.cuda.get_device_name(0)); se.save(OUT / 'receipt.json', rc); t0 = time.perf_counter(); rs = []
    try:
        with sdpa_kernel(SDPBackend.MATH):
            for s in pdata.SEEDS:
                d = OUT / f's{s}'; d.mkdir(); r = one(s, d); rs.append(r); se.save(d / 'results.json', r)
                print('SEED', s, {k: round(v, 4) for k, v in r['macro'].items()}, {k: round(v, 4) for k, v in r['difference_from_saved'].items()},
                      {k: (round(v['delta'], 4), [round(z, 4) for z in v['ci99']]) for k, v in r['contrasts'].items()}, flush=True)
        summ = dict(macro={k: float(np.mean([r['macro'][k] for r in rs])) for k in rs[0]['macro']}, saved_macro={k: float(np.mean([r['saved_macro'][k] for r in rs])) for k in rs[0]['saved_macro']},
                    max_abs_difference_per_partition={k: float(max(abs(r['difference_from_saved'][k]) for r in rs)) for k in rs[0]['macro']},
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
