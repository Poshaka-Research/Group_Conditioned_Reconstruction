"""Verification, frequency control and comparison for one additional publisher panel (plan task W2-T04)."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import gcre_source_panels as sp
import learned_fusion_experiment as run
import gcre_source_experiment as experiment
from gcre_frequency_retrieval import make_pack, score_candidates, GAMMAS
from gcre_partition_frequency import base_scores
from learned_recipe_fusion import fit_reranker

ROOT = Path(__file__).resolve().parents[1]
base = run.screen.base; sha = base.sha


def verify_arm(panel, arm):
    """Original saved-model replay verifier on this arm's learned directory."""
    learned = ROOT / f'output/gcre_source_panels_20261115/{panel}/{arm}/learned'
    if (learned / 'verification.json').exists():
        return json.loads((learned / 'verification.json').read_text())
    experiment.configure(arm, learned); run.SEED = sp.SALT; run.prepare = lambda: sp.prepare(panel)
    import verify_learned_fusion as original
    original.OUT = learned; original.main()
    return json.loads((learned / 'verification.json').read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--panel', choices=sorted(sp.PANELS), required=True)
    ap.add_argument('--stage', choices=['verify-conditioned', 'verify-blind', 'frequency'], required=True); a = ap.parse_args()
    root = ROOT / f'output/gcre_source_panels_20261115/{a.panel}'
    if a.stage.startswith('verify'):
        v = verify_arm(a.panel, a.stage.split('-')[1]); print(a.panel, a.stage, v['status'], v['checks']); return
    out = root / 'frequency'
    if out.exists():
        raise SystemExit('Refusing overwrite')
    for arm in ('conditioned', 'blind'):
        if json.loads((root / arm / 'learned/verification.json').read_text())['status'] != 'passed':
            raise SystemExit('Parent not verified: ' + arm)
    out.mkdir(parents=True); torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    x, g, fam, parts, vocab, audit = sp.prepare(a.panel); train, val, test = parts; src = root / 'blind/learned'
    with np.load(src / 'split_manifest.npz', allow_pickle=False) as z:
        assert np.array_equal(z['test'], test) and np.array_equal(z['family'], fam)
        ids = z['oof_ids'].copy(); folds = [(z[f'fold{j}_fit'].copy(), z[f'fold{j}_heldout'].copy()) for j in range(3)]
    cached = []
    for j, (fit, held) in enumerate(folds):
        q, t = base.queries(x[held], 12093000 + j); cached.append((base_scores(src, f'fold{j}', x, q, g[held]), q, t, fit, held))
    vq, vt = base.queries(x[val], sp.SALT + 1000); vs = base_scores(src, 'full', x, vq, g[val])
    curve = []; best = -np.inf
    with threadpool_limits(limits=2):
        for gamma in GAMMAS:
            packs = [make_pack(sc, q, g[h], x[f], g[f], gamma) for sc, q, t, f, h in cached]
            oof = {k: np.concatenate([p[k] for p in packs]) for k in ('rr', 'qf', 'candidate_features', 'candidate_ids', 'group', 'query')}
            tg = np.concatenate([c[2] for c in cached]); vp = make_pack(vs, vq, g[val], x[train], g[train], gamma)
            for leaves in (15, 31):
                for iters in (100, 200):
                    model = fit_reranker(oof, tg, leaves, iters)
                    for eta in (0, .25, .5, .75, 1):
                        val_score = base.macro(base.metrics(score_candidates(model, vp, eta), vq, vt)['ndcg@20'], g[val])
                        row = dict(gamma=gamma, leaves=leaves, iterations=iters, eta=eta, score=val_score); curve.append(row)
                        if val_score > best:
                            best = val_score; bm = model; choice = row
            del packs, oof, vp; gc.collect()
    joblib.dump(bm, out / 'reranker.joblib')
    (out / 'selection.json').write_text(json.dumps(dict(selected=choice, curve=curve, model_sha256=sha(out / 'reranker.joblib')), indent=1))
    tq, tt = base.queries(x[test], sp.SALT + 2000); ts = base_scores(src, 'full', x, tq, g[test])
    freq = base.metrics(score_candidates(bm, make_pack(ts, tq, g[test], x[train], g[train], choice['gamma']), choice['eta']), tq, tt)['ndcg@20']
    arr = {}
    for arm in ('conditioned', 'blind'):
        with np.load(root / arm / 'learned/test_arrays.npz') as z:
            assert np.array_equal(z['family'], fam[test]); arr[arm] = z['reranker|ndcg@20'].copy(); arr[arm + '_constant'] = z['constant|ndcg@20'].copy()
    np.savez_compressed(out / 'test_arrays.npz', frequency=freq, family=fam[test], group=g[test], **arr)
    b = lambda dlt: run.bootstrap(dlt, g[test], fam[test]); m = lambda v: base.macro(v, g[test])
    res = dict(panel=a.panel, test_recipes=int(len(test)), selected=choice,
               scores=dict(conditioned=m(arr['conditioned']), blind=m(arr['blind']), frequency=m(freq), conditioned_constant=m(arr['conditioned_constant'])),
               contrasts=dict(primary_conditioned_minus_blind=b(arr['conditioned'] - arr['blind']), conditioned_minus_frequency=b(arr['conditioned'] - freq),
                              frequency_minus_blind=b(freq - arr['blind']), reranker_minus_constant=b(arr['conditioned'] - arr['conditioned_constant'])))
    (out / 'results.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v if k != 'contrasts' else {c: (round(x['delta'], 4), [round(z, 4) for z in x['ci99']]) for c, x in v.items()}) for k, v in res.items()}))


if __name__ == '__main__':
    main()
