"""Observation-fraction sensitivity of saved GCRE pipelines (plan task W9-T01); no refit."""
from __future__ import annotations
import json
import time
from pathlib import Path
import joblib
import numpy as np
import torch
import gcre_partition_data as pdata
import learned_fusion_experiment as run
from learned_recipe_fusion import inputs, rerank_scores
from gcre_source_control import blind_inputs
from gcre_frequency_control import load_base as load_blind
from gcre_tuned_base_experiment import load_bases as load_cond

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/gcre_sensitivity_20261115'
PROTOCOL = 'docs/GCRE_SENSITIVITY_2026-11-15/PROTOCOL.md'
base = run.screen.base; sha = base.sha
FRACTIONS = (0.25, 0.5, 0.75)


def masks(x, frac, seed):
    if frac == 0.5:
        return base.queries(x, seed)
    rng = np.random.default_rng(seed + int(round(100 * frac)))
    q = np.zeros_like(x); keep = np.ones(len(x), bool)
    for i, row in enumerate(x):
        ids = np.flatnonzero(row); k = max(1, int(np.floor(frac * len(ids))))
        if k >= len(ids):
            keep[i] = False; continue
        q[i, rng.permutation(ids)[:k]] = 1
    return q, x - q, keep


def experts(bases, q, g):
    m, models = bases
    return [run.ease_predict(m, q, g)] + [np.mean([run.screen.predict(mm, q, g) for mm in models[a]], axis=0) for a in ('bias', 'conditioned')]


def main():
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    OUT.mkdir(parents=True); started = time.perf_counter(); torch.set_num_threads(4); res = {}
    for s in pdata.SEEDS:
        x, g, fam, parts, vocab, audit = pdata.prepare(s); train, val, test = parts
        par = ROOT / f'output/gcre_partitions_20261115/s{s}'
        cond = load_cond(par / 'conditioned/learned', 'full', x.shape[1]); blind = load_blind(par / 'blind/learned', 'full', x.shape[1])
        cs = json.loads((par / 'conditioned/learned/selections.json').read_text())['models']
        bs = json.loads((par / 'blind/learned/selections.json').read_text())['models']
        cr = joblib.load(par / 'conditioned/learned/reranker.joblib'); br = joblib.load(par / 'blind/learned/reranker.joblib')
        res[s] = {}
        for frac in FRACTIONS:
            m = masks(x[test], frac, s + 2000)
            q, t = m[0], m[1]; keep = m[2] if len(m) == 3 else np.ones(len(q), bool)
            q, t = q[keep], t[keep]; gg = g[test][keep]; ff = fam[test][keep]
            pc = inputs(experts(cond, q, gg), q, gg, x[train], g[train]); pb = blind_inputs(experts(blind, q, gg), q, gg, x[train], g[train])
            nd = lambda sc: base.metrics(sc, q, t)['ndcg@20']
            a_rr = nd(rerank_scores(cr, pc, cs['reranker']['selected']['eta'])); a_c = nd(pc['rr'] @ np.array(cs['constant']['selected']['weights']))
            b_rr = nd(rerank_scores(br, pb, bs['reranker']['selected']['eta']))
            if frac == 0.5:
                with np.load(par / 'conditioned/learned/test_arrays.npz') as z:
                    assert np.allclose(a_rr, z['reranker|ndcg@20'], atol=1e-7), 'half-mask replay mismatch'
            res[s][str(frac)] = dict(n=int(keep.sum()), dropped=int((~keep).sum()), complete=base.macro(a_rr, gg), constant=base.macro(a_c, gg), blind=base.macro(b_rr, gg),
                                     cond_minus_blind=run.bootstrap(a_rr - b_rr, gg, ff), rerank_minus_constant=run.bootstrap(a_rr - a_c, gg, ff))
            print(s, frac, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[s][str(frac)].items() if k in ('n', 'complete', 'constant', 'blind')},
                  round(res[s][str(frac)]['cond_minus_blind']['delta'], 4), round(res[s][str(frac)]['rerank_minus_constant']['delta'], 4), flush=True)
    summ = {}
    for frac in FRACTIONS:
        f = str(frac); r = [res[s][f] for s in pdata.SEEDS]
        summ[f] = {k: float(np.mean([x[k] for x in r])) for k in ('complete', 'constant', 'blind')}
        for c in ('cond_minus_blind', 'rerank_minus_constant'):
            summ[f][c] = dict(mean=float(np.mean([x[c]['delta'] for x in r])), above=int(sum(x[c]['ci99'][0] > 0 for x in r)), below=int(sum(x[c]['ci99'][1] < 0 for x in r)))
    (OUT / 'results.json').write_text(json.dumps(dict(per_seed=res, summary=summ, seconds=time.perf_counter() - started,
                                                     source_sha256=sha(Path(__file__).resolve())), indent=1), encoding='utf-8')
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
