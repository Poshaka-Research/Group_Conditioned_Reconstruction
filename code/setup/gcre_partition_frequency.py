"""Frequency-retrieval control on one new partition, built on its verified blind bases."""
from __future__ import annotations
import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import gcre_partition_data as pdata
import learned_fusion_experiment as run
from gcre_frequency_control import load_base
from gcre_frequency_retrieval import make_pack, score_candidates, GAMMAS
from learned_recipe_fusion import fit_reranker

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'docs/GCRE_PARTITIONS_2026-11-15/PROTOCOL.md'
OWN = ['setup/gcre_partition_frequency.py', 'code/gcre_frequency_retrieval.py', 'setup/gcre_frequency_control.py',
       'setup/gcre_partition_data.py', PROTOCOL]
sha = run.screen.base.sha


def base_scores(src, stem, x, q, qg):
    matrices, models = load_base(src, stem, x.shape[1])
    scores = [run.ease_predict(matrices, q, qg)]
    scores += [np.mean([run.screen.predict(m, q, qg) for m in models[arm]], axis=0) for arm in ('bias', 'conditioned')]
    return scores


def diagnostics(pack, target, group):
    hits = np.take_along_axis(target, pack['candidate_ids'], axis=1).sum(1)
    total = target.sum(1)
    disc = 1 / np.log2(np.arange(2, 22)); cs = np.r_[0, np.cumsum(disc)]
    return {'candidate_recall100': run.screen.base.macro(hits / total, group),
            'candidate_ndcg20_ceiling': run.screen.base.macro(
                cs[np.minimum(hits, 20).astype(int)] / cs[np.minimum(total, 20).astype(int)], group)}


def parent_bind(parent: Path, arm: str, seed: int) -> dict:
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    r = read(parent / 'receipt.json'); v = read(parent / 'partition_verification.json'); lr = read(parent / 'learned/receipt.json')
    if r['status'] != 'complete' or v['status'] != 'passed' or r['arm'] != arm or r['seed'] != seed:
        raise ValueError('Unverified parent')
    for rel, h in r['source_hashes'].items():
        if sha(ROOT / rel) != h:
            raise ValueError('Parent source mismatch ' + rel)
    for path, h in r['input_hashes'].items():
        if sha(path) != h:
            raise ValueError('Parent input mismatch ' + path)
    for rel, h in v['artifact_hashes'].items():
        if sha(parent / rel) != h:
            raise ValueError('Parent verification mismatch ' + rel)
    for name, h in lr['checkpoint_hashes'].items():
        if sha(parent / 'learned' / name) != h:
            raise ValueError('Parent checkpoint mismatch ' + name)
    return {'receipt': sha(parent / 'receipt.json'), 'verification': sha(parent / 'partition_verification.json'),
            'learned_receipt': sha(parent / 'learned/receipt.json'), 'checkpoints': lr['checkpoint_hashes']}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--parent', type=Path, required=True, help='Directory holding conditioned/ and blind/ for this seed')
    args = ap.parse_args(); seed = args.seed; source = args.parent.resolve(); out = source / 'frequency'
    if seed not in pdata.SEEDS:
        raise SystemExit('Seed is not in the frozen list')
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required before fitting')
    if out.exists():
        raise SystemExit('Refusing overwrite')
    out.mkdir(parents=True); started = time.perf_counter()
    receipt = {'status': 'running', 'phase': 'lineage', 'seed': seed,
               'source_hashes': {p: sha(ROOT / p) for p in OWN},
               'environment': {'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
                               'numpy': np.__version__, 'device': str(run.DEVICE)},
               'search': {'gammas': list(GAMMAS), 'leaves': [15, 31], 'iterations': [100, 200],
                          'eta': [0, .25, .5, .75, 1], 'threads': 2}}
    save = lambda path, obj: path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    write = lambda: save(out / 'receipt.json', receipt)
    write()
    try:
        parents = {a: source / a for a in ('blind', 'conditioned')}
        binding = {a: parent_bind(p, a, seed) for a, p in parents.items()}; receipt['parents'] = binding
        torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
        x, g, fam, parts, vocab, audit = pdata.prepare(seed); train, val, test = parts; src = parents['blind'] / 'learned'
        with np.load(src / 'split_manifest.npz', allow_pickle=False) as z:
            for key, expected in [('family', fam), ('group', g), ('train', train), ('validation', val), ('test', test)]:
                if not np.array_equal(z[key], expected):
                    raise ValueError('Manifest mismatch ' + key)
            ids = z['oof_ids'].copy()
            folds = [(z[f'fold{j}_fit'].copy(), z[f'fold{j}_validation'].copy(), z[f'fold{j}_heldout'].copy()) for j in range(3)]
        cached = []; helds = []
        for j, (fit, valid, held) in enumerate(folds):
            if set(fam[fit]) & (set(fam[valid]) | set(fam[held])) or set(fam[valid]) & set(fam[held]):
                raise ValueError('Family overlap')
            q, t = run.screen.base.queries(x[held], 12093000 + j)
            cached.append((base_scores(src, f'fold{j}', x, q, g[held]), q, t, fit, held)); helds.append(held)
        if not np.array_equal(np.concatenate(helds), ids):
            raise ValueError('OOF order mismatch')
        vq, vt = run.screen.base.queries(x[val], seed + 1000)
        vs = base_scores(src, 'full', x, vq, g[val])
        receipt['phase'] = 'validation joint grid'; write()
        curve = []; diag = {}; bestscore = -np.inf; best = None; choice = None
        with threadpool_limits(limits=2):
            for gamma in GAMMAS:
                packs = [make_pack(sc, q, g[held], x[fit], g[fit], gamma) for sc, q, t, fit, held in cached]
                oof = {k: np.concatenate([p[k] for p in packs]) for k in ('rr', 'qf', 'candidate_features', 'candidate_ids', 'group', 'query')}
                targets = np.concatenate([item[2] for item in cached])
                vp = make_pack(vs, vq, g[val], x[train], g[train], gamma); diag[str(gamma)] = diagnostics(vp, vt, g[val])
                for leaves in (15, 31):
                    for iters in (100, 200):
                        model = fit_reranker(oof, targets, leaves, iters)
                        for eta in (0, .25, .5, .75, 1):
                            value = run.screen.base.macro(run.screen.base.metrics(score_candidates(model, vp, eta), vq, vt)['ndcg@20'], g[val])
                            row = {'gamma': gamma, 'leaves': leaves, 'iterations': iters, 'eta': eta, 'score': value}; curve.append(row)
                            if value > bestscore:
                                bestscore = value; best = model; choice = row
                del packs, oof, vp, targets; gc.collect()
                print('VALIDATION GAMMA', gamma, flush=True)
        joblib.dump(best, out / 'reranker.joblib')
        save(out / 'selection.json', {'selected': choice, 'curve': curve, 'validation_candidate_diagnostics': diag,
                                      'selection_rule': 'first maximum in gamma, leaves, iterations, eta loop order',
                                      'model_sha256': sha(out / 'reranker.joblib'), 'oof_rows': len(ids)})
        receipt.update(phase='selection frozen; test', selection_sha256=sha(out / 'selection.json'),
                       model_sha256=sha(out / 'reranker.joblib')); write()
        tq, tt = run.screen.base.queries(x[test], seed + 2000)
        ts = base_scores(src, 'full', x, tq, g[test]); tp = make_pack(ts, tq, g[test], x[train], g[train], choice['gamma'])
        metric = run.screen.base.metrics(score_candidates(best, tp, choice['eta']), tq, tt)
        arrays = {'family': fam[test], 'group': g[test]}
        for k, v in metric.items():
            arrays['frequency|' + k] = v
        np.savez_compressed(out / 'test_arrays.npz', **arrays)
        save(out / 'results.json', {'seed': seed, 'selected': choice, 'frequency': run.screen.summarize(metric, g[test]),
                                    'candidate_diagnostics': diagnostics(tp, tt, g[test]), 'test_rows': len(test),
                                    'test_arrays_sha256': sha(out / 'test_arrays.npz')})
        for rel, h in receipt['source_hashes'].items():
            if sha(ROOT / rel) != h:
                raise ValueError('Source changed ' + rel)
        for p, h in audit['input_sha256'].items():
            if sha(p) != h:
                raise ValueError('Input changed ' + p)
        for a, p in parents.items():
            if parent_bind(p, a, seed) != binding[a]:
                raise ValueError('Parent changed ' + a)
        if sha(out / 'selection.json') != receipt['selection_sha256'] or sha(out / 'reranker.joblib') != receipt['model_sha256']:
            raise ValueError('Frozen selection changed')
        receipt.update(status='complete', phase='complete', results_sha256=sha(out / 'results.json'),
                       test_arrays_sha256=sha(out / 'test_arrays.npz'))
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - started; write()


if __name__ == '__main__':
    main()
