"""Tuned-base reranking on saved conditioned bases; classifier refits only."""
from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import learned_fusion_experiment as run
from learned_recipe_fusion import fit_reranker
from gcre_tuned_base import select_weights, tuned_pack, tuned_scores, FIXED

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'docs/GCRE_TUNED_BASE_2026-11-15/PROTOCOL.md'
OWN = ['setup/gcre_tuned_base_experiment.py', 'code/gcre_tuned_base.py', 'code/learned_recipe_fusion.py',
       'code/masked_set_ranker.py', 'setup/learned_fusion_experiment.py', PROTOCOL]
base = run.screen.base
sha = base.sha
GROUPS = base.GROUPS


def panel(name: str):
    """Return (prepare_fn, outer_seed, parent_dir, verification_file)."""
    if name == 'rand0':
        import gcre_partition_data as pdata
        return (lambda: pdata.prepare(20260912)), 20260912, ROOT / 'output/gcre_refresh_20261028/duplicate_union_gcre', None
    if name == 'src1':
        import gcre_source_data as d
        return d.prepare, d.SEED, ROOT / 'output/gcre_source_20261029/conditioned', 'source_verification.json'
    if name == 'src2':
        import gcre_additional_source_preflight as d
        return d.prepare, d.SEED, ROOT / 'output/gcre_additional_source_20261029/conditioned', 'source_verification.json'
    if name.startswith('s') and name[1:].isdigit():
        import gcre_partition_data as pdata
        seed = int(name[1:])
        if seed not in pdata.SEEDS:
            raise SystemExit('Unknown partition seed')
        return (lambda: pdata.prepare(seed)), seed, ROOT / f'output/gcre_partitions_20261115/{name}/conditioned', 'partition_verification.json'
    raise SystemExit('Unknown panel')


def load_bases(src: Path, stem: str, items: int):
    with np.load(src / f'{stem}_ease.npz', allow_pickle=False) as z:
        matrices = list(z['groups'])
    models = {}
    for arm in ('bias', 'conditioned'):
        models[arm] = []
        for init in (901, 902):
            model = run.MaskedSetRanker(items, 10, arm).to(run.DEVICE)
            with np.load(src / f'{stem}_{arm}_{init}.npz', allow_pickle=False) as z:
                model.load_state_dict({k: torch.from_numpy(z[k].copy()) for k in z.files})
            model.eval(); models[arm].append(model)
    return matrices, models


def base_scores(bases, q, qg):
    matrices, models = bases
    scores = [run.ease_predict(matrices, q, qg)]
    scores += [np.mean([run.screen.predict(m, q, qg) for m in models[arm]], axis=0) for arm in ('bias', 'conditioned')]
    return scores


def diag(pack, target, group):
    hits = np.take_along_axis(target, pack['candidate_ids'], axis=1).sum(1)
    return base.macro(hits / target.sum(1), group)


def boot(delta, group, family):
    b = run.bootstrap(delta, group, family)
    b['worst_group'] = min(b['group_delta'].values()); b['positive_groups'] = int(sum(v > 0 for v in b['group_delta'].values()))
    return b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--panel', required=True)
    args = ap.parse_args()
    prepare, seed, parent, vfile = panel(args.panel)
    out = ROOT / 'output/gcre_tuned_base_20261115' / args.panel
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required before fitting')
    if out.exists():
        raise SystemExit('Refusing overwrite')
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    learned = parent / 'learned'
    lr = read(learned / 'receipt.json'); lv = read(learned / 'verification.json')
    if lr['status'] != 'complete' or lv['status'] != 'passed':
        raise SystemExit('Parent not complete and verified')
    for name, h in lr['checkpoint_hashes'].items():
        if sha(learned / name) != h:
            raise ValueError('Parent checkpoint mismatch ' + name)
    binding = dict(learned_receipt=sha(learned / 'receipt.json'), learned_verification=sha(learned / 'verification.json'),
                   selections=sha(learned / 'selections.json'), test_arrays=sha(learned / 'test_arrays.npz'),
                   split_manifest=sha(learned / 'split_manifest.npz'))
    if vfile:
        v = read(parent / vfile)
        if v['status'] != 'passed':
            raise SystemExit('Parent verification not passed')
        for rel, h in v['artifact_hashes'].items():
            if sha(parent / rel) != h:
                raise ValueError('Parent artifact mismatch ' + rel)
        binding['outer_verification'] = sha(parent / vfile)
    out.mkdir(parents=True); started = time.perf_counter()
    save = lambda path, obj: path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    receipt = dict(status='running', panel=args.panel, outer_seed=seed, parent=str(parent), parent_binding=binding,
                   source_hashes={p: sha(ROOT / p) for p in OWN},
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                                    numpy=np.__version__, device=str(run.DEVICE), threads=2),
                   search=dict(weights='quarter-simplex, 15 vectors', leaves=[15, 31], iterations=[100, 200], eta=[0, .25, .5, .75, 1]))
    write = lambda: save(out / 'receipt.json', receipt)
    write()
    try:
        torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
        x, g, fam, parts, vocab, audit = prepare(); train, val, test = parts
        receipt['input_hashes'] = audit['input_sha256']
        with np.load(learned / 'split_manifest.npz', allow_pickle=False) as z:
            for key, expected in [('family', fam), ('group', g), ('train', train), ('validation', val), ('test', test)]:
                if not np.array_equal(z[key], expected):
                    raise ValueError('Manifest mismatch ' + key)
            oof_ids = z['oof_ids'].copy()
            folds = [(z[f'fold{j}_fit'].copy(), z[f'fold{j}_validation'].copy(), z[f'fold{j}_heldout'].copy()) for j in range(3)]
        parent_sel = read(learned / 'selections.json')['models']
        packs = []; targets = []; fold_weights = []; helds = []
        for j, (fit, valid, held) in enumerate(folds):
            bases = load_bases(learned, f'fold{j}', x.shape[1])
            iq, it = base.queries(x[valid], 12094000 + j)
            ip = tuned_pack(base_scores(bases, iq, g[valid]), iq, g[valid], x[fit], g[fit], FIXED)
            w, curve = select_weights(ip['rr'], iq, it, g[valid], base.metrics, base.macro)
            q, t = base.queries(x[held], 12093000 + j)
            packs.append(tuned_pack(base_scores(bases, q, g[held]), q, g[held], x[fit], g[fit], w))
            targets.append(t); helds.append(held); fold_weights.append(dict(fold=j, weights=w.tolist(), curve=curve))
            del bases
            print('FOLD', j, 'weights', w.tolist(), flush=True)
        if not np.array_equal(np.concatenate(helds), oof_ids):
            raise ValueError('OOF order mismatch')
        oof = {k: np.concatenate([p[k] for p in packs]) for k in ('rr', 'qf', 'candidate_features', 'candidate_ids', 'group', 'query')}
        target = np.concatenate(targets)
        full = load_bases(learned, 'full', x.shape[1])
        vq, vt = base.queries(x[val], seed + 1000); vs = base_scores(full, vq, g[val])
        probe = tuned_pack(vs, vq, g[val], x[train], g[train], FIXED)
        w_star, wcurve = select_weights(probe['rr'], vq, vt, g[val], base.metrics, base.macro)
        recorded = parent_sel['constant']['selected']
        if not np.allclose(w_star, recorded['weights']) or abs(max(c['score'] for c in wcurve) - recorded['score']) > 1e-9:
            raise ValueError('Outer weights do not reproduce the parent constant-fusion selection')
        vp = tuned_pack(vs, vq, g[val], x[train], g[train], w_star)
        value = lambda s: base.macro(base.metrics(s, vq, vt)['ndcg@20'], g[val])
        if abs(value(tuned_scores(None, vp, 0)) - recorded['score']) > 1e-9:
            raise ValueError('eta=0 does not reproduce constant fusion on validation')
        curve = []; bestscore = -np.inf; best = None; choice = None
        with threadpool_limits(limits=2):
            for leaves in (15, 31):
                for iters in (100, 200):
                    model = fit_reranker(oof, target, leaves, iters)
                    for eta in (0, .25, .5, .75, 1):
                        score = value(tuned_scores(model, vp, eta))
                        row = dict(leaves=leaves, iterations=iters, eta=eta, score=score); curve.append(row)
                        if score > bestscore:
                            bestscore = score; best = model; choice = row
                    print('RERANK FIT', leaves, iters, flush=True)
        joblib.dump(best, out / 'reranker.joblib')
        save(out / 'selection.json', dict(selected=choice, curve=curve, outer_weights=w_star.tolist(), outer_weight_curve=wcurve,
                                          fold_weights=fold_weights, parent_constant=recorded, parent_reranker=parent_sel['reranker']['selected'],
                                          validation_candidate_recall100=dict(tuned=diag(vp, vt, g[val]), fixed=diag(probe, vt, g[val])),
                                          model_sha256=sha(out / 'reranker.joblib')))
        receipt.update(phase='selection frozen; test', selection_sha256=sha(out / 'selection.json'), model_sha256=sha(out / 'reranker.joblib')); write()
        tq, tt = base.queries(x[test], seed + 2000); ts = base_scores(full, tq, g[test])
        tp = tuned_pack(ts, tq, g[test], x[train], g[train], w_star)
        fixed_pack = tuned_pack(ts, tq, g[test], x[train], g[train], FIXED)
        tuned = base.metrics(tuned_scores(best, tp, choice['eta']), tq, tt)
        eta0 = base.metrics(tuned_scores(None, tp, 0), tq, tt)['ndcg@20']
        with np.load(learned / 'test_arrays.npz', allow_pickle=False) as z:
            if not np.array_equal(z['family'], fam[test]) or not np.array_equal(z['group'], g[test]):
                raise ValueError('Parent test alignment mismatch')
            constant = z['constant|ndcg@20'].copy(); current = z['reranker|ndcg@20'].copy()
        if not np.allclose(eta0, constant, rtol=0, atol=1e-9):
            raise ValueError('eta=0 does not reproduce the parent constant-fusion test array')
        arrays = dict(family=fam[test], group=g[test], **{'tuned|' + k: v for k, v in tuned.items()})
        arrays['constant|ndcg@20'] = constant; arrays['current|ndcg@20'] = current
        np.savez_compressed(out / 'test_arrays.npz', **arrays)
        contrasts = dict(primary_tuned_minus_constant=boot(tuned['ndcg@20'] - constant, g[test], fam[test]),
                         secondary_tuned_minus_current=boot(tuned['ndcg@20'] - current, g[test], fam[test]),
                         reference_current_minus_constant=boot(current - constant, g[test], fam[test]))
        save(out / 'results.json', dict(panel=args.panel, selected=choice, outer_weights=w_star.tolist(),
                                        fold_weights=[f['weights'] for f in fold_weights],
                                        scores=dict(constant=base.macro(constant, g[test]), current=base.macro(current, g[test]),
                                                    tuned=base.macro(tuned['ndcg@20'], g[test])),
                                        tuned=run.screen.summarize(tuned, g[test]), contrasts=contrasts,
                                        candidate_recall100=dict(tuned=diag(tp, tt, g[test]), fixed=diag(fixed_pack, tt, g[test])),
                                        eta0_parity_max_abs=float(np.abs(eta0 - constant).max()),
                                        test_rows=int(len(test)), test_families=int(len(set(fam[test]))),
                                        test_arrays_sha256=sha(out / 'test_arrays.npz')))
        for rel, h in receipt['source_hashes'].items():
            if sha(ROOT / rel) != h:
                raise ValueError('Source changed ' + rel)
        for p, h in receipt['input_hashes'].items():
            if sha(p) != h:
                raise ValueError('Input changed ' + p)
        if sha(out / 'selection.json') != receipt['selection_sha256'] or sha(out / 'reranker.joblib') != receipt['model_sha256']:
            raise ValueError('Frozen selection changed')
        receipt.update(status='complete', phase='complete', results_sha256=sha(out / 'results.json'))
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - started; write()
    r = read(out / 'results.json')
    print(json.dumps(dict(panel=args.panel, scores=r['scores'], selected=r['selected'], outer_weights=r['outer_weights'],
                          primary={k: r['contrasts']['primary_tuned_minus_constant'][k] for k in ('delta', 'ci99', 'worst_group')},
                          secondary={k: r['contrasts']['secondary_tuned_minus_current'][k] for k in ('delta', 'ci99')},
                          recall=r['candidate_recall100']), indent=1))


if __name__ == '__main__':
    main()
