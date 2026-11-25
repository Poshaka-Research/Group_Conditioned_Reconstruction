"""Common-pool attribution (plan task W1): three feature sets ranking one shared candidate pool."""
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
import learned_fusion_experiment as run
from learned_recipe_fusion import fit_reranker
from gcre_frequency_control import load_base as load_blind
from gcre_tuned_base_experiment import load_bases as load_cond
from gcre_frequency_retrieval import make_pack as freq_pack
from gcre_common_pool import ranks, common_pool, features_at, pool_scores, FIXED

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'docs/GCRE_COMMON_POOL_2026-11-15/PROTOCOL.md'
OWN = ['setup/gcre_common_pool_experiment.py', 'code/gcre_common_pool.py', 'code/learned_recipe_fusion.py',
       'code/gcre_frequency_retrieval.py', 'setup/gcre_frequency_control.py', 'setup/gcre_tuned_base_experiment.py', PROTOCOL]
base = run.screen.base; sha = base.sha
MODES = ('conditioned', 'frequency', 'blind')


def panel(name):
    if name.startswith('s1209'):
        import gcre_partition_data as pdata
        seed = int(name[1:]); assert seed in pdata.SEEDS
        p = ROOT / f'output/gcre_partitions_20261115/{name}'
        return (lambda: pdata.prepare(seed)), seed, p / 'conditioned', p / 'blind', p / 'frequency/selection.json', 'partition_verification.json'
    if name == 'src1':
        import gcre_source_data as d
        p = ROOT / 'output/gcre_source_20261029'
        return d.prepare, d.SEED, p / 'conditioned', p / 'blind', ROOT / 'output/gcre_frequency_retrieval_20261030/original/selection.json', 'source_verification.json'
    if name == 'src2':
        import gcre_additional_source_preflight as d
        p = ROOT / 'output/gcre_additional_source_20261029'
        return d.prepare, d.SEED, p / 'conditioned', p / 'blind', ROOT / 'output/gcre_frequency_retrieval_20261030/additional/selection.json', 'source_verification.json'
    raise SystemExit('Unknown panel')


def expert_scores(bases, q, qg):
    matrices, models = bases
    s = [run.ease_predict(matrices, q, qg)]
    s += [np.mean([run.screen.predict(m, q, qg) for m in models[a]], axis=0) for a in ('bias', 'conditioned')]
    return s


def block(cond, blind, gamma, x, g, fit, q, qg):
    """Common pool and the three feature sets for one block of queries."""
    cs = expert_scores(cond, q, qg); bs = expert_scores(blind, q, qg)
    rr_c = freq_pack(cs, q, qg, x[fit], g[fit], 0.0)['rr']
    r_full = ranks(rr_c @ FIXED.astype(np.float32), q)
    fp = freq_pack(bs, q, qg, x[fit], g[fit], gamma)
    gen = fp['generator'] if gamma > 0 else fp['rr'] @ FIXED.astype(np.float32)
    r_freq = ranks(gen, q)
    ids, s = common_pool(r_full, r_freq, q)
    feats = {'conditioned': features_at(cs, q, qg, x[fit], g[fit], ids, 'conditioned'),
             'frequency': features_at(bs, q, qg, x[fit], g[fit], ids, 'frequency'),
             'blind': features_at(bs, q, qg, x[fit], g[fit], ids, 'blind')}
    orig = {'conditioned': np.argsort(-np.where(q == 0, rr_c @ FIXED.astype(np.float32), -np.inf), axis=1, kind='stable')[:, :100],
            'frequency': np.argsort(-np.where(q == 0, gen, -np.inf), axis=1, kind='stable')[:, :100]}
    return ids, s, feats, orig


def recall_at(ids, target, group):
    return base.macro(np.take_along_axis(target, ids, axis=1).sum(1) / target.sum(1), group)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--panel', required=True); a = ap.parse_args()
    prepare, seed, cpar, bpar, fsel_path, vname = panel(a.panel)
    out = ROOT / 'output/gcre_common_pool_20261115' / a.panel
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if out.exists():
        raise SystemExit('Refusing overwrite')
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    binding = {}
    for tag, par in (('conditioned', cpar), ('blind', bpar)):
        v = read(par / vname); lr = read(par / 'learned/receipt.json')
        if v['status'] != 'passed' or lr['status'] != 'complete':
            raise SystemExit('Parent not verified: ' + tag)
        for nm, h in lr['checkpoint_hashes'].items():
            if sha(par / 'learned' / nm) != h:
                raise ValueError('checkpoint mismatch ' + nm)
        binding[tag] = dict(verification=sha(par / vname), learned_receipt=sha(par / 'learned/receipt.json'))
    fsel = read(fsel_path)['selected']; gamma = float(fsel['gamma']); binding['frequency_selection'] = sha(fsel_path)
    out.mkdir(parents=True); started = time.perf_counter()
    save = lambda p, o: p.write_text(json.dumps(o, indent=2, allow_nan=False), encoding='utf-8')
    receipt = dict(status='running', panel=a.panel, outer_seed=seed, gamma=gamma, parents=binding,
                   source_hashes={p: sha(ROOT / p) for p in OWN},
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__, numpy=np.__version__, threads=2))
    write = lambda: save(out / 'receipt.json', receipt); write()
    try:
        torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
        x, g, fam, parts, vocab, audit = prepare(); train, val, test = parts; receipt['input_hashes'] = audit['input_sha256']
        with np.load(cpar / 'learned/split_manifest.npz', allow_pickle=False) as z, np.load(bpar / 'learned/split_manifest.npz', allow_pickle=False) as zb:
            for key, exp in [('family', fam), ('group', g), ('train', train), ('validation', val), ('test', test)]:
                assert np.array_equal(z[key], exp) and np.array_equal(zb[key], exp), 'manifest mismatch ' + key
            folds = [(z[f'fold{j}_fit'].copy(), z[f'fold{j}_heldout'].copy()) for j in range(3)]
            for j in range(3):
                assert np.array_equal(z[f'fold{j}_heldout'], zb[f'fold{j}_heldout'])
            oof_ids = z['oof_ids'].copy()
        feats = {m: [] for m in MODES}; pools = []; targets = []; groups = []; helds = []
        for j, (fit, held) in enumerate(folds):
            cond = load_cond(cpar / 'learned', f'fold{j}', x.shape[1]); blind = load_blind(bpar / 'learned', f'fold{j}', x.shape[1])
            q, t = base.queries(x[held], 12093000 + j)
            ids, s, f, _ = block(cond, blind, gamma, x, g, fit, q, g[held])
            for m in MODES:
                feats[m].append(f[m])
            pools.append(ids); targets.append(t); groups.append(g[held]); helds.append(held)
            del cond, blind, f; gc.collect(); torch.cuda.empty_cache(); print('FOLD', j, flush=True)
        assert np.array_equal(np.concatenate(helds), oof_ids)
        tgt = np.concatenate(targets); oofg = np.concatenate(groups); oofpool = np.concatenate(pools)
        cond = load_cond(cpar / 'learned', 'full', x.shape[1]); blind = load_blind(bpar / 'learned', 'full', x.shape[1])
        vq, vt = base.queries(x[val], seed + 1000)
        vids, vs, vf, vorig = block(cond, blind, gamma, x, g, train, vq, g[val])
        value = lambda sc: base.macro(base.metrics(sc, vq, vt)['ndcg@20'], g[val])
        selections = {}; models = {}
        with threadpool_limits(limits=2):
            for m in MODES:
                pack = dict(candidate_ids=oofpool, candidate_features=np.concatenate(feats[m]), group=oofg)
                curve = []; best = -np.inf
                for leaves in (15, 31):
                    for iters in (100, 200):
                        model = fit_reranker(pack, tgt, leaves, iters)
                        for eta in (0, .25, .5, .75, 1):
                            sc = value(pool_scores(model, vf[m], vids, vs, eta)); row = dict(leaves=leaves, iterations=iters, eta=eta, score=sc); curve.append(row)
                            if sc > best:
                                best = sc; bm = model; choice = row
                selections[m] = dict(selected=choice, curve=curve); models[m] = bm; joblib.dump(bm, out / f'reranker_{m}.joblib')
                del pack; gc.collect(); print('SELECT', m, choice, flush=True)
        save(out / 'selection.json', dict(models=selections, gamma=gamma, validation_pool_recall100=recall_at(vids, vt, g[val])))
        receipt.update(phase='selections frozen; test', selection_sha256=sha(out / 'selection.json'),
                       model_hashes={m: sha(out / f'reranker_{m}.joblib') for m in MODES}); write()
        tq, tt = base.queries(x[test], seed + 2000)
        tids, ts, tf, torig = block(cond, blind, gamma, x, g, train, tq, g[test])
        arrays = dict(family=fam[test], group=g[test])
        for m in MODES:
            met = base.metrics(pool_scores(models[m], tf[m], tids, ts, selections[m]['selected']['eta']), tq, tt)
            for k, v in met.items():
                arrays[f'{m}|{k}'] = v
        with np.load(cpar / 'learned/test_arrays.npz', allow_pickle=False) as z:
            assert np.array_equal(z['family'], fam[test]) and np.array_equal(z['group'], g[test])
            arrays['original_conditioned_reranker|ndcg@20'] = z['reranker|ndcg@20'].copy()
        np.savez_compressed(out / 'test_arrays.npz', **arrays)
        boot = lambda d: run.bootstrap(d, g[test], fam[test])
        nd = lambda m: arrays[f'{m}|ndcg@20']
        contrasts = {'primary_conditioned_minus_frequency': boot(nd('conditioned') - nd('frequency')),
                     'frequency_minus_blind': boot(nd('frequency') - nd('blind')),
                     'conditioned_minus_blind': boot(nd('conditioned') - nd('blind')),
                     'common_pool_conditioned_minus_original_conditioned_reranker': boot(nd('conditioned') - arrays['original_conditioned_reranker|ndcg@20'])}
        for c in contrasts.values():
            c['worst_group'] = min(c['group_delta'].values()); c['positive_groups'] = int(sum(v > 0 for v in c['group_delta'].values()))
        save(out / 'results.json', dict(panel=a.panel, gamma=gamma, scores={m: base.macro(nd(m), g[test]) for m in MODES},
                                        original_conditioned_reranker=base.macro(arrays['original_conditioned_reranker|ndcg@20'], g[test]),
                                        contrasts=contrasts, selected={m: selections[m]['selected'] for m in MODES},
                                        candidate_recall100=dict(common=recall_at(tids, tt, g[test]), conditioned_original=recall_at(torig['conditioned'], tt, g[test]),
                                                                 frequency_original=recall_at(torig['frequency'], tt, g[test])),
                                        test_rows=int(len(test)), test_arrays_sha256=sha(out / 'test_arrays.npz')))
        for rel, h in receipt['source_hashes'].items():
            assert sha(ROOT / rel) == h, 'source changed ' + rel
        receipt.update(status='complete', phase='complete', results_sha256=sha(out / 'results.json'))
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - started; write()
    r = read(out / 'results.json')
    print(json.dumps(dict(panel=a.panel, scores=r['scores'], primary={k: r['contrasts']['primary_conditioned_minus_frequency'][k] for k in ('delta', 'ci99')},
                          recall=r['candidate_recall100']), indent=1))


if __name__ == '__main__':
    main()
