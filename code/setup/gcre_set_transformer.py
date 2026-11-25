"""Set Transformer-style baseline on one GCRE partition (plan task W5-T02)."""
from __future__ import annotations
import argparse
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import torch
import gcre_partition_data as pdata
import learned_fusion_experiment as run
from masked_set_ranker import masked_loss
from set_transformer_baseline import SetCompletion

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'docs/GCRE_SET_TRANSFORMER_2026-11-15/PROTOCOL.md'
SOURCES = ['setup/gcre_set_transformer.py', 'code/set_transformer_baseline.py', 'code/masked_set_ranker.py', 'setup/gcre_partition_data.py', PROTOCOL]
base = run.screen.base; sha = base.sha; DEV = run.DEVICE


def predict(model, q, g):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(q), 512):
            out.append(model(torch.as_tensor(q[i:i + 512], device=DEV), torch.as_tensor(g[i:i + 512], device=DEV)).cpu().numpy())
    return np.concatenate(out)


def fit(x, g, vq, vt, vg, conditioned, init, salt, path):
    torch.manual_seed(init); model = SetCompletion(x.shape[1], 10, conditioned).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    tx = torch.as_tensor(x, device=DEV); tg = torch.as_tensor(g, device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(salt * 10000 + init)
    best = -np.inf; stale = 0; curve = []; started = time.perf_counter()
    for epoch in range(300):
        model.train(); order = torch.randperm(len(x), device=DEV, generator=gen)
        for ids in order.split(256):
            full = tx[ids]; rand = torch.rand(full.shape, device=DEV, generator=gen).masked_fill(full == 0, 2)
            rank = rand.argsort(1).argsort(1); q = full * (rank < (full.sum(1) // 2)[:, None])
            loss = masked_loss(model(q, tg[ids]), q, full - q)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        score = base.macro(base.metrics(predict(model, vq, vg), vq, vt)['ndcg@20'], vg); curve.append(score)
        if score > best:
            best = score; stale = 0; state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch >= 49 and stale >= 25:
            break
    model.load_state_dict(state)
    torch.save(state, path.with_suffix('.pt'))
    info = dict(conditioned=conditioned, init=init, epochs=len(curve), best_epoch=int(np.argmax(curve) + 1), validation_curve=curve,
                seconds=time.perf_counter() - started, checkpoint_sha256=sha(path.with_suffix('.pt')))
    path.with_suffix('.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print('FIT', path.name, info['epochs'], 'epochs best', round(best, 5), round(info['seconds'], 1), 's', flush=True)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--seed', type=int, required=True); a = ap.parse_args()
    if a.seed not in pdata.SEEDS:
        raise SystemExit('Seed not in frozen list')
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    out = ROOT / f'output/gcre_set_transformer_20261115/s{a.seed}'
    if out.exists():
        raise SystemExit('Refusing overwrite')
    out.mkdir(parents=True); started = time.perf_counter()
    save = lambda p, o: p.write_text(json.dumps(o, indent=2, allow_nan=False), encoding='utf-8')
    receipt = dict(status='running', seed=a.seed, source_hashes={p: sha(ROOT / p) for p in SOURCES},
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
    save(out / 'receipt.json', receipt)
    try:
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True, warn_only=True)
        x, g, fam, parts, vocab, audit = pdata.prepare(a.seed); train, val, test = parts; receipt['input_hashes'] = audit['input_sha256']
        vq, vt = base.queries(x[val], a.seed + 1000); tq, tt = base.queries(x[test], a.seed + 2000)
        tr = train[x[train].sum(1) >= 2]
        arrays = dict(family=fam[test], group=g[test]); res = {}
        for name, cond in (('blind', False), ('conditioned', True)):
            models = [fit(x[tr], g[tr], vq, vt, g[val], cond, init, a.seed, out / f'{name}_{init}') for init in (901, 902)]
            s = np.mean([predict(m, tq, g[test]) for m in models], axis=0)
            met = base.metrics(s, tq, tt)
            for k, v in met.items():
                arrays[f'set_{name}|{k}'] = v
            res[name] = run.screen.summarize(met, g[test])
        with np.load(ROOT / f'output/gcre_partitions_20261115/s{a.seed}/conditioned/learned/test_arrays.npz') as z:
            assert np.array_equal(z['family'], fam[test]) and np.array_equal(z['group'], g[test])
            arrays['gcre|ndcg@20'] = z['reranker|ndcg@20'].copy()
        np.savez_compressed(out / 'test_arrays.npz', **arrays)
        boot = lambda d: run.bootstrap(d, g[test], fam[test])
        contrasts = {'primary_gcre_minus_set_conditioned': boot(arrays['gcre|ndcg@20'] - arrays['set_conditioned|ndcg@20']),
                     'set_conditioned_minus_set_blind': boot(arrays['set_conditioned|ndcg@20'] - arrays['set_blind|ndcg@20'])}
        save(out / 'results.json', dict(seed=a.seed, models=res, gcre=base.macro(arrays['gcre|ndcg@20'], g[test]), contrasts=contrasts,
                                        test_arrays_sha256=sha(out / 'test_arrays.npz')))
        for rel, h in receipt['source_hashes'].items():
            assert sha(ROOT / rel) == h
        receipt.update(status='complete')
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - started; save(out / 'receipt.json', receipt)
    print('RESULT', a.seed, {k: round(v['ndcg@20']['macro'], 6) for k, v in res.items()}, {k: (round(v['delta'], 6), [round(z, 6) for z in v['ci99']]) for k, v in contrasts.items()}, flush=True)


if __name__ == '__main__':
    main()
