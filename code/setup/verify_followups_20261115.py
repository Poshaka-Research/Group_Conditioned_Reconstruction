"""Independent replay verifiers for four 15 November experiments that had only built-in checks (post-v22 item 15).

set_transformer: re-score every saved checkpoint and match the saved per-query arrays; replay intervals.
inferred_label, tuned_base: replay every contrast from saved arrays; match parent arrays on the five partitions.
sensitivity: recompute the whole study into a scratch folder and compare every number.
"""
from __future__ import annotations
import argparse
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import gcre_partition_data as pdata
import learned_fusion_experiment as run
from set_transformer_baseline import SetCompletion

ROOT = Path(__file__).resolve().parents[1]; O = ROOT / 'output'
base = run.screen.base; DEV = run.DEVICE
PARENT = lambda s: O / f'gcre_partitions_20261115/s{s}/conditioned/learned/test_arrays.npz'


class Checks:
    def __init__(self):
        self.n = 0; self.fail = []

    def __call__(self, name, ok):
        self.n += 1
        if not ok:
            self.fail.append(name)


def same_ci(rep, ref, tol=1e-9):
    return abs(rep['delta'] - ref['delta']) < tol and np.allclose(rep['ci99'], ref['ci99'], atol=tol)


def set_transformer(c):
    for s in pdata.SEEDS:
        d = O / f'gcre_set_transformer_20261115/s{s}'; r = json.loads((d / 'results.json').read_text())
        x, g, fam, parts, vocab, audit = pdata.prepare(s); train, val, test = parts
        tq, tt = base.queries(x[test], s + 2000)
        with np.load(d / 'test_arrays.npz') as z:
            arr = {k: z[k].copy() for k in z.files}
        for name, cond in (('blind', False), ('conditioned', True)):
            preds = []
            for init in (901, 902):
                m = SetCompletion(x.shape[1], 10, cond).to(DEV); m.load_state_dict(torch.load(d / f'{name}_{init}.pt', map_location=DEV)); m.eval()
                with torch.no_grad():
                    preds.append(np.concatenate([m(torch.as_tensor(tq[i:i + 512], device=DEV), torch.as_tensor(g[test][i:i + 512], device=DEV)).cpu().numpy() for i in range(0, len(tq), 512)]))
            nd = base.metrics(np.mean(preds, axis=0), tq, tt)['ndcg@20']
            c(f'set {s} {name} rescore', np.allclose(nd, arr[f'set_{name}|ndcg@20'], atol=1e-5))
        with np.load(PARENT(s)) as z:
            c(f'set {s} gcre array = parent', np.array_equal(z['reranker|ndcg@20'], arr['gcre|ndcg@20']))
        for name, (a, b) in {'primary_gcre_minus_set_conditioned': ('gcre|ndcg@20', 'set_conditioned|ndcg@20'),
                             'set_conditioned_minus_set_blind': ('set_conditioned|ndcg@20', 'set_blind|ndcg@20')}.items():
            c(f'set {s} {name} interval', same_ci(run.bootstrap(arr[a] - arr[b], arr['group'], arr['family']), r['contrasts'][name]))
        print('set_transformer', s, 'checked', flush=True)


def inferred_label(c):
    pairs = {'primary_supplied_minus_plug': ('supplied', 'inferred_plug'), 'plug_minus_blind': ('inferred_plug', 'blind'),
             'soft_minus_blind': ('inferred_soft', 'blind'), 'supplied_minus_soft': ('supplied', 'inferred_soft'), 'supplied_minus_blind': ('supplied', 'blind')}
    for d in sorted((O / 'gcre_inferred_label_20261115').glob('*')):
        if not d.is_dir():
            continue
        r = json.loads((d / 'results.json').read_text())
        with np.load(d / 'test_arrays.npz') as z:
            arr = {k: z[k].copy() for k in z.files}
        for name, (a, b) in pairs.items():
            c(f'inferred {d.name} {name}', same_ci(run.bootstrap(arr[a] - arr[b], arr['group'], arr['family']), r['contrasts'][name]))
        if d.name.startswith('s1209302'):
            with np.load(PARENT(int(d.name[1:]))) as z:
                c(f'inferred {d.name} supplied = parent GCRE', np.allclose(z['reranker|ndcg@20'], arr['supplied'], atol=1e-7))
        print('inferred_label', d.name, 'checked', flush=True)


def tuned_base(c):
    pairs = {'primary_tuned_minus_constant': ('tuned|ndcg@20', 'constant|ndcg@20'), 'secondary_tuned_minus_current': ('tuned|ndcg@20', 'current|ndcg@20'),
             'reference_current_minus_constant': ('current|ndcg@20', 'constant|ndcg@20')}
    for d in sorted((O / 'gcre_tuned_base_20261115').glob('*')):
        if not d.is_dir():
            continue
        r = json.loads((d / 'results.json').read_text())
        with np.load(d / 'test_arrays.npz') as z:
            arr = {k: z[k].copy() for k in z.files}
        for name, (a, b) in pairs.items():
            c(f'tuned {d.name} {name}', same_ci(run.bootstrap(arr[a] - arr[b], arr['group'], arr['family']), r['contrasts'][name]))
        if d.name.startswith('s1209302'):
            with np.load(PARENT(int(d.name[1:]))) as z:
                c(f'tuned {d.name} current = parent reranker', np.allclose(z['reranker|ndcg@20'], arr['current|ndcg@20'], atol=1e-7))
                c(f'tuned {d.name} constant = parent constant', np.allclose(z['constant|ndcg@20'], arr['constant|ndcg@20'], atol=1e-7))
        print('tuned_base', d.name, 'checked', flush=True)


def flat(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f'{p}/{k}')
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f'{p}[{i}]')
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield p, float(o)


def sensitivity(c):
    import gcre_sensitivity as sens
    ref = json.loads((O / 'gcre_sensitivity_20261115/results.json').read_text())
    tmp = Path(tempfile.mkdtemp(prefix='sens_replay_')) / 'out'; sens.OUT = tmp; sens.main()
    new = json.loads((tmp / 'results.json').read_text())
    a = dict(flat(ref['per_seed'] if 'per_seed' in ref else ref)); b = dict(flat(new['per_seed'] if 'per_seed' in new else new))
    c('sensitivity same keys', set(a) == set(b))
    for k in a:
        if k in b and 'second' not in k:
            c(f'sensitivity {k}', abs(a[k] - b[k]) < 1e-9)
    print('sensitivity replay compared', len(a), 'numbers', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('which', nargs='+', choices=['set_transformer', 'inferred_label', 'tuned_base', 'sensitivity'])
    a = ap.parse_args(); torch.set_num_threads(4); out = {}
    for w in a.which:
        c = Checks(); globals()[w](c)
        out[w] = dict(status='passed' if not c.fail else 'failed', checks=c.n, failures=c.fail[:50])
        dest = O / {'set_transformer': 'gcre_set_transformer_20261115', 'inferred_label': 'gcre_inferred_label_20261115',
                    'tuned_base': 'gcre_tuned_base_20261115', 'sensitivity': 'gcre_sensitivity_20261115'}[w] / 'replay_verification_20261116.json'
        if dest.exists():
            raise SystemExit(f'Refusing overwrite {dest}')
        dest.write_text(json.dumps(out[w], indent=2)); print(w, out[w]['status'], c.n, 'checks', c.fail[:5], flush=True)


if __name__ == '__main__':
    main()
