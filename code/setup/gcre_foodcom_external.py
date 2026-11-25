"""Second external corpus, Food.com (docs/GCRE_FOODCOM_EXTERNAL_2026-11-16/PROTOCOL.md)."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import platform
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import gcre_linear_axis as la
import gcre_set_extensions as se
from gcre_ridge_standardised import ndcg20

ROOT = la.ROOT; base = se.base; sha = base.sha
PROTOCOL = 'docs/GCRE_FOODCOM_EXTERNAL_2026-11-16/PROTOCOL.md'
SOURCES = ['setup/gcre_foodcom_external.py', 'setup/gcre_linear_axis.py', 'setup/gcre_set_extensions.py', 'code/set_transformer_baseline.py', PROTOCOL]
ZIP = Path(r'datasets/foodcom/foodcom.zip')
OUT = ROOT / 'output/gcre_foodcom_external_20261116'
CUISINES = ['italian', 'mexican', 'indian', 'greek', 'french', 'chinese', 'english', 'caribbean', 'german', 'thai', 'spanish', 'moroccan',
            'japanese', 'irish', 'scottish', 'polish', 'russian', 'swiss', 'swedish', 'portuguese', 'vietnamese', 'hungarian', 'lebanese', 'korean']
CONFIRM = 12093041; DESCRIPTIVE = [12093042, 12093043, 12093044, 12093045]


def load():
    with zipfile.ZipFile(ZIP) as z, z.open('RAW_recipes.csv') as f:
        d = pd.read_csv(f, usecols=['id', 'tags', 'ingredients'])
    norm = lambda s: ' '.join(str(s).lower().strip().split())
    items, labels = [], []
    cs = set(CUISINES)
    for tags, ing in zip(d['tags'], d['ingredients']):
        hit = [t for t in ast.literal_eval(tags) if t in cs]
        if len(set(hit)) != 1:
            continue
        it = sorted({norm(i) for i in ast.literal_eval(ing) if norm(i)})
        if len(it) >= 4:
            items.append(it); labels.append(hit[0])
    cnt = Counter(labels); kept = sorted(c for c in CUISINES if cnt[c] >= 500)
    sel = [i for i, l in enumerate(labels) if l in kept]
    items = [items[i] for i in sel]; labels = [labels[i] for i in sel]
    fam = np.array([hashlib.sha256('|'.join(it).encode()).hexdigest()[:16] for it in items])
    return items, fam, np.array([kept.index(l) for l in labels]), kept, dict(qualifying_counts=dict(cnt))


def holm(ps):
    order = sorted(ps.items(), key=lambda kv: kv[1]); m = len(order); prev = 0; out = {}
    for i, (k, p) in enumerate(order):
        adj = max(prev, min(1.0, (m - i) * p)); prev = adj; out[k] = adj
    return out


def set_arms(items, fam, groups, names, seed, out):
    x, parts, vocab, ok, counts = la.matrix(items, fam, groups, names, seed); x = x.astype(np.float32)
    tr, va, te = parts; G = len(names)
    vq, vt = base.queries(x[va], seed + 1000); tq, tt = base.queries(x[te], seed + 2000)
    cond = se.Cond(x[tr], groups[tr], G); nd = {}
    for kind in ('blind', 'id'):
        mods = [se.fit(kind, x[tr], groups[tr], cond, vq, vt, groups[va], groups[va], i, seed, out / f'set_{kind}_{i}', G) for i in (901, 902)]
        s = np.mean([se.predict(m, kind, tq, groups[te], cond) for m in mods], axis=0)
        np.save(out / f'set_scores_{kind}.npy', s.astype(np.float32)); nd[kind] = base.metrics(s, tq, tt)['ndcg@20']
    return nd, tq, tt


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--verify', action='store_true'); a = ap.parse_args()
    if a.verify:
        return verify()
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    items, fam, groups, names, meta = load()
    OUT.mkdir(parents=True)
    receipt = dict(status='running', cuisines_kept=names, recipes=len(items), families=int(len(set(fam))), **meta, zip_sha256=sha(ZIP),
                   source_hashes={p: sha(ROOT / p) for p in SOURCES},
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__, gpu=torch.cuda.get_device_name(0)))
    se.save(OUT / 'receipt.json', receipt); t0 = time.perf_counter(); recs = []
    try:
        torch.set_num_threads(4); torch.use_deterministic_algorithms(True, warn_only=True)
        for seed in [CONFIRM] + DESCRIPTIVE:
            confirm = seed == CONFIRM; d = OUT / f's{seed}'; d.mkdir()
            rec, arrays, (tq, tt, systems) = la.one_seed(items, fam, groups, names, seed, confirm)
            nd, tq2, tt2 = set_arms(items, fam, groups, names, seed, d)
            assert np.array_equal(tq, tq2) and np.array_equal(tt, tt2)
            G = len(names); ge = arrays['group']; fe = arrays['family']
            c3 = la.boot(nd['id'] - nd['blind'], ge, fe, G, draws=10000 if confirm else 2000, pvalue=confirm)
            rec['contrasts']['C3_set_id_minus_set_blind'] = c3
            rec['contrasts']['set_id_minus_linear_conditioned'] = la.boot(nd['id'] - arrays['conditioned_shrunk|ndcg@20'], ge, fe, G)
            rec['macro'].update(set_blind=la.macro_g(nd['blind'], ge, G), set_id=la.macro_g(nd['id'], ge, G))
            rec['set_gain_by_group'] = {names[k]: float((nd['id'] - nd['blind'])[ge == k].mean()) for k in range(G)}
            if confirm:
                keys = ['C1_conditioned_minus_blind', 'C2_conditioned_plus_frequency_minus_frequency_control', 'C3_set_id_minus_set_blind']
                adj = holm({k: rec['contrasts'][k]['p_two_sided'] for k in keys})
                for k in keys:
                    rec['contrasts'][k]['holm_p_3'] = adj[k]; rec['contrasts'][k]['holm_reject_at_0.01'] = bool(adj[k] < .01)
            se.save(d / 'results.json', rec)
            np.savez_compressed(d / 'arrays.npz', set_blind=nd['blind'], set_id=nd['id'], **arrays)
            np.savez_compressed(d / 'linear_scores.npz', query=tq, target=tt, **{k: v for k, v in systems.items() if k in ('blind_pooled', 'conditioned_shrunk')})
            recs.append(rec)
            print('SEED', seed, 'confirm' if confirm else '', {k: round(v, 4) for k, v in rec['macro'].items()},
                  {k: (round(v['delta'], 4), [round(z, 4) for z in v['ci99']], v.get('holm_p_3')) for k, v in rec['contrasts'].items()}, flush=True)
        summ = dict(cuisines=names, recipes=len(items), confirmatory={k: v for k, v in recs[0]['contrasts'].items() if k.startswith('C')})
        for k in recs[0]['contrasts']:
            dl = np.array([r['contrasts'][k]['delta'] for r in recs[1:]])
            summ.setdefault('descriptive', {})[k] = dict(mean=float(dl.mean()), min=float(dl.min()), max=float(dl.max()),
                                                         intervals_above_zero=int(sum(r['contrasts'][k]['ci99'][0] > 0 for r in recs[1:])),
                                                         intervals_below_zero=int(sum(r['contrasts'][k]['ci99'][1] < 0 for r in recs[1:])))
        summ['macro_confirmatory'] = recs[0]['macro']
        summ['macro_descriptive_mean'] = {k: float(np.mean([r['macro'][k] for r in recs[1:]])) for k in recs[0]['macro']}
        summ['set_gain_by_group_confirmatory'] = recs[0]['set_gain_by_group']
        se.save(OUT / 'summary.json', summ)
        for rel, h in receipt['source_hashes'].items():
            assert sha(ROOT / rel) == h
        receipt['status'] = 'complete'
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - t0; se.save(OUT / 'receipt.json', receipt)
    print(json.dumps(summ, indent=1)[:5000])


def verify():
    dest = OUT / 'verification.json'
    if dest.exists():
        raise SystemExit('Refusing overwrite')
    rc = json.loads((OUT / 'receipt.json').read_text()); assert rc['status'] == 'complete' and sha(ZIP) == rc['zip_sha256']; n = 2
    G = len(rc['cuisines_kept'])
    for seed in [CONFIRM] + DESCRIPTIVE:
        d = OUT / f's{seed}'; r = json.loads((d / 'results.json').read_text(encoding='utf-8'))
        with np.load(d / 'arrays.npz') as z, np.load(d / 'linear_scores.npz') as s:
            for k in ('blind_pooled', 'conditioned_shrunk'):
                assert np.allclose(ndcg20(s[k], s['query'], s['target']), z[k + '|ndcg@20'], atol=1e-9); n += 1
            for kind, key in (('blind', 'set_blind'), ('id', 'set_id')):
                sc = np.load(d / f'set_scores_{kind}.npy')
                assert np.allclose(ndcg20(sc, s['query'], s['target']), z[key], atol=1e-6); n += 1
            confirm = seed == CONFIRM
            rep = la.boot(z['set_id'] - z['set_blind'], z['group'], z['family'], G, draws=10000 if confirm else 2000, pvalue=confirm)
            ref = r['contrasts']['C3_set_id_minus_set_blind']
            assert abs(rep['delta'] - ref['delta']) < 1e-12 and np.allclose(rep['ci99'], ref['ci99'], atol=1e-12); n += 1
            for k, (a_, b_) in {'C1_conditioned_minus_blind': ('conditioned_shrunk', 'blind_pooled'),
                                'C2_conditioned_plus_frequency_minus_frequency_control': ('conditioned_plus_frequency', 'frequency_control')}.items():
                rep = la.boot(z[a_ + '|ndcg@20'] - z[b_ + '|ndcg@20'], z['group'], z['family'], G, draws=10000 if confirm else 2000, pvalue=confirm)
                assert abs(rep['delta'] - r['contrasts'][k]['delta']) < 1e-12 and np.allclose(rep['ci99'], r['contrasts'][k]['ci99'], atol=1e-12); n += 1
        if confirm:
            keys = ['C1_conditioned_minus_blind', 'C2_conditioned_plus_frequency_minus_frequency_control', 'C3_set_id_minus_set_blind']
            adj = holm({k: r['contrasts'][k]['p_two_sided'] for k in keys})
            assert all(abs(adj[k] - r['contrasts'][k]['holm_p_3']) < 1e-15 for k in keys); n += 1
    (OUT / 'verification.json').write_text(json.dumps(dict(status='passed', checks=n, scope='second-metric replay of linear and set scores, interval and Holm replay'), indent=2))
    print('verification passed', n)


if __name__ == '__main__':
    main()
