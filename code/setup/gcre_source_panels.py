"""Additional held-out publisher panels (plan task W2-T04): data preparation and full-pipeline fits."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import indic_completion as base
import gcre_partition_data as pdata
import gcre_source_experiment as experiment
import gcre_partition_experiment_a1 as a1

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'docs/GCRE_SOURCE_PANELS_2026-11-15/PROTOCOL.md'
SALT = 20261029
PANELS = {'P1': ['plattershare', 'dinetable', 'hebbarskitchen', 'kannammacooks', 'aahaaramonline', 'cooking4allseasons', 'vegrecipesofindia'],
          'P2': ['kamalascorner', 'recipeingujarati', 'thebigsweettooth', 'celebrationinmykitchen', 'subbuskitchen', 'spicingyourlife', 'maayeka']}
run = experiment.run


def hfrac(key, salt=SALT):
    return int.from_bytes(hashlib.sha256(f'{salt}|{key}'.encode()).digest()[:8], 'big') / 2 ** 64


def prepare(panel: str):
    rows, items, family, legacy = pdata.load_union()
    held = set(PANELS[panel])
    src = np.array([r['SourceSite'] for r in rows]); fam = np.asarray(family, dtype=str)
    group = np.array([base.GROUPS.index(r['Cuisine_orig']) for r in rows])
    test = np.isin(src, list(held)); tf = set(fam[test]); purge = ~test & np.isin(fam, list(tf))
    split = np.full(len(rows), -1); split[test] = 2
    rem = np.flatnonzero(~test & ~purge); split[rem] = [1 if hfrac(fam[i]) < .2 else 0 for i in rem]
    counts = Counter(i for j, it in enumerate(items) if split[j] == 0 for i in set(it))
    vocab = sorted(i for i, n in counts.items() if n >= 5); idx = {v: k for k, v in enumerate(vocab)}
    x = np.zeros((len(rows), len(vocab)), np.float32)
    for j, it in enumerate(items):
        x[j, [idx[i] for i in set(it) if i in idx]] = 1
    keep = (split >= 0) & (x.sum(1) >= 2)
    ids = np.array([str(r['recipe_id']) for r in rows])
    x, group, fam, split, ids, src = x[keep], group[keep], fam[keep], split[keep], ids[keep], src[keep]
    parts = [np.flatnonzero(split == s) for s in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert not set(fam[parts[a]]) & set(fam[parts[b]])
    assert set(src[parts[2]]) <= held and not (set(src[np.r_[parts[0], parts[1]]]) & held)
    after = {n: {g: int((group[parts[s]] == k).sum()) for k, g in enumerate(base.GROUPS)} for s, n in enumerate(('train', 'validation', 'test'))}
    fails = [f'{n}/{g}={c}' for n, gg in after.items() for g, c in gg.items() if c < 30]
    if fails:
        raise ValueError('support gate failed: ' + ', '.join(fails))
    audit = dict(panel=panel, held_sources=sorted(held), purged=int(purge.sum()), counts_after_vocabulary=after, vocabulary_size=len(vocab),
                 recipe_ids=ids.tolist(), source_sites=src.tolist(), split_labels=split.tolist(), family_ids=fam.tolist(),
                 input_sha256=pdata._bindings(), legacy_data_audit=legacy)
    return x, group, fam, parts, vocab, audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--panel', choices=sorted(PANELS), required=True); ap.add_argument('--arm', choices=['conditioned', 'blind'], required=True)
    a = ap.parse_args()
    out = ROOT / f'output/gcre_source_panels_20261115/{a.panel}/{a.arm}'
    if not (ROOT / PROTOCOL).is_file():
        raise SystemExit('Frozen protocol required')
    if out.exists():
        raise SystemExit('Refusing overwrite')
    out.mkdir(parents=True); sha = base.sha
    srcs = ['setup/gcre_source_panels.py', 'setup/gcre_partition_data.py', 'setup/gcre_source_experiment.py', 'setup/gcre_partition_experiment_a1.py',
            'code/gcre_source_control.py', 'setup/learned_fusion_experiment.py', 'code/learned_recipe_fusion.py', 'code/masked_set_ranker.py', PROTOCOL]
    receipt = dict(status='preflight', panel=a.panel, arm=a.arm, source_hashes={p: sha(ROOT / p) for p in srcs},
                   environment=dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
                                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
    save = lambda: run.save(out / 'receipt.json', receipt); save(); started = time.perf_counter()
    try:
        prepared = prepare(a.panel)
        receipt['inner_support'] = a1.check_inner_support(prepared, floors=(('fit', 30), ('held', 30), ('validation', 15)))
        receipt['input_hashes'] = prepared[-1]['input_sha256']; run.save(out / 'preflight.json', prepared[-1])
        receipt['status'] = 'running'; save()
        experiment.configure(a.arm, out / 'learned'); run.SEED = SALT; run.prepare = lambda: prepare(a.panel)
        run.main()
        for rel, h in receipt['source_hashes'].items():
            assert sha(ROOT / rel) == h, rel
        receipt['status'] = 'complete'
    except BaseException as exc:
        receipt.update(status='failed', error=repr(exc)); raise
    finally:
        receipt['seconds'] = time.perf_counter() - started; save()


if __name__ == '__main__':
    main()
