"""Frozen source-separated ingredient-completion data; no model fitting."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import indic_completion as base
from gcre_refresh_families import merge_duplicate_families

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / '.local/gcre-data-20261028-r2'
CROSSWALK = ROOT / 'output/gcre_refresh_20261028/duplicate_union_gcre/duplicate_crosswalk_v1.parquet'
RECEIPT = CROSSWALK.parent / 'receipt.json'
SOURCE = 'archanaskitchen'
SEED = 20261029
EXPECTED = {
    'data/corpus/recipes_structured.parquet': 'ccc5f9fb1062345083718cc24b93edf8c3e05ea3da7127d757782aff39d96f6a',
    'data/kg/kg_edges.parquet': '8f5076e9d00fc6f5ba3566a88c122c5c55d335d933ddc31dfa94e516ab9b00e5',
}
CW_SHA = 'b1e3abb7e33baf08d162566188f6bbb2cf8e4a8416c55282513a62e372c94f7a'


class SupportGateError(ValueError):
    def __init__(self, audit: dict[str, Any]):
        super().__init__('Prespecified >=30 per-cuisine outer support gate failed')
        self.audit = audit


def hash_fraction(family: str, seed: int = SEED) -> float:
    return int.from_bytes(hashlib.sha256(f'{seed}|{family}'.encode()).digest()[:8], 'big') / 2**64


def assemble(rows, items, families, *, minimum_group: int = 30, support: int = 5):
    """Separate the fixed source, purge duplicate families, then learn train vocabulary.

    ``families`` must already contain the full-crosswalk duplicate union. Testing
    knobs support/minimum_group are not exposed by production ``prepare``.
    """
    if not (len(rows) == len(items) == len(families)):
        raise ValueError('Row, ingredient and family lengths differ')
    ids = np.asarray([str(r['recipe_id']) for r in rows])
    if len(set(ids)) != len(ids):
        raise ValueError('Recipe IDs must be unique')
    families = np.asarray(families, dtype=str)
    sources = np.asarray([r['SourceSite'] for r in rows], dtype=str)
    group = np.asarray([base.GROUPS.index(r['Cuisine_orig']) for r in rows])
    test = sources == SOURCE
    test_families = set(families[test])
    purge = ~test & np.asarray([f in test_families for f in families])
    split = np.full(len(rows), -1, dtype=int)
    split[test] = 2
    remaining = np.flatnonzero(~test & ~purge)
    split[remaining] = [1 if hash_fraction(families[i]) < .2 else 0 for i in remaining]
    counts = Counter(i for j, it in enumerate(items) if split[j] == 0 for i in set(it))
    vocab = sorted(i for i, n in counts.items() if n >= support)
    index = {v: j for j, v in enumerate(vocab)}
    x = np.zeros((len(rows), len(vocab)), dtype=np.float32)
    for j, it in enumerate(items):
        x[j, [index[i] for i in set(it) if i in index]] = 1
    keep = (split >= 0) & (x.sum(1) >= 2)
    before = {name: {g: int(((split == s) & (group == k)).sum()) for k, g in enumerate(base.GROUPS)}
              for s, name in enumerate(('train', 'validation', 'test'))}
    excluded = ids[(split >= 0) & ~keep].tolist()
    split, x, group, families, ids, sources = [a[keep] for a in (split, x, group, families, ids, sources)]
    parts = [np.flatnonzero(split == s) for s in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert not set(families[parts[a]]) & set(families[parts[b]])
    assert np.all(sources[parts[2]] == SOURCE)
    assert np.all(sources[np.r_[parts[0], parts[1]]] != SOURCE)
    after = {name: {g: int((group[parts[s]] == k).sum()) for k, g in enumerate(base.GROUPS)}
             for s, name in enumerate(('train', 'validation', 'test'))}
    failures = [f'{name}/{g}={n}' for name, groups in after.items() for g, n in groups.items() if n < minimum_group]
    audit = dict(source_holdout=SOURCE, split_seed=SEED,
        split_rule='test=fixed source; purge other-source duplicate families; remaining hash<0.2 validation',
        counts_before_vocabulary=before, counts_after_vocabulary=after,
        purged_recipe_ids=[str(rows[i]['recipe_id']) for i in np.flatnonzero(purge)],
        excluded_under_two_recipe_ids=excluded, vocabulary_size=len(vocab),
        recipe_ids=ids.tolist(), source_sites=sources.tolist(),
        split_labels=split.tolist(), family_ids=families.tolist(),
        gate=dict(passed=not failures, minimum_per_cuisine=minimum_group, failures=failures),
        scope='Metadata/ingredient support preflight; no target masks or outcome metrics')
    if failures:
        raise SupportGateError(audit)
    return x, group, families, parts, vocab, audit


def prepare():
    receipt = json.loads(RECEIPT.read_text())
    if receipt['status'] != 'complete' or receipt['inputs'] != EXPECTED or receipt['crosswalk_sha256'] != CW_SHA:
        raise ValueError('Prior frozen receipt identity/status mismatch')
    bindings = {str(SNAPSHOT / rel): h for rel, h in EXPECTED.items()}
    bindings[str(CROSSWALK)] = CW_SHA
    for path, expected in bindings.items():
        if base.sha(path) != expected:
            raise ValueError('Frozen input hash mismatch: ' + path)
    rows, items, old_family, legacy_audit = base.load_data(SNAPSHOT)
    crosswalk = pq.read_table(CROSSWALK, columns=['recipe_id', 'dup_cluster_id']).to_pylist()
    family = merge_duplicate_families([r['recipe_id'] for r in rows], old_family, crosswalk)
    try:
        result = assemble(rows, items, family)
    except SupportGateError as exc:
        exc.audit.update(input_sha256=bindings, legacy_data_audit=legacy_audit)
        raise
    result[-1].update(input_sha256=bindings, legacy_data_audit=legacy_audit)
    for path, expected in bindings.items():
        if base.sha(path) != expected:
            raise ValueError('Frozen input changed during prepare: ' + path)
    return result


def main():
    out = ROOT / 'docs/GCRE_SOURCE_2026-10-29'
    out.mkdir(exist_ok=True, parents=True)
    path = out / 'PREFLIGHT.json'
    if path.exists():
        raise SystemExit('Refusing existing preflight receipt')
    try:
        *_, audit = prepare()
    except SupportGateError as exc:
        audit = exc.audit
    audit['source_sha256'] = base.sha(Path(__file__))
    path.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# Source-separated data preflight', '',
        'Fixed held-out source: `archanaskitchen`. Source selection used metadata only. '
        'All non-test rows sharing a duplicate-union family with test were purged. '
        'Remaining families use SHA-256 `20261029|family` with fraction <0.2 for validation; '
        'all others train. Vocabulary requires at least five train recipes; rows need at least two retained ingredients.', '',
        '| Cuisine | Train | Validation | Test |', '|---|---:|---:|---:|']
    for g in base.GROUPS:
        c = audit['counts_after_vocabulary']
        lines.append(f"| {g} | {c['train'][g]} | {c['validation'][g]} | {c['test'][g]} |")
    lines += ['', f"Gate: **{'PASS' if audit['gate']['passed'] else 'FAIL'}** (>=30 in every cell).",
        f"Vocabulary: {audit['vocabulary_size']}; purged non-test recipes: {len(audit['purged_recipe_ids'])}; "
        f"excluded under two retained ingredients: {len(audit['excluded_under_two_recipe_ids'])}.", '',
        'Recipe IDs, source labels, corrected family labels and split labels are aligned in '
        '[PREFLIGHT.json](PREFLIGHT.json), alongside input/source hashes. '
        'No model fitting, target-mask generation or held-out performance inspection occurred.']
    if not audit['gate']['passed']:
        lines += ['', 'Do not fit this protocol. Failed cells: ' + ', '.join(audit['gate']['failures'])]
    (out/'PREFLIGHT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(dict(gate=audit['gate'], counts=audit['counts_after_vocabulary'],
        vocab=audit['vocabulary_size'], purged=len(audit['purged_recipe_ids'])), indent=2))


if __name__ == '__main__':
    main()
